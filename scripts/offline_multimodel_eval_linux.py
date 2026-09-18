#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import torch
from PIL import Image
from bert_score import score as bertscore_score
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer, util
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoProcessor,
    AutoTokenizer,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)


MODEL_REPOS = {
    "moondream2": "vikhyatk/moondream2",
    "qwen2-vl-2b": "Qwen/Qwen2-VL-2B-Instruct",
    "qwen2.5-vl-3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "opus-mt-en-es": "Helsinki-NLP/opus-mt-en-es",
    "bertscore": "bert-base-multilingual-cased",
    "semascore": "sentence-transformers/all-MiniLM-L6-v2",
}


@dataclass
class EvalRow:
    media_type: str
    media_path: str
    model_name: str
    scene_index: int | None
    timestamp_seconds: float | None
    device: str
    gpu_name: str
    load_seconds: float
    inference_seconds: float
    translate_seconds: float
    total_seconds: float
    caption_en: str
    caption_es: str
    word_count_es: int
    unique_word_count_es: int
    person_mentions_es: int
    bertscore_f1: float | None
    semascore: float | None


@dataclass
class SceneSample:
    scene_index: int
    timestamp_seconds: float
    image: Image.Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluación local/offline de imagen y video multi-escena con moondream2 + qwen2-vl + qwen2.5-vl"
    )
    parser.add_argument("--image", required=True, help="Ruta a imagen (jpg/png)")
    parser.add_argument("--video", required=True, help="Ruta a video")
    parser.add_argument("--models-dir", default="models_linux", help="Directorio local de modelos")
    parser.add_argument("--output-csv", default="offline_eval_report.csv", help="Reporte CSV de salida")
    parser.add_argument(
        "--image-reference-es",
        default="",
        help="Texto de referencia ES para métricas de imagen (opcional)",
    )
    parser.add_argument(
        "--video-reference-es",
        default="",
        help="Texto de referencia ES para métricas del resumen final de video (opcional)",
    )
    parser.add_argument(
        "--video-sample-second",
        type=float,
        default=3.0,
        help="Segundo de fallback si no se detectan escenas",
    )
    parser.add_argument(
        "--video-sample-fps",
        type=float,
        default=1.0,
        help="FPS de muestreo para detectar escenas (1.0 = 1 frame/seg)",
    )
    parser.add_argument(
        "--scene-threshold",
        type=float,
        default=0.35,
        help="Umbral de cambio de escena [0..1] para detector HSV",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=20,
        help="Máximo de escenas a procesar",
    )
    parser.add_argument(
        "--summary-mode",
        choices=["baseline", "qwen25"],
        default="baseline",
        help="Modo de resumen final de video por modelo",
    )
    parser.add_argument(
        "--summary-max-new-tokens",
        type=int,
        default=160,
        help="Máximo de tokens para resumen qwen25",
    )
    parser.add_argument(
        "--summary-temperature",
        type=float,
        default=0.2,
        help="Temperatura para resumen qwen25",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Máximo de tokens para modelos Qwen en descripción",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Temperatura para modelos Qwen en descripción",
    )
    return parser.parse_args()


def check_gpu() -> tuple[str, str]:
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[GPU] Detectada GPU CUDA: {gpu_name}")
        return "cuda", gpu_name
    print("[GPU] No se detectó CUDA. Se usará CPU.")
    return "cpu", "cpu"


def ensure_local_model(repo_id: str, target_dir: Path) -> None:
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"[MODEL] Ya existe local: {target_dir}")
        return
    print(f"[MODEL] Descargando (primera vez): {repo_id} -> {target_dir}")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(target_dir), local_dir_use_symlinks=False)


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text, flags=re.UNICODE))


def unique_word_count(text: str) -> int:
    tokens = re.findall(r"\b\w+\b", text.lower(), flags=re.UNICODE)
    return len(set(tokens))


def person_mentions_es(text: str) -> int:
    patterns = [
        r"\bpersona\b",
        r"\bpersonas\b",
        r"\bhombre\b",
        r"\bmujer\b",
        r"\bgente\b",
        r"\bniño\b",
        r"\bniña\b",
        r"\badulto\b",
        r"\badulta\b",
    ]
    lowered = text.lower()
    return sum(len(re.findall(p, lowered)) for p in patterns)


def scene_change_score_hsv(prev_frame_bgr: Any, curr_frame_bgr: Any) -> float:
    prev_hsv = cv2.cvtColor(prev_frame_bgr, cv2.COLOR_BGR2HSV)
    curr_hsv = cv2.cvtColor(curr_frame_bgr, cv2.COLOR_BGR2HSV)

    hist_prev = cv2.calcHist([prev_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    hist_curr = cv2.calcHist([curr_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])

    cv2.normalize(hist_prev, hist_prev)
    cv2.normalize(hist_curr, hist_curr)

    corr = cv2.compareHist(hist_prev, hist_curr, cv2.HISTCMP_CORREL)
    score = 1.0 - float(corr)
    return max(0.0, min(1.0, score))


def extract_scenes_hsv(
    video_path: Path,
    sample_fps: float,
    scene_threshold: float,
    max_scenes: int,
) -> list[SceneSample]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    sample_interval = max(1, int(round(fps / max(sample_fps, 0.01))))

    scenes: list[SceneSample] = []
    prev_sampled_frame = None
    frame_idx = 0
    scene_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % sample_interval != 0:
            frame_idx += 1
            continue

        ts_seconds = frame_idx / fps if fps > 0 else 0.0
        is_new_scene = prev_sampled_frame is None
        if prev_sampled_frame is not None:
            score = scene_change_score_hsv(prev_sampled_frame, frame)
            is_new_scene = score >= scene_threshold

        if is_new_scene:
            scene_idx += 1
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            scenes.append(
                SceneSample(
                    scene_index=scene_idx,
                    timestamp_seconds=round(ts_seconds, 3),
                    image=Image.fromarray(frame_rgb),
                )
            )
            if len(scenes) >= max_scenes:
                break

        prev_sampled_frame = frame
        frame_idx += 1

    cap.release()
    return scenes


def load_video_frame(video_path: Path, second: float) -> Image.Image:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_idx = max(0, int(second * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"No se pudo extraer frame del video: {video_path}")
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)


def load_translator(opus_dir: Path, device: str) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(str(opus_dir), local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(str(opus_dir), local_files_only=True).to(device)
    model.eval()
    return tokenizer, model


def translate_en_to_es(text_en: str, tokenizer: Any, model: Any, device: str) -> str:
    if not text_en.strip():
        return ""
    encoded = tokenizer(text_en, return_tensors="pt", truncation=True).to(device)
    out = model.generate(**encoded, max_new_tokens=256)
    return tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()


def compute_metrics(
    generated_es: str,
    reference_es: str,
    sema_model: SentenceTransformer,
    device: str,
    bert_model_path: Path,
) -> tuple[float | None, float | None]:
    if not reference_es.strip():
        return None, None

    p, r, f1 = bertscore_score(
        [generated_es],
        [reference_es],
        model_type=str(bert_model_path),
        num_layers=9,
        rescale_with_baseline=False,
        device=device,
        verbose=False,
    )
    bert_f1 = float(f1.mean().item())

    emb = sema_model.encode(
        [generated_es, reference_es],
        convert_to_tensor=True,
        normalize_embeddings=True,
        device=device,
    )
    cosine = float(util.cos_sim(emb[0], emb[1]).item())
    sema = max(0.0, min(1.0, (cosine + 1.0) / 2.0))
    return bert_f1, sema


def load_moondream2(model_dir: Path, device: str) -> tuple[Any, float]:
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    model = model.to(device)
    model.eval()
    return model, time.perf_counter() - t0


def infer_moondream2(model: Any, image: Image.Image, length: str = "normal") -> tuple[str, float]:
    t0 = time.perf_counter()
    output = model.caption(image.convert("RGB"), length=length)
    dt = time.perf_counter() - t0
    if isinstance(output, dict) and "caption" in output:
        return str(output["caption"]).strip(), dt
    return str(output).strip(), dt


def load_qwen(model_dir: Path, model_name: str, device: str) -> tuple[Any, Any, float]:
    t0 = time.perf_counter()
    dtype = torch.float16 if device == "cuda" else torch.float32
    if model_name == "qwen2-vl-2b":
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            str(model_dir),
            local_files_only=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_dir),
            local_files_only=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
    model = model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    return model, processor, time.perf_counter() - t0


def infer_qwen(
    model: Any,
    processor: Any,
    image: Image.Image,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, float]:
    prompt = "Describe this image in detail."
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    try:
        text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        text_prompt = prompt

    t0 = time.perf_counter()
    inputs = processor(text=[text_prompt], images=[image.convert("RGB")], padding=True, return_tensors="pt")
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    do_sample = temperature > 0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature

    out_ids = model.generate(**inputs, **gen_kwargs)
    in_ids = inputs.get("input_ids")
    trimmed = [o[len(i):] for i, o in zip(in_ids, out_ids)] if in_ids is not None else out_ids
    text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    dt = time.perf_counter() - t0
    return text.strip(), dt


def infer_qwen_text(
    model: Any,
    processor: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, float]:
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    try:
        text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        text_prompt = prompt

    t0 = time.perf_counter()
    inputs = processor(text=[text_prompt], padding=True, return_tensors="pt")
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    do_sample = temperature > 0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature

    out_ids = model.generate(**inputs, **gen_kwargs)
    in_ids = inputs.get("input_ids")
    trimmed = [o[len(i):] for i, o in zip(in_ids, out_ids)] if in_ids is not None else out_ids
    text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    dt = time.perf_counter() - t0
    return text.strip(), dt


def evaluate_media_for_model(
    media_type: str,
    media_path: Path,
    image_obj: Image.Image,
    model_name: str,
    model_bundle: dict[str, Any],
    translator_tok: Any,
    translator_model: Any,
    sema_model: SentenceTransformer,
    bert_model_path: Path,
    reference_es: str,
    device: str,
    gpu_name: str,
    scene_index: int | None,
    timestamp_seconds: float | None,
    max_new_tokens: int,
    temperature: float,
) -> EvalRow:
    load_seconds = float(model_bundle["load_seconds"])

    if model_name == "moondream2":
        caption_en, infer_s = infer_moondream2(model_bundle["model"], image_obj, length="normal")
    else:
        caption_en, infer_s = infer_qwen(
            model_bundle["model"],
            model_bundle["processor"],
            image_obj,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    t_tr = time.perf_counter()
    caption_es = translate_en_to_es(caption_en, translator_tok, translator_model, device)
    tr_s = time.perf_counter() - t_tr

    bert_f1, sema = compute_metrics(
        generated_es=caption_es,
        reference_es=reference_es,
        sema_model=sema_model,
        device=device,
        bert_model_path=bert_model_path,
    )

    total_s = infer_s + tr_s
    return EvalRow(
        media_type=media_type,
        media_path=str(media_path),
        model_name=model_name,
        scene_index=scene_index,
        timestamp_seconds=timestamp_seconds,
        device=device,
        gpu_name=gpu_name,
        load_seconds=round(load_seconds, 4),
        inference_seconds=round(infer_s, 4),
        translate_seconds=round(tr_s, 4),
        total_seconds=round(total_s, 4),
        caption_en=caption_en,
        caption_es=caption_es,
        word_count_es=word_count(caption_es),
        unique_word_count_es=unique_word_count(caption_es),
        person_mentions_es=person_mentions_es(caption_es),
        bertscore_f1=None if bert_f1 is None else round(bert_f1, 4),
        semascore=None if sema is None else round(sema, 4),
    )


def summarize_video_baseline(scene_descriptions_es: list[str], max_scenes: int = 8) -> tuple[str, float]:
    t0 = time.perf_counter()
    selected = [x.strip() for x in scene_descriptions_es if x.strip()][:max_scenes]
    summary = " ".join(selected).strip()
    return summary, time.perf_counter() - t0


def summarize_video_qwen25(
    scene_descriptions_es: list[str],
    qwen25_bundle: dict[str, Any],
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, float]:
    lines = [f"- Escena {idx + 1}: {txt}" for idx, txt in enumerate(scene_descriptions_es) if txt.strip()]
    scene_block = "\n".join(lines)
    prompt = (
        "Eres un asistente de resumen audiovisual en español. "
        "Resume cronológicamente las escenas dadas sin inventar detalles. "
        "Entrega un único párrafo claro y coherente.\n\n"
        f"Escenas:\n{scene_block}\n\nResumen final:"
    )
    return infer_qwen_text(
        model=qwen25_bundle["model"],
        processor=qwen25_bundle["processor"],
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )


def write_csv(rows: list[EvalRow], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "media_type",
                "media_path",
                "model_name",
                "scene_index",
                "timestamp_seconds",
                "device",
                "gpu_name",
                "load_seconds",
                "inference_seconds",
                "translate_seconds",
                "total_seconds",
                "word_count_es",
                "unique_word_count_es",
                "person_mentions_es",
                "bertscore_f1",
                "semascore",
                "caption_en",
                "caption_es",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r.media_type,
                    r.media_path,
                    r.model_name,
                    r.scene_index,
                    r.timestamp_seconds,
                    r.device,
                    r.gpu_name,
                    r.load_seconds,
                    r.inference_seconds,
                    r.translate_seconds,
                    r.total_seconds,
                    r.word_count_es,
                    r.unique_word_count_es,
                    r.person_mentions_es,
                    r.bertscore_f1,
                    r.semascore,
                    r.caption_en,
                    r.caption_es,
                ]
            )


def print_summary(rows: list[EvalRow]) -> None:
    print("\n=== RESUMEN COMPARATIVO ===")
    by_model: dict[str, list[EvalRow]] = {}
    for r in rows:
        if r.media_type in {"image", "video_scene", "video_summary"}:
            by_model.setdefault(r.model_name, []).append(r)

    for model_name, model_rows in by_model.items():
        avg_infer = sum(x.inference_seconds for x in model_rows) / len(model_rows)
        avg_total = sum(x.total_seconds for x in model_rows) / len(model_rows)
        avg_words = sum(x.word_count_es for x in model_rows) / len(model_rows)
        print(
            f"- {model_name}: avg_inference={avg_infer:.2f}s | avg_total={avg_total:.2f}s | "
            f"avg_words_es={avg_words:.1f}"
        )


def main() -> int:
    args = parse_args()

    image_path = Path(args.image).expanduser().resolve()
    video_path = Path(args.video).expanduser().resolve()
    output_csv = Path(args.output_csv).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()

    if not image_path.exists():
        raise FileNotFoundError(f"No existe imagen: {image_path}")
    if not video_path.exists():
        raise FileNotFoundError(f"No existe video: {video_path}")

    device, gpu_name = check_gpu()

    local_paths = {
        "moondream2": models_dir / "moondream2-hf",
        "qwen2-vl-2b": models_dir / "qwen2-vl-2b-hf",
        "qwen2.5-vl-3b": models_dir / "qwen2.5-vl-3b-hf",
        "opus-mt-en-es": models_dir / "translation-opus-en-es",
        "bertscore": models_dir / "bertscore-model",
        "semascore": models_dir / "sentence-transformer-model",
    }

    print("\n[STEP] Verificando/descargando modelos (solo primera vez)...")
    for key, repo in MODEL_REPOS.items():
        ensure_local_model(repo, local_paths[key])

    print("\n[STEP] Cargando traductor y modelo semántico...")
    translator_tok, translator_model = load_translator(local_paths["opus-mt-en-es"], device)
    sema_model = SentenceTransformer(str(local_paths["semascore"]), device=device)

    print("\n[STEP] Cargando imagen y extrayendo escenas del video...")
    image_obj = Image.open(image_path).convert("RGB")
    scenes = extract_scenes_hsv(
        video_path=video_path,
        sample_fps=args.video_sample_fps,
        scene_threshold=args.scene_threshold,
        max_scenes=args.max_scenes,
    )
    if not scenes:
        frame_fallback = load_video_frame(video_path, second=args.video_sample_second)
        scenes = [SceneSample(scene_index=1, timestamp_seconds=args.video_sample_second, image=frame_fallback)]
    print(f"[VIDEO] Escenas detectadas: {len(scenes)}")

    print("\n[STEP] Cargando modelos visuales (una vez) y ejecutando evaluación...")
    bundles: dict[str, dict[str, Any]] = {}

    moondream_model, moondream_load = load_moondream2(local_paths["moondream2"], device)
    bundles["moondream2"] = {"model": moondream_model, "processor": None, "load_seconds": moondream_load}

    q2_model, q2_proc, q2_load = load_qwen(local_paths["qwen2-vl-2b"], "qwen2-vl-2b", device)
    bundles["qwen2-vl-2b"] = {"model": q2_model, "processor": q2_proc, "load_seconds": q2_load}

    q25_model, q25_proc, q25_load = load_qwen(local_paths["qwen2.5-vl-3b"], "qwen2.5-vl-3b", device)
    bundles["qwen2.5-vl-3b"] = {"model": q25_model, "processor": q25_proc, "load_seconds": q25_load}

    rows: list[EvalRow] = []
    for model_name in ["moondream2", "qwen2-vl-2b", "qwen2.5-vl-3b"]:
        rows.append(
            evaluate_media_for_model(
                media_type="image",
                media_path=image_path,
                image_obj=image_obj,
                model_name=model_name,
                model_bundle=bundles[model_name],
                translator_tok=translator_tok,
                translator_model=translator_model,
                sema_model=sema_model,
                bert_model_path=local_paths["bertscore"],
                reference_es=args.image_reference_es,
                device=device,
                gpu_name=gpu_name,
                scene_index=None,
                timestamp_seconds=None,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
        )

        scene_rows_for_model: list[EvalRow] = []
        for scene in scenes:
            row = evaluate_media_for_model(
                media_type="video_scene",
                media_path=video_path,
                image_obj=scene.image,
                model_name=model_name,
                model_bundle=bundles[model_name],
                translator_tok=translator_tok,
                translator_model=translator_model,
                sema_model=sema_model,
                bert_model_path=local_paths["bertscore"],
                reference_es="",
                device=device,
                gpu_name=gpu_name,
                scene_index=scene.scene_index,
                timestamp_seconds=scene.timestamp_seconds,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            scene_rows_for_model.append(row)
            rows.append(row)

        scene_texts_es = [r.caption_es for r in scene_rows_for_model]
        if args.summary_mode == "qwen25":
            summary_es, sum_infer_s = summarize_video_qwen25(
                scene_descriptions_es=scene_texts_es,
                qwen25_bundle=bundles["qwen2.5-vl-3b"],
                max_new_tokens=args.summary_max_new_tokens,
                temperature=args.summary_temperature,
            )
        else:
            summary_es, sum_infer_s = summarize_video_baseline(
                scene_descriptions_es=scene_texts_es,
                max_scenes=8,
            )

        bert_f1, sema = compute_metrics(
            generated_es=summary_es,
            reference_es=args.video_reference_es,
            sema_model=sema_model,
            device=device,
            bert_model_path=local_paths["bertscore"],
        )

        rows.append(
            EvalRow(
                media_type="video_summary",
                media_path=str(video_path),
                model_name=model_name,
                scene_index=None,
                timestamp_seconds=None,
                device=device,
                gpu_name=gpu_name,
                load_seconds=round(float(bundles[model_name]["load_seconds"]), 4),
                inference_seconds=round(sum_infer_s, 4),
                translate_seconds=0.0,
                total_seconds=round(sum_infer_s, 4),
                caption_en="",
                caption_es=summary_es,
                word_count_es=word_count(summary_es),
                unique_word_count_es=unique_word_count(summary_es),
                person_mentions_es=person_mentions_es(summary_es),
                bertscore_f1=None if bert_f1 is None else round(bert_f1, 4),
                semascore=None if sema is None else round(sema, 4),
            )
        )

    write_csv(rows, output_csv)
    print_summary(rows)
    print(f"\n[OK] Reporte CSV generado: {output_csv}")

    debug_json = output_csv.with_suffix(".json")
    debug_json.write_text(json.dumps([r.__dict__ for r in rows], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Reporte JSON (debug): {debug_json}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrumpido por usuario.")
        raise SystemExit(130)
