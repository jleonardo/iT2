from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.schemas.dtos import (
    CompareImageResponse,
    CompareVideoResponse,
    ComparisonEntry,
    EvaluateRequest,
    ImageModelComparison,
    ImageDescriptionResponse,
    SummaryModelList,
    TranslationModelList,
    VideoModelComparison,
    VideoComparisonEntry,
    VideoDescriptionResponse,
    VideoSummaryRequest,
    VideoSummaryResponse,
    VisionModelList,
)

router = APIRouter(prefix="/api", tags=["api"])
_LOG_FILE = settings.base_dir / "logs" / "inference_runs.jsonl"


def _save_upload_temp(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(upload.file, tmp, length=1 << 20)
        return Path(tmp.name)


def _upload_meta(upload: UploadFile) -> dict[str, Any]:
    return {
        "filename": upload.filename,
        "content_type": upload.content_type,
        "size": getattr(upload, "size", None),
    }


def _append_log(entry: dict[str, Any]) -> None:
    _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **entry,
    }
    with _LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=True, default=str) + "\n")


def _safe_audio_url(services: Any, text: str, prefix: str) -> str | None:
    try:
        return services.audio.synthesize(text, prefix=prefix)
    except Exception:
        return None


def _count_person_mentions(text: str) -> int:
    lowered = text.lower()
    patterns = [
        r"\bperson\b",
        r"\bpeople\b",
        r"\bpersona\b",
        r"\bpersonas\b",
        r"\bhombre\b",
        r"\bmujer\b",
        r"\bni[ñn]o\b",
        r"\bni[ñn]a\b",
        r"\bgente\b",
    ]
    return sum(len(re.findall(p, lowered)) for p in patterns)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/translation-models", response_model=TranslationModelList)
def translation_models(request: Request) -> TranslationModelList:
    services = request.app.state.services
    return TranslationModelList(models=services.translator.available_models())


@router.get("/vision-models", response_model=VisionModelList)
def vision_models(request: Request) -> VisionModelList:
    services = request.app.state.services
    return VisionModelList(models=services.moondream.available_models())


@router.get("/summary-models", response_model=SummaryModelList)
def summary_models(request: Request) -> SummaryModelList:
    services = request.app.state.services
    return SummaryModelList(models=services.summary.available_models())


@router.post("/describe-image", response_model=ImageDescriptionResponse)
def describe_image(
    request: Request,
    image: UploadFile = File(...),
    temperature: float = Form(0.2, ge=0.0, le=2.0),
    max_tokens: int = Form(128, ge=16, le=1024),
    caption_length: str = Form("normal"),
    translation_model: str = Form("opus_mt"),
    visual_model: str = Form(settings.default_visual_model),
    compute_device: str = Form("mps"),
    reference_text: str | None = Form(default=None),
) -> ImageDescriptionResponse:
    request_info = {
        "endpoint": "/api/describe-image",
        "request": {
            "image": _upload_meta(image),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "caption_length": caption_length,
            "translation_model": translation_model,
            "visual_model": visual_model,
            "compute_device": compute_device,
            "reference_text": reference_text,
        },
    }

    if (image.content_type or "").lower() not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=400, detail="Solo se aceptan imagenes JPG o PNG.")
    if caption_length not in {"short", "normal", "long"}:
        raise HTTPException(status_code=400, detail="caption_length debe ser 'short', 'normal' o 'long'.")
    if compute_device not in {"mps", "cpu"}:
        raise HTTPException(status_code=400, detail="compute_device debe ser 'mps' o 'cpu'.")

    services = request.app.state.services
    if visual_model not in services.moondream.available_models():
        raise HTTPException(status_code=400, detail=f"visual_model no soportado: {visual_model}.")

    try:
        pil_image = Image.open(image.file)
        t0 = time.perf_counter()
        description_en = services.moondream.describe_image(
            pil_image,
            temperature=temperature,
            max_tokens=max_tokens,
            length=caption_length,
            model_name=visual_model,
        )
        inference_seconds = round(time.perf_counter() - t0, 3)
        vision_backend = services.moondream.backend_for_model(visual_model)
        description_es = services.translator.translate(description_en, model_name=translation_model)
        audio_url = _safe_audio_url(services, description_es, f"image-{caption_length}")

        metrics = None
        if reference_text:
            metrics = services.metrics.evaluate(
                description_es,
                reference_text,
                device=compute_device,
                source_text=description_en,
                mt_text=description_es,
            )

        response_model = ImageDescriptionResponse(
            visual_model=visual_model,
            vision_backend=vision_backend,
            description_en=description_en,
            description_es=description_es,
            audio_url=audio_url,
            caption_length=caption_length,
            temperature=temperature,
            max_tokens=max_tokens,
            translation_model=translation_model,
            inference_seconds=inference_seconds,
            compute_device=compute_device,
            metrics=metrics,
        )
        _append_log({**request_info, "status": "ok", "response": response_model.model_dump()})
        return response_model
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/describe-video", response_model=VideoDescriptionResponse)
def describe_video(
    request: Request,
    video: UploadFile = File(...),
    temperature: float = Form(0.2, ge=0.0, le=2.0),
    max_tokens: int = Form(128, ge=16, le=1024),
    caption_length: str = Form("normal"),
    scene_threshold: float = Form(0.35, ge=0.0, le=1.0),
    scene_detector: str = Form(settings.scene_detector),
    clip_threshold: float = Form(settings.default_clip_scene_threshold, ge=0.0, le=1.0),
    sample_fps: float = Form(1.0, ge=0.2, le=5.0),
    translation_model: str = Form("opus_mt"),
    visual_model: str = Form(settings.default_visual_model),
    summary_model: str = Form(settings.default_summary_model),
    summary_temperature: float = Form(settings.default_summary_temperature, ge=0.0, le=2.0),
    summary_max_tokens: int = Form(settings.default_summary_max_tokens, ge=32, le=1024),
    compute_device: str = Form("mps"),
    reference_text: str | None = Form(default=None),
) -> VideoDescriptionResponse:
    request_info = {
        "endpoint": "/api/describe-video",
        "request": {
            "video": _upload_meta(video),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "caption_length": caption_length,
            "scene_threshold": scene_threshold,
            "scene_detector": scene_detector,
            "clip_threshold": clip_threshold,
            "sample_fps": sample_fps,
            "translation_model": translation_model,
            "visual_model": visual_model,
            "summary_model": summary_model,
            "summary_temperature": summary_temperature,
            "summary_max_tokens": summary_max_tokens,
            "compute_device": compute_device,
            "reference_text": reference_text,
        },
    }

    allowed = {"video/mp4", "video/quicktime", "video/x-msvideo", "video/x-matroska"}
    if (video.content_type or "").lower() not in allowed:
        raise HTTPException(status_code=400, detail="Formato de video no soportado.")
    if compute_device not in {"mps", "cpu"}:
        raise HTTPException(status_code=400, detail="compute_device debe ser 'mps' o 'cpu'.")
    if scene_detector not in {"hsv", "clip", "hybrid"}:
        raise HTTPException(status_code=400, detail="scene_detector debe ser 'hsv', 'clip' o 'hybrid'.")

    services = request.app.state.services
    if visual_model not in services.moondream.available_models():
        raise HTTPException(status_code=400, detail=f"visual_model no soportado: {visual_model}.")
    if summary_model not in services.summary.available_models():
        raise HTTPException(status_code=400, detail=f"summary_model no soportado: {summary_model}.")
    temp_path = _save_upload_temp(video)

    t0 = time.perf_counter()
    try:
        result = services.video.describe_video(
            video_path=str(temp_path),
            scene_threshold=scene_threshold,
            scene_detector=scene_detector,
            clip_threshold=clip_threshold,
            sample_fps=sample_fps,
            temperature=temperature,
            max_tokens=max_tokens,
            caption_length=caption_length,
            translation_model=translation_model,
            visual_model=visual_model,
        )
        total_inference_seconds = round(time.perf_counter() - t0, 3)
        vision_backend = services.moondream.backend_for_model(visual_model)

        response_model = VideoDescriptionResponse(
            visual_model=visual_model,
            vision_backend=vision_backend,
            video_duration_seconds=result.duration_seconds,
            scene_count=len(result.scenes),
            scenes=result.scenes,
            final_summary_es="",
            audio_url=None,
            caption_length=caption_length,
            temperature=temperature,
            max_tokens=max_tokens,
            translation_model=translation_model,
            scene_threshold=scene_threshold,
            scene_detector=scene_detector,
            clip_threshold=clip_threshold,
            sample_fps=sample_fps,
            summary_model=summary_model,
            summary_backend="pending",
            summary_temperature=summary_temperature,
            summary_max_tokens=summary_max_tokens,
            total_inference_seconds=total_inference_seconds,
            compute_device=compute_device,
            metrics=None,
        )
        _append_log({**request_info, "status": "ok", "response": response_model.model_dump()})
        return response_model
    except ValueError as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        temp_path.unlink(missing_ok=True)


@router.post("/summarize-video", response_model=VideoSummaryResponse)
def summarize_video(
    request: Request,
    payload: VideoSummaryRequest,
) -> VideoSummaryResponse:
    request_info = {
        "endpoint": "/api/summarize-video",
        "request": payload.model_dump(),
    }

    if payload.caption_length not in {"short", "normal", "long"}:
        raise HTTPException(status_code=400, detail="caption_length debe ser 'short', 'normal' o 'long'.")
    if payload.compute_device not in {"mps", "cpu"}:
        raise HTTPException(status_code=400, detail="compute_device debe ser 'mps' o 'cpu'.")

    services = request.app.state.services
    if payload.summary_model not in services.summary.available_models():
        raise HTTPException(status_code=400, detail=f"summary_model no soportado: {payload.summary_model}.")

    t0 = time.perf_counter()
    try:
        final_summary_es, summary_backend = services.summary.summarize(
            scenes=payload.scenes,
            length=payload.caption_length,
            model_name=payload.summary_model,
            temperature=payload.summary_temperature,
            max_tokens=payload.summary_max_tokens,
        )
        inference_seconds = round(time.perf_counter() - t0, 3)
        audio_url = _safe_audio_url(services, final_summary_es, f"video-summary-{payload.caption_length}")

        metrics = None
        if payload.reference_text:
            metrics = services.metrics.evaluate(
                final_summary_es,
                payload.reference_text,
                device=payload.compute_device,
            )

        response_model = VideoSummaryResponse(
            final_summary_es=final_summary_es,
            audio_url=audio_url,
            caption_length=payload.caption_length,
            summary_model=payload.summary_model,
            summary_backend=summary_backend,
            summary_temperature=payload.summary_temperature,
            summary_max_tokens=payload.summary_max_tokens,
            compute_device=payload.compute_device,
            inference_seconds=inference_seconds,
            metrics=metrics,
        )
        _append_log({**request_info, "status": "ok", "response": response_model.model_dump()})
        return response_model
    except ValueError as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/evaluate")
def evaluate(request: Request, payload: EvaluateRequest):
    services = request.app.state.services
    return services.metrics.evaluate(
        payload.generated_text,
        payload.reference_text,
        source_text=payload.source_text,
        mt_text=payload.generated_text,
    )


_EN_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "of", "and", "or", "but", "with", "this", "that",
    "these", "those", "it", "its", "has", "have", "had", "to", "for",
    "by", "from", "as", "into", "about", "above", "below", "between",
    "through", "also", "which", "who", "what", "there", "their", "they",
    "can", "could", "would", "should", "may", "might", "appears", "seems",
    "visible", "shown", "showing", "appears", "image", "photo", "picture",
})


def _count_content_words(text: str) -> int:
    tokens = {w.strip(".,;:!?\"'()[]") for w in text.lower().split()}
    return len({w for w in tokens if len(w) > 3 and w not in _EN_STOPWORDS})


def _parse_lengths(lengths_str: str) -> list[str]:
    valid = {"short", "normal", "long"}
    parsed = [item.strip() for item in lengths_str.split(",") if item.strip() in valid]
    return parsed or ["short", "normal", "long"]


def _parse_compare_models(
    visual_model: str | None,
    visual_model_a: str | None,
    visual_model_b: str | None,
    available: list[str],
) -> tuple[str, str]:
    model_a = (visual_model_a or "").strip()
    model_b = (visual_model_b or "").strip()

    if not model_a and not model_b and visual_model:
        model_a = visual_model
        model_b = visual_model
    elif model_a and not model_b:
        model_b = model_a
    elif model_b and not model_a:
        model_a = model_b

    if not model_a or not model_b:
        raise HTTPException(status_code=400, detail="Debes indicar visual_model_a y visual_model_b.")

    if model_a not in available:
        raise HTTPException(status_code=400, detail=f"visual_model_a no soportado: {model_a}.")
    if model_b not in available:
        raise HTTPException(status_code=400, detail=f"visual_model_b no soportado: {model_b}.")
    if model_a == model_b:
        raise HTTPException(
            status_code=400,
            detail=f"visual_model_a y visual_model_b son iguales ({model_a}). Usa modelos distintos para comparar.",
        )

    return model_a, model_b


def _extract_export_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if "response_payload" in payload:
        response_payload = payload.get("response_payload")
        if not isinstance(response_payload, dict):
            raise HTTPException(status_code=400, detail="response_payload debe ser un objeto JSON.")
        export_context = {
            "operation": payload.get("operation"),
            "request_payload": payload.get("request_payload"),
            "file_metadata": payload.get("file_metadata"),
            "created_at": payload.get("created_at"),
        }
        return response_payload, export_context
    return payload, None


def _parse_response_model(payload: dict[str, Any], model_cls: type[BaseModel]) -> BaseModel:
    try:
        return model_cls.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=f"Payload de exportación inválido: {exc}") from exc


@router.post("/compare-image", response_model=CompareImageResponse)
def compare_image(
    request: Request,
    image: UploadFile = File(...),
    temperature: float = Form(0.2, ge=0.0, le=2.0),
    max_tokens: int = Form(128, ge=16, le=1024),
    translation_model: str = Form("opus_mt"),
    visual_model: str = Form(settings.default_visual_model),
    visual_model_a: str | None = Form(default=None),
    visual_model_b: str | None = Form(default=None),
    compute_device: str = Form("mps"),
    reference_text: str | None = Form(default=None),
    lengths: str = Form("short,normal,long"),
) -> CompareImageResponse:
    parsed_lengths = _parse_lengths(lengths)
    request_info = {
        "endpoint": "/api/compare-image",
        "request": {
            "image": _upload_meta(image),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "translation_model": translation_model,
            "visual_model": visual_model,
            "visual_model_a": visual_model_a,
            "visual_model_b": visual_model_b,
            "compute_device": compute_device,
            "reference_text": reference_text,
            "lengths": parsed_lengths,
        },
    }

    if (image.content_type or "").lower() not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=400, detail="Solo se aceptan imagenes JPG o PNG.")
    if compute_device not in {"mps", "cpu"}:
        raise HTTPException(status_code=400, detail="compute_device debe ser 'mps' o 'cpu'.")

    services = request.app.state.services
    available_models = services.moondream.available_models()
    model_a, model_b = _parse_compare_models(
        visual_model=visual_model,
        visual_model_a=visual_model_a,
        visual_model_b=visual_model_b,
        available=available_models,
    )

    try:
        pil_image = Image.open(image.file).convert("RGB")
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=400, detail=f"No se pudo abrir la imagen: {exc}") from exc

    model_groups: list[ImageModelComparison] = []
    try:
        for model_name in [model_a, model_b]:
            persons_detected = services.moondream.detect_objects_with_model(
                pil_image,
                "person",
                model_name=model_name,
            )
            vision_backend = services.moondream.backend_for_model(model_name)
            comparisons: list[ComparisonEntry] = []

            for length in parsed_lengths:
                t0 = time.perf_counter()
                desc_en = services.moondream.describe_image(
                    pil_image,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    length=length,
                    model_name=model_name,
                )
                inference_seconds = round(time.perf_counter() - t0, 3)
                desc_es = services.translator.translate(desc_en, model_name=translation_model)
                audio_url = _safe_audio_url(services, desc_es, f"compare-image-{model_name}-{length}")

                metrics = None
                if reference_text:
                    metrics = services.metrics.evaluate(
                        desc_es,
                        reference_text,
                        device=compute_device,
                        source_text=desc_en,
                        mt_text=desc_es,
                    )

                comparisons.append(
                    ComparisonEntry(
                        length=length,
                        description_en=desc_en,
                        description_es=desc_es,
                        audio_url=audio_url,
                        inference_seconds=inference_seconds,
                        word_count=len(desc_en.split()),
                        persons_detected=persons_detected,
                        objects_detected=_count_content_words(desc_en),
                        metrics=metrics,
                    )
                )

            model_groups.append(
                ImageModelComparison(
                    visual_model=model_name,
                    vision_backend=vision_backend,
                    comparisons=comparisons,
                )
            )
            # Liberar MPS antes de cargar el siguiente modelo para evitar OOM.
            services.moondream.unload_model(model_name)

        response_model = CompareImageResponse(
            models=model_groups,
            lengths=parsed_lengths,
            temperature=temperature,
            max_tokens=max_tokens,
            translation_model=translation_model,
            compute_device=compute_device,
        )
        _append_log({**request_info, "status": "ok", "response": response_model.model_dump()})
        return response_model
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/compare-video", response_model=CompareVideoResponse)
def compare_video(
    request: Request,
    video: UploadFile = File(...),
    temperature: float = Form(0.2, ge=0.0, le=2.0),
    max_tokens: int = Form(128, ge=16, le=1024),
    scene_threshold: float = Form(0.35, ge=0.0, le=1.0),
    scene_detector: str = Form(settings.scene_detector),
    clip_threshold: float = Form(settings.default_clip_scene_threshold, ge=0.0, le=1.0),
    sample_fps: float = Form(1.0, ge=0.2, le=5.0),
    translation_model: str = Form("opus_mt"),
    visual_model: str = Form(settings.default_visual_model),
    summary_model: str = Form(settings.default_summary_model),
    summary_temperature: float = Form(settings.default_summary_temperature, ge=0.0, le=2.0),
    summary_max_tokens: int = Form(settings.default_summary_max_tokens, ge=32, le=1024),
    visual_model_a: str | None = Form(default=None),
    visual_model_b: str | None = Form(default=None),
    compute_device: str = Form("mps"),
    reference_text: str | None = Form(default=None),
    lengths: str = Form("short,normal,long"),
) -> CompareVideoResponse:
    parsed_lengths = _parse_lengths(lengths)
    request_info = {
        "endpoint": "/api/compare-video",
        "request": {
            "video": _upload_meta(video),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "scene_threshold": scene_threshold,
            "scene_detector": scene_detector,
            "clip_threshold": clip_threshold,
            "sample_fps": sample_fps,
            "translation_model": translation_model,
            "visual_model": visual_model,
            "summary_model": summary_model,
            "summary_temperature": summary_temperature,
            "summary_max_tokens": summary_max_tokens,
            "visual_model_a": visual_model_a,
            "visual_model_b": visual_model_b,
            "compute_device": compute_device,
            "reference_text": reference_text,
            "lengths": parsed_lengths,
        },
    }

    allowed = {"video/mp4", "video/quicktime", "video/x-msvideo", "video/x-matroska"}
    if (video.content_type or "").lower() not in allowed:
        raise HTTPException(status_code=400, detail="Formato de video no soportado.")
    if compute_device not in {"mps", "cpu"}:
        raise HTTPException(status_code=400, detail="compute_device debe ser 'mps' o 'cpu'.")
    if scene_detector not in {"hsv", "clip", "hybrid"}:
        raise HTTPException(status_code=400, detail="scene_detector debe ser 'hsv', 'clip' o 'hybrid'.")

    services = request.app.state.services
    if summary_model not in services.summary.available_models():
        raise HTTPException(status_code=400, detail=f"summary_model no soportado: {summary_model}.")
    available_models = services.moondream.available_models()
    model_a, model_b = _parse_compare_models(
        visual_model=visual_model,
        visual_model_a=visual_model_a,
        visual_model_b=visual_model_b,
        available=available_models,
    )
    temp_path = _save_upload_temp(video)
    model_groups: list[VideoModelComparison] = []
    video_duration_seconds = 0.0

    try:
        # Detectar keyframes una sola vez: la detección es determinista para los mismos parámetros.
        video_duration_seconds, keyframes = services.video._detect_scenes(
            video_path=str(temp_path),
            scene_threshold=scene_threshold,
            scene_detector=scene_detector,
            clip_threshold=clip_threshold,
            sample_fps=sample_fps,
        )

        for model_name in [model_a, model_b]:
            comparisons: list[VideoComparisonEntry] = []
            for length in parsed_lengths:
                t0 = time.perf_counter()
                # Reutilizar keyframes ya detectados: solo VLM + traducción por cada combinación.
                scenes = services.video._describe_keyframes(
                    keyframes=keyframes,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    caption_length=length,
                    translation_model=translation_model,
                    visual_model=model_name,
                )
                inference_seconds = round(time.perf_counter() - t0, 3)

                # Liberar el VLM antes del resumen si comparten modelo (evita doble carga en MPS).
                if summary_model == "qwen2.5-instruct" and model_name == "qwen2.5-vl-3b":
                    services.moondream.unload_model(model_name)
                final_summary_es, summary_backend = services.summary.summarize(
                    scenes=scenes,
                    length=length,
                    model_name=summary_model,
                    temperature=summary_temperature,
                    max_tokens=summary_max_tokens,
                )
                audio_url = _safe_audio_url(services, final_summary_es, f"compare-video-{model_name}-{length}")

                metrics = None
                if reference_text:
                    metrics = services.metrics.evaluate(final_summary_es, reference_text, device=compute_device)

                comparisons.append(
                    VideoComparisonEntry(
                        length=length,
                        scene_count=len(scenes),
                        description_es=final_summary_es,
                        scenes=scenes,
                        summary_backend=summary_backend,
                        audio_url=audio_url,
                        inference_seconds=inference_seconds,
                        word_count=len(final_summary_es.split()),
                        persons_detected=_count_person_mentions(final_summary_es),
                        objects_detected=_count_content_words(final_summary_es),
                        metrics=metrics,
                    )
                )

            model_groups.append(
                VideoModelComparison(
                    visual_model=model_name,
                    vision_backend=services.moondream.backend_for_model(model_name),
                    comparisons=comparisons,
                )
            )
            # Liberar MPS antes de cargar el siguiente modelo para evitar OOM.
            services.moondream.unload_model(model_name)

        response_model = CompareVideoResponse(
            models=model_groups,
            lengths=parsed_lengths,
            video_duration_seconds=video_duration_seconds,
            temperature=temperature,
            max_tokens=max_tokens,
            translation_model=translation_model,
            compute_device=compute_device,
            scene_threshold=scene_threshold,
            scene_detector=scene_detector,
            clip_threshold=clip_threshold,
            sample_fps=sample_fps,
            summary_model=summary_model,
            summary_temperature=summary_temperature,
            summary_max_tokens=summary_max_tokens,
        )
        _append_log({**request_info, "status": "ok", "response": response_model.model_dump()})
        return response_model
    except ValueError as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        temp_path.unlink(missing_ok=True)


@router.post("/export/image-description")
def export_image_description(
    request: Request,
    payload: dict[str, Any],
    format: str = "txt",
) -> dict[str, str]:
    """
    Exporta una descripción de imagen a formato TXT.
    
    Recibe la respuesta de /describe-image y retorna un reporte formateado
    con el contenido completo para descargar.
    """
    services = request.app.state.services
    response_payload, export_context = _extract_export_payload(payload)
    response_data = _parse_response_model(response_payload, ImageDescriptionResponse)
    try:
        rendered, extension, mime_type = services.export.format_image_description(
            response_data,
            format=format,
            export_context=export_context,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "report": rendered,
        "filename": f"image_description_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.{extension}",
        "mime_type": mime_type,
    }


@router.post("/export/video-description")
def export_video_description(
    request: Request,
    payload: dict[str, Any],
    format: str = "txt",
) -> dict[str, str]:
    """
    Exporta una descripción de video a formato TXT.
    
    Recibe la respuesta de /describe-video y retorna un reporte formateado
    con el contenido completo para descargar.
    """
    services = request.app.state.services
    response_payload, export_context = _extract_export_payload(payload)
    response_data = _parse_response_model(response_payload, VideoDescriptionResponse)
    try:
        rendered, extension, mime_type = services.export.format_video_description(
            response_data,
            format=format,
            export_context=export_context,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "report": rendered,
        "filename": f"video_description_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.{extension}",
        "mime_type": mime_type,
    }


@router.post("/export/image-comparison")
def export_image_comparison(
    request: Request,
    payload: dict[str, Any],
    format: str = "txt",
) -> dict[str, str]:
    """
    Exporta una comparación de imagen a formato TXT.
    
    Recibe la respuesta de /compare-image y retorna un reporte formateado
    con el contenido completo para descargar.
    """
    services = request.app.state.services
    response_payload, export_context = _extract_export_payload(payload)
    response_data = _parse_response_model(response_payload, CompareImageResponse)
    try:
        rendered, extension, mime_type = services.export.format_image_comparison(
            response_data,
            format=format,
            export_context=export_context,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "report": rendered,
        "filename": f"image_comparison_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.{extension}",
        "mime_type": mime_type,
    }


@router.post("/export/video-comparison")
def export_video_comparison(
    request: Request,
    payload: dict[str, Any],
    format: str = "txt",
) -> dict[str, str]:
    """
    Exporta una comparación de video a formato TXT.
    
    Recibe la respuesta de /compare-video y retorna un reporte formateado
    con el contenido completo para descargar.
    """
    services = request.app.state.services
    response_payload, export_context = _extract_export_payload(payload)
    response_data = _parse_response_model(response_payload, CompareVideoResponse)
    try:
        rendered, extension, mime_type = services.export.format_video_comparison(
            response_data,
            format=format,
            export_context=export_context,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "report": rendered,
        "filename": f"video_comparison_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.{extension}",
        "mime_type": mime_type,
    }
