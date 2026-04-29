#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download


def run_cmd(command: list[str]) -> None:
    print("[cmd]", " ".join(command))
    subprocess.run(command, check=True)


def download_model(repo_id: str, target_dir: Path) -> None:
    print(f"[download] {repo_id} -> {target_dir}")
    snapshot_download(repo_id=repo_id, local_dir=str(target_dir), local_dir_use_symlinks=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare local offline models for Moondream2 project")
    parser.add_argument("--models-dir", default="models", help="Base directory for all local models")
    parser.add_argument(
        "--skip-convert",
        action="store_true",
        help="Skip Moondream conversion step if you already have a converted MLX checkpoint.",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    moondream_hf_dir = models_dir / "moondream2-hf"
    moondream_mlx_dir = models_dir / "moondream2-mlx"
    llava_hf_dir = models_dir / "llava-v1.5-7b-hf"
    llava_mlx_dir = models_dir / "llava-v1.5-7b-mlx"
    qwen2_vl_hf_dir = models_dir / "qwen2-vl-2b-hf"
    qwen2_vl_mlx_dir = models_dir / "qwen2-vl-2b-mlx"
    qwen25_vl_3b_hf_dir = models_dir / "qwen2.5-vl-3b-hf"
    qwen25_vl_3b_mlx_dir = models_dir / "qwen2.5-vl-3b-mlx"
    opus_dir = models_dir / "translation-opus-en-es"
    nllb_dir = models_dir / "translation-nllb-en-es"
    bertscore_dir = models_dir / "bertscore-model"
    semascore_dir = models_dir / "sentence-transformer-model"
    clip_vit_b32_dir = models_dir / "clip-vit-b-32"
    bark_small_dir = models_dir / "bark-small"

    # 1) Download source checkpoints once.
    download_model("vikhyatk/moondream2", moondream_hf_dir)
    download_model("llava-hf/llava-1.5-7b-hf", llava_hf_dir)
    download_model("Qwen/Qwen2-VL-2B-Instruct", qwen2_vl_hf_dir)
    download_model("Qwen/Qwen2.5-VL-3B-Instruct", qwen25_vl_3b_hf_dir)
    download_model("Helsinki-NLP/opus-mt-en-es", opus_dir)
    download_model("facebook/nllb-200-distilled-600M", nllb_dir)
    download_model("bert-base-multilingual-cased", bertscore_dir)
    download_model("sentence-transformers/all-MiniLM-L6-v2", semascore_dir)
    download_model("openai/clip-vit-base-patch32", clip_vit_b32_dir)
    download_model("suno/bark-small", bark_small_dir)

    # 2) Convert Moondream/LLaVA HF checkpoints to MLX format when available.
    conversion_ready = moondream_mlx_dir.exists()
    llava_conversion_ready = llava_mlx_dir.exists()
    qwen2_vl_conversion_ready = qwen2_vl_mlx_dir.exists()
    qwen25_vl_3b_conversion_ready = qwen25_vl_3b_mlx_dir.exists()
    if not args.skip_convert:
        # Depending on mlx-vlm version, this command may be available as module or CLI.
        # Keep this command in sync with your installed mlx-vlm docs.
        try:
            run_cmd(
                [
                    "python",
                    "-m",
                    "mlx_vlm.convert",
                    "--hf-path",
                    str(moondream_hf_dir),
                    "--mlx-path",
                    str(moondream_mlx_dir),
                ]
            )
            conversion_ready = True
        except subprocess.CalledProcessError as exc:
            print(f"[warn] No se pudo convertir Moondream a MLX: {exc}")
            print("[warn] El proyecto seguira funcionando con el backend local de transformers.")

        try:
            run_cmd(
                [
                    "python",
                    "-m",
                    "mlx_vlm.convert",
                    "--hf-path",
                    str(llava_hf_dir),
                    "--mlx-path",
                    str(llava_mlx_dir),
                ]
            )
            llava_conversion_ready = True
        except subprocess.CalledProcessError as exc:
            print(f"[warn] No se pudo convertir LLaVA 1.5 7B a MLX: {exc}")
            print("[warn] LLaVA seguira disponible via backend transformers si el checkpoint HF existe.")

        try:
            run_cmd(
                [
                    "python",
                    "-m",
                    "mlx_vlm.convert",
                    "--hf-path",
                    str(qwen2_vl_hf_dir),
                    "--mlx-path",
                    str(qwen2_vl_mlx_dir),
                ]
            )
            qwen2_vl_conversion_ready = True
        except subprocess.CalledProcessError as exc:
            print(f"[warn] No se pudo convertir Qwen2-VL 2B a MLX: {exc}")
            print("[warn] Qwen2-VL seguira disponible via backend transformers en MPS/CPU.")

        try:
            run_cmd(
                [
                    "python",
                    "-m",
                    "mlx_vlm.convert",
                    "--hf-path",
                    str(qwen25_vl_3b_hf_dir),
                    "--mlx-path",
                    str(qwen25_vl_3b_mlx_dir),
                ]
            )
            qwen25_vl_3b_conversion_ready = True
        except subprocess.CalledProcessError as exc:
            print(f"[warn] No se pudo convertir Qwen2.5-VL 3B a MLX: {exc}")
            print("[warn] Qwen2.5-VL seguira disponible via backend transformers en MPS/CPU.")

    if conversion_ready and llava_conversion_ready and qwen2_vl_conversion_ready and qwen25_vl_3b_conversion_ready:
        print("[done] Models prepared. MLX and HF backends are available offline for Moondream, LLaVA, Qwen2-VL and Qwen2.5-VL.")
    else:
        print("[done] Models prepared. HF backend is available offline; one or more MLX conversions were skipped or failed.")


if __name__ == "__main__":
    main()
