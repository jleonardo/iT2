from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    project_name: str = "Moondream2 Local Vision API"
    api_prefix: str = "/api"

    base_dir: Path = Path(__file__).resolve().parents[2]
    model_root: Path = base_dir / "models"

    # Hugging Face checkpoint directory.
    moondream_hf_path: Path = model_root / "moondream2-hf"
    llava_hf_path: Path = model_root / "llava-v1.5-7b-hf"
    qwen2_vl_hf_path: Path = model_root / "qwen2-vl-2b-hf"
    qwen25_vl_3b_hf_path: Path = model_root / "qwen2.5-vl-3b-hf"

    # MLX VLM model directory (converted checkpoint).
    moondream_mlx_path: Path = model_root / "moondream2-mlx"
    llava_mlx_path: Path = model_root / "llava-v1.5-7b-mlx"
    qwen2_vl_mlx_path: Path = model_root / "qwen2-vl-2b-mlx"
    qwen25_vl_3b_mlx_path: Path = model_root / "qwen2.5-vl-3b-mlx"

    # Translation models (local paths).
    translation_opus_path: Path = model_root / "translation-opus-en-es"
    translation_nllb_path: Path = model_root / "translation-nllb-en-es"

    # Evaluation models (local paths).
    bertscore_model_path: Path = model_root / "bertscore-model"
    semascore_model_path: Path = model_root / "sentence-transformer-model"
    comet_model_path: Path = model_root / "wmt22-comet-da"
    enable_comet: bool = True

    # Scene detection models/settings (local paths).
    clip_vit_b32_path: Path = model_root / "clip-vit-b-32"
    scene_detector: str = "hsv"  # hsv | clip | hybrid
    default_clip_scene_threshold: float = 0.18

    model_backend: str = "auto"
    local_files_only: bool = True
    auto_download_models: bool = True
    auto_install_missing_deps: bool = False
    default_visual_model: str = "moondream2"
    default_summary_model: str = "qwen2.5-instruct"
    default_summary_temperature: float = 0.2
    default_summary_max_tokens: int = 160
    llava_quantization: str = "none"

    max_video_seconds: int = 180
    default_temperature: float = 0.2
    default_max_tokens: int = 128
    default_scene_threshold: float = 0.35
    default_sample_fps: float = 1.0

    # Audio backend settings.
    audio_backend: str = "system"  # system | coqui
    macos_voice: str = "Mónica"
    coqui_model_path: Path = model_root / "xtts-v2"
    coqui_language: str = "es"  # Spanish
    coqui_use_gpu: bool = False  # CPU by default for stability
    audio_output_dir: Path = base_dir / "app" / "views" / "static" / "generated_audio"
    audio_url_prefix: str = "/static/generated_audio"


settings = Settings()
