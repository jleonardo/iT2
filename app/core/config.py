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

    # MLX VLM model directory (converted checkpoint).
    moondream_mlx_path: Path = model_root / "moondream2-mlx"

    # Translation models (local paths).
    translation_opus_path: Path = model_root / "translation-opus-en-es"
    translation_nllb_path: Path = model_root / "translation-nllb-en-es"

    # Evaluation models (local paths).
    bertscore_model_path: Path = model_root / "bertscore-model"
    semascore_model_path: Path = model_root / "sentence-transformer-model"

    model_backend: str = "auto"
    local_files_only: bool = True

    max_video_seconds: int = 180
    default_temperature: float = 0.2
    default_max_tokens: int = 128
    default_scene_threshold: float = 0.35
    default_sample_fps: float = 1.0
    macos_voice: str = "Mónica"
    audio_output_dir: Path = base_dir / "app" / "views" / "static" / "generated_audio"
    audio_url_prefix: str = "/static/generated_audio"


settings = Settings()
