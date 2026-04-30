from __future__ import annotations

from pydantic import BaseModel, Field


class SceneDescription(BaseModel):
    timestamp_seconds: float
    timestamp: str
    description_es: str


class EvaluationScores(BaseModel):
    bertscore_precision: float = Field(ge=0.0, le=1.0)
    bertscore_recall: float = Field(ge=0.0, le=1.0)
    bertscore_f1: float = Field(ge=0.0, le=1.0)
    semascore: float = Field(ge=0.0, le=1.0)
    comet_score: float | None = None


class ImageDescriptionResponse(BaseModel):
    visual_model: str
    vision_backend: str
    description_en: str
    description_es: str
    audio_url: str | None = None
    caption_length: str
    temperature: float
    max_tokens: int
    translation_model: str
    inference_seconds: float
    compute_device: str
    metrics: EvaluationScores | None = None


class VideoDescriptionResponse(BaseModel):
    visual_model: str
    vision_backend: str
    video_duration_seconds: float
    scene_count: int
    scenes: list[SceneDescription]
    final_summary_es: str = ""
    audio_url: str | None = None
    caption_length: str
    temperature: float
    max_tokens: int
    translation_model: str
    scene_threshold: float
    scene_detector: str = "hsv"
    clip_threshold: float | None = None
    sample_fps: float
    summary_model: str
    summary_backend: str = "pending"
    summary_temperature: float
    summary_max_tokens: int
    total_inference_seconds: float
    compute_device: str
    metrics: EvaluationScores | None = None


class VideoSummaryRequest(BaseModel):
    scenes: list[SceneDescription]
    caption_length: str = "normal"
    summary_model: str
    summary_temperature: float
    summary_max_tokens: int
    compute_device: str = "mps"
    reference_text: str | None = None


class VideoSummaryResponse(BaseModel):
    final_summary_es: str
    audio_url: str | None = None
    caption_length: str
    summary_model: str
    summary_backend: str
    summary_temperature: float
    summary_max_tokens: int
    compute_device: str
    inference_seconds: float
    metrics: EvaluationScores | None = None


class EvaluateRequest(BaseModel):
    generated_text: str
    reference_text: str
    source_text: str | None = None


class TranslationModelList(BaseModel):
    models: list[str]


class VisionModelList(BaseModel):
    models: list[str]


class SummaryModelList(BaseModel):
    models: list[str]


class ComparisonEntry(BaseModel):
    length: str
    description_en: str
    description_es: str
    audio_url: str | None = None
    inference_seconds: float
    word_count: int
    persons_detected: int
    objects_detected: int
    metrics: EvaluationScores | None = None


class ImageModelComparison(BaseModel):
    visual_model: str
    vision_backend: str
    comparisons: list[ComparisonEntry]


class CompareImageResponse(BaseModel):
    models: list[ImageModelComparison]
    lengths: list[str]
    temperature: float
    max_tokens: int
    translation_model: str
    compute_device: str


class VideoComparisonEntry(BaseModel):
    length: str
    scene_count: int
    description_es: str
    scenes: list[SceneDescription] = Field(default_factory=list)
    summary_backend: str = "none"
    audio_url: str | None = None
    inference_seconds: float
    word_count: int
    persons_detected: int
    objects_detected: int
    metrics: EvaluationScores | None = None


class VideoModelComparison(BaseModel):
    visual_model: str
    vision_backend: str
    comparisons: list[VideoComparisonEntry]


class CompareVideoResponse(BaseModel):
    models: list[VideoModelComparison]
    lengths: list[str]
    video_duration_seconds: float
    temperature: float
    max_tokens: int
    translation_model: str
    compute_device: str
    scene_threshold: float
    scene_detector: str = "hsv"
    clip_threshold: float | None = None
    sample_fps: float
    summary_model: str
    summary_temperature: float
    summary_max_tokens: int
