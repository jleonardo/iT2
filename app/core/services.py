from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings, settings
from app.models.audio_service import AudioDescriptionService
from app.models.export_service import ExportService
from app.models.metrics_service import MetricsService
from app.models.moondream_service import MoonDreamService
from app.models.summary_service import FinalSummaryService
from app.models.translation_service import LocalTranslator
from app.models.video_service import VideoService


@dataclass
class ServiceContainer:
    settings: Settings
    moondream: MoonDreamService
    translator: LocalTranslator
    audio: AudioDescriptionService
    metrics: MetricsService
    summary: FinalSummaryService
    video: VideoService
    export: ExportService


def build_services() -> ServiceContainer:
    translator = LocalTranslator(settings)
    audio = AudioDescriptionService(settings)
    moondream = MoonDreamService(settings)
    metrics = MetricsService(settings)
    summary = FinalSummaryService(settings, moondream=moondream)
    video = VideoService(settings=settings, moondream=moondream, translator=translator)
    export = ExportService()

    return ServiceContainer(
        settings=settings,
        moondream=moondream,
        translator=translator,
        audio=audio,
        metrics=metrics,
        summary=summary,
        video=video,
        export=export,
    )
