from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import cv2
from PIL import Image

from app.core.config import Settings
from app.models.moondream_service import MoonDreamService
from app.models.translation_service import LocalTranslator
from app.schemas.dtos import SceneDescription


@dataclass
class VideoDescribeResult:
    duration_seconds: float
    scenes: list[SceneDescription]


class VideoService:
    def __init__(
        self,
        settings: Settings,
        moondream: MoonDreamService,
        translator: LocalTranslator,
    ) -> None:
        self.settings = settings
        self.moondream = moondream
        self.translator = translator

    @staticmethod
    def _timestamp(seconds: float) -> str:
        delta = timedelta(seconds=float(seconds))
        total_seconds = int(delta.total_seconds())
        h = total_seconds // 3600
        m = (total_seconds % 3600) // 60
        s = total_seconds % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

    @staticmethod
    def _scene_change_score(prev_frame, curr_frame) -> float:
        prev_hsv = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2HSV)
        curr_hsv = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2HSV)

        hist_prev = cv2.calcHist([prev_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hist_curr = cv2.calcHist([curr_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])

        cv2.normalize(hist_prev, hist_prev)
        cv2.normalize(hist_curr, hist_curr)

        corr = cv2.compareHist(hist_prev, hist_curr, cv2.HISTCMP_CORREL)
        score = 1.0 - float(corr)
        return max(0.0, min(1.0, score))

    def describe_video(
        self,
        video_path: str,
        scene_threshold: float,
        sample_fps: float,
        temperature: float,
        max_tokens: int,
        caption_length: str,
        translation_model: str,
        visual_model: str = "moondream2",
    ) -> VideoDescribeResult:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("No se pudo abrir el video enviado.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration_seconds = frame_count / fps if fps > 0 else 0.0

        if duration_seconds > self.settings.max_video_seconds:
            cap.release()
            raise ValueError(
                f"El video dura {duration_seconds:.2f}s y supera el maximo permitido "
                f"de {self.settings.max_video_seconds}s."
            )

        sample_interval = max(1, int(round(fps / max(sample_fps, 0.01))))

        scenes: list[SceneDescription] = []
        prev_sampled_frame = None
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % sample_interval != 0:
                frame_idx += 1
                continue

            timestamp_seconds = frame_idx / fps if fps > 0 else 0.0
            start_new_scene = prev_sampled_frame is None

            if prev_sampled_frame is not None:
                diff_score = self._scene_change_score(prev_sampled_frame, frame)
                if diff_score >= scene_threshold:
                    start_new_scene = True

            if start_new_scene:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb)
                desc_en = self.moondream.describe_image(
                    pil_image,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    length=caption_length,
                    model_name=visual_model,
                )
                desc_es = self.translator.translate(desc_en, model_name=translation_model)
                scenes.append(
                    SceneDescription(
                        timestamp_seconds=round(timestamp_seconds, 2),
                        timestamp=self._timestamp(timestamp_seconds),
                        description_es=desc_es,
                    )
                )

            prev_sampled_frame = frame
            frame_idx += 1

        cap.release()

        return VideoDescribeResult(duration_seconds=round(duration_seconds, 2), scenes=scenes)
