from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, CLIPModel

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
        self._clip_model: CLIPModel | None = None
        self._clip_processor: AutoProcessor | None = None
        self._clip_checked = False
        self._clip_device = "mps" if torch.backends.mps.is_available() else "cpu"

    @staticmethod
    def _timestamp(seconds: float) -> str:
        delta = timedelta(seconds=float(seconds))
        total_seconds = int(delta.total_seconds())
        h = total_seconds // 3600
        m = (total_seconds % 3600) // 60
        s = total_seconds % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

    @staticmethod
    def _scene_change_score_hsv(prev_frame: np.ndarray, curr_frame: np.ndarray) -> float:
        prev_hsv = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2HSV)
        curr_hsv = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2HSV)

        hist_prev = cv2.calcHist([prev_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hist_curr = cv2.calcHist([curr_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])

        cv2.normalize(hist_prev, hist_prev)
        cv2.normalize(hist_curr, hist_curr)

        corr = cv2.compareHist(hist_prev, hist_curr, cv2.HISTCMP_CORREL)
        score = 1.0 - float(corr)
        return max(0.0, min(1.0, score))

    def _load_clip(self) -> tuple[CLIPModel, AutoProcessor] | None:
        if self._clip_checked:
            if self._clip_model is None or self._clip_processor is None:
                return None
            return self._clip_model, self._clip_processor

        self._clip_checked = True
        clip_path = self.settings.clip_vit_b32_path
        if not clip_path.exists():
            return None

        try:
            processor = AutoProcessor.from_pretrained(
                str(clip_path),
                local_files_only=self.settings.local_files_only,
            )
            model = CLIPModel.from_pretrained(
                str(clip_path),
                local_files_only=self.settings.local_files_only,
            ).to(self._clip_device)
            model.eval()
        except Exception:
            self._clip_model = None
            self._clip_processor = None
            return None

        self._clip_model = model
        self._clip_processor = processor
        return model, processor

    def _clip_embedding(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        loaded = self._load_clip()
        if loaded is None:
            return None

        model, processor = loaded
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        try:
            with torch.inference_mode():
                inputs = processor(images=pil_image, return_tensors="pt")
                inputs = {k: v.to(self._clip_device) for k, v in inputs.items()}
                image_features = model.get_image_features(**inputs)
                image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
                vector = image_features[0].detach().float().cpu().numpy()
            return vector
        except Exception:
            return None

    @staticmethod
    def _scene_change_score_clip(prev_embedding: np.ndarray, curr_embedding: np.ndarray) -> float:
        cosine = float(np.dot(prev_embedding, curr_embedding))
        score = (1.0 - cosine) / 2.0
        return max(0.0, min(1.0, score))

    @staticmethod
    def _resolve_scene_detector(detector: str) -> str:
        normalized = (detector or "").strip().lower()
        if normalized in {"hsv", "clip", "hybrid"}:
            return normalized
        return "hsv"

    def describe_video(
        self,
        video_path: str,
        scene_threshold: float,
        scene_detector: str,
        clip_threshold: float,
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
        resolved_detector = self._resolve_scene_detector(scene_detector)

        scenes: list[SceneDescription] = []
        prev_sampled_frame = None
        prev_clip_embedding = None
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
                hsv_score = self._scene_change_score_hsv(prev_sampled_frame, frame)

                if resolved_detector == "hsv":
                    start_new_scene = hsv_score >= scene_threshold
                else:
                    curr_clip_embedding = self._clip_embedding(frame)
                    clip_score = None
                    if prev_clip_embedding is not None and curr_clip_embedding is not None:
                        clip_score = self._scene_change_score_clip(prev_clip_embedding, curr_clip_embedding)

                    if resolved_detector == "clip":
                        # Fallback to HSV if CLIP is unavailable in runtime.
                        start_new_scene = (clip_score if clip_score is not None else hsv_score) >= (
                            clip_threshold if clip_score is not None else scene_threshold
                        )
                    else:
                        # Hybrid mode combines both signals when CLIP is available.
                        if clip_score is None:
                            start_new_scene = hsv_score >= scene_threshold
                        else:
                            combined = 0.5 * hsv_score + 0.5 * clip_score
                            combined_threshold = 0.5 * scene_threshold + 0.5 * clip_threshold
                            start_new_scene = combined >= combined_threshold

                    prev_clip_embedding = curr_clip_embedding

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
            if prev_sampled_frame is not None and prev_clip_embedding is None and resolved_detector != "hsv":
                # Initialize first embedding lazily only when CLIP-based detection is active.
                prev_clip_embedding = self._clip_embedding(prev_sampled_frame)
            frame_idx += 1

        cap.release()

        return VideoDescribeResult(duration_seconds=round(duration_seconds, 2), scenes=scenes)
