from __future__ import annotations

import contextlib
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from transformers import AutoProcessor, BarkModel

from app.core.config import Settings


class AudioDescriptionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._say_cmd = shutil.which("say")
        self._afconvert_cmd = shutil.which("afconvert")
        self.settings.audio_output_dir.mkdir(parents=True, exist_ok=True)
        self._bark_model: BarkModel | None = None
        self._bark_processor: AutoProcessor | None = None
        self._bark_checked = False

    def _resolve_bark_device(self) -> str:
        preferred = self.settings.bark_device.lower().strip()
        if preferred == "mps":
            return "mps" if torch.backends.mps.is_available() else "cpu"
        if preferred == "cpu":
            return "cpu"
        return "mps" if torch.backends.mps.is_available() else "cpu"

    def _load_bark(self) -> tuple[BarkModel, AutoProcessor] | None:
        if self._bark_checked:
            if self._bark_model is None or self._bark_processor is None:
                return None
            return self._bark_model, self._bark_processor

        self._bark_checked = True
        model_path = self.settings.bark_model_path
        if not model_path.exists():
            return None

        try:
            processor = AutoProcessor.from_pretrained(
                str(model_path),
                local_files_only=self.settings.local_files_only,
            )
            model = BarkModel.from_pretrained(
                str(model_path),
                local_files_only=self.settings.local_files_only,
            )
            model = model.to(self._resolve_bark_device())
            model.eval()
        except Exception:
            self._bark_model = None
            self._bark_processor = None
            return None

        self._bark_model = model
        self._bark_processor = processor
        return model, processor

    @staticmethod
    def _float_to_pcm16(audio: np.ndarray) -> np.ndarray:
        clipped = np.clip(audio, -1.0, 1.0)
        return (clipped * 32767.0).astype(np.int16)

    @staticmethod
    def _write_wav(path: Path, pcm16_audio: np.ndarray, sample_rate: int) -> None:
        with contextlib.closing(wave.open(str(path), "wb")) as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm16_audio.tobytes())

    def _finalize_audio_output(self, stem: str, wav_path: Path) -> str:
        if self._afconvert_cmd:
            output_path = self.settings.audio_output_dir / f"{stem}.m4a"
            subprocess.run(
                [
                    self._afconvert_cmd,
                    "-f",
                    "m4af",
                    "-d",
                    "aac ",
                    str(wav_path),
                    str(output_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            return f"{self.settings.audio_url_prefix}/{output_path.name}"

        output_path = self.settings.audio_output_dir / f"{stem}.wav"
        wav_path.replace(output_path)
        return f"{self.settings.audio_url_prefix}/{output_path.name}"

    def _synthesize_with_system(self, cleaned: str, stem: str) -> str | None:
        if not self._say_cmd:
            return None

        with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tmp:
            temp_aiff = Path(tmp.name)

        try:
            subprocess.run(
                [self._say_cmd, "-v", self.settings.macos_voice, "-o", str(temp_aiff), cleaned],
                check=True,
                capture_output=True,
                text=True,
            )

            if self._afconvert_cmd:
                output_path = self.settings.audio_output_dir / f"{stem}.m4a"
                subprocess.run(
                    [
                        self._afconvert_cmd,
                        "-f",
                        "m4af",
                        "-d",
                        "aac ",
                        str(temp_aiff),
                        str(output_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return f"{self.settings.audio_url_prefix}/{output_path.name}"

            output_path = self.settings.audio_output_dir / f"{stem}.aiff"
            temp_aiff.replace(output_path)
            return f"{self.settings.audio_url_prefix}/{output_path.name}"
        finally:
            temp_aiff.unlink(missing_ok=True)

    def _synthesize_with_bark(self, cleaned: str, stem: str) -> str | None:
        loaded = self._load_bark()
        if loaded is None:
            return None

        model, processor = loaded
        wav_path = self.settings.audio_output_dir / f"{stem}.wav"

        try:
            inputs = processor(
                text=[cleaned],
                voice_preset=self.settings.bark_voice_preset,
                return_tensors="pt",
            )
            model_device = next(model.parameters()).device
            inputs = {k: v.to(model_device) for k, v in inputs.items()}

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    do_sample=self.settings.bark_do_sample,
                    temperature=self.settings.bark_temperature,
                )

            waveform = generated.detach().float().cpu().numpy().squeeze()
            if waveform.ndim == 0:
                return None

            sample_rate = int(getattr(model.generation_config, "sample_rate", 24000))
            pcm16 = self._float_to_pcm16(waveform)
            self._write_wav(wav_path, pcm16, sample_rate)
            return self._finalize_audio_output(stem, wav_path)
        except Exception:
            wav_path.unlink(missing_ok=True)
            return None

    def synthesize(self, text: str, prefix: str) -> str | None:
        cleaned = " ".join(text.split())
        if not cleaned:
            return None

        stem = f"{prefix}-{uuid4().hex[:12]}"

        backend = self.settings.audio_backend.lower().strip()
        if backend == "bark":
            bark_result = self._synthesize_with_bark(cleaned, stem)
            if bark_result is not None:
                return bark_result

        return self._synthesize_with_system(cleaned, stem)