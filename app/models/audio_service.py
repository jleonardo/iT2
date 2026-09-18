from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

from app.core.config import Settings


_AUDIO_MAX_FILES = 50


class AudioDescriptionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._say_cmd = shutil.which("say")
        self._afconvert_cmd = shutil.which("afconvert")
        self.settings.audio_output_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup_old_audio()
        self._coqui_tts = None
        self._coqui_checked = False

    def _cleanup_old_audio(self) -> None:
        audio_files = sorted(
            self.settings.audio_output_dir.glob("*.m4a"),
            key=lambda p: p.stat().st_mtime,
        ) + sorted(
            self.settings.audio_output_dir.glob("*.aiff"),
            key=lambda p: p.stat().st_mtime,
        ) + sorted(
            self.settings.audio_output_dir.glob("*.wav"),
            key=lambda p: p.stat().st_mtime,
        )
        for old_file in audio_files[:-_AUDIO_MAX_FILES]:
            old_file.unlink(missing_ok=True)

    def _load_coqui_tts(self):
        """Lazy load Coqui TTS model from local path."""
        if self._coqui_checked:
            return self._coqui_tts

        self._coqui_checked = True
        model_dir = self.settings.coqui_model_path
        config_path = model_dir / "config.json"
        checkpoint_path = model_dir / "model.pth"

        if not checkpoint_path.exists() or not config_path.exists():
            return None

        try:
            from TTS.api import TTS

            self._coqui_tts = TTS(
                model_path=str(model_dir),
                config_path=str(config_path),
                gpu=self.settings.coqui_use_gpu,
            )
        except Exception as e:
            print(f"Error loading Coqui TTS: {e}")
            self._coqui_tts = None

        return self._coqui_tts

    def _synthesize_with_system(self, cleaned: str, stem: str) -> str | None:
        """Synthesize using macOS system voice."""
        if not self._say_cmd:
            return None

        output_path = self.settings.audio_output_dir / f"{stem}.m4a"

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
            else:
                output_path = self.settings.audio_output_dir / f"{stem}.aiff"
                temp_aiff.replace(output_path)
                return f"{self.settings.audio_url_prefix}/{output_path.name}"
        finally:
            temp_aiff.unlink(missing_ok=True)

        return f"{self.settings.audio_url_prefix}/{output_path.name}"

    def _synthesize_with_coqui(self, cleaned: str, stem: str) -> str | None:
        """Synthesize using Coqui XTTS-v2."""
        tts = self._load_coqui_tts()
        if tts is None:
            return None

        wav_path = self.settings.audio_output_dir / f"{stem}.wav"
        m4a_path = self.settings.audio_output_dir / f"{stem}.m4a"

        # Use bundled Spanish sample as reference speaker
        model_dir = self.settings.coqui_model_path
        speaker_wav = str(model_dir / "samples" / "es_sample.wav")

        try:
            # Synthesize to WAV using Coqui XTTS-v2
            tts.tts_to_file(
                text=cleaned,
                speaker_wav=speaker_wav,
                language=self.settings.coqui_language,
                file_path=str(wav_path),
            )

            # Convert WAV to M4A if afconvert available
            if self._afconvert_cmd and wav_path.exists():
                subprocess.run(
                    [
                        self._afconvert_cmd,
                        "-f",
                        "m4af",
                        "-d",
                        "aac ",
                        str(wav_path),
                        str(m4a_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                wav_path.unlink(missing_ok=True)
                return f"{self.settings.audio_url_prefix}/{m4a_path.name}"
            else:
                # Fallback: return WAV if conversion fails
                return f"{self.settings.audio_url_prefix}/{wav_path.name}"

        except Exception as e:
            print(f"Error in Coqui synthesis: {e}")
            wav_path.unlink(missing_ok=True)
            m4a_path.unlink(missing_ok=True)
            return None

    def synthesize(self, text: str, prefix: str) -> str | None:
        """Synthesize audio using configured backend."""
        cleaned = " ".join(text.split())
        if not cleaned:
            return None

        stem = f"{prefix}-{uuid4().hex[:12]}"
        backend = self.settings.audio_backend.lower().strip()

        if backend == "coqui":
            result = self._synthesize_with_coqui(cleaned, stem)
            if result is not None:
                return result
            # Fallback to system if coqui fails
            return self._synthesize_with_system(cleaned, stem)

        if backend == "system":
            return self._synthesize_with_system(cleaned, stem)

        return None