from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

from app.core.config import Settings


class AudioDescriptionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._say_cmd = shutil.which("say")
        self._afconvert_cmd = shutil.which("afconvert")
        self.settings.audio_output_dir.mkdir(parents=True, exist_ok=True)

    def synthesize(self, text: str, prefix: str) -> str | None:
        cleaned = " ".join(text.split())
        if not cleaned or not self._say_cmd:
            return None

        stem = f"{prefix}-{uuid4().hex[:12]}"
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