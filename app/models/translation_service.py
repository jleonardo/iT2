from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.core.config import Settings


@dataclass
class LoadedTranslator:
    tokenizer: AutoTokenizer
    model: AutoModelForSeq2SeqLM
    kind: str


class LocalTranslator:
    """Local EN->ES translator with selectable model."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        self.model_paths: dict[str, Path] = {
            "opus_mt": settings.translation_opus_path,
            "nllb": settings.translation_nllb_path,
        }
        self._loaded: dict[str, LoadedTranslator] = {}

    def available_models(self) -> list[str]:
        return sorted(self.model_paths.keys())

    def unload_all(self) -> None:
        """Mueve todos los modelos de traducción a CPU y libera memoria MPS."""
        import gc
        for name, loaded in list(self._loaded.items()):
            try:
                loaded.model.to("cpu")
            except Exception:
                pass
        self._loaded.clear()
        gc.collect()
        if self.device.type == "mps":
            try:
                torch.mps.synchronize()
                torch.mps.empty_cache()
            except Exception:
                pass

    def _load(self, model_name: str) -> LoadedTranslator:
        if model_name in self._loaded:
            return self._loaded[model_name]

        if model_name not in self.model_paths:
            raise ValueError(f"Translation model not supported: {model_name}")

        model_path = self.model_paths[model_name]
        if not model_path.exists():
            raise RuntimeError(
                f"Translation model path not found: {model_path}. Run scripts/prepare_models.py."
            )

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=self.settings.local_files_only,
        )
        dtype = torch.float16 if self.device.type == "mps" else torch.float32
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(model_path),
            local_files_only=self.settings.local_files_only,
            torch_dtype=dtype,
        ).to(self.device)

        kind = "nllb" if model_name == "nllb" else "opus"
        loaded = LoadedTranslator(tokenizer=tokenizer, model=model, kind=kind)
        self._loaded[model_name] = loaded
        return loaded

    @staticmethod
    def _resolve_nllb_lang_id(tokenizer: AutoTokenizer, lang_code: str) -> int:
        """Resolves language token id across slow/fast NLLB tokenizer variants."""
        lang_id = None

        mapping = getattr(tokenizer, "lang_code_to_id", None)
        if isinstance(mapping, dict):
            lang_id = mapping.get(lang_code)

        if lang_id is None and hasattr(tokenizer, "get_lang_id"):
            try:
                lang_id = tokenizer.get_lang_id(lang_code)
            except Exception:
                lang_id = None

        if lang_id is None and hasattr(tokenizer, "convert_tokens_to_ids"):
            lang_id = tokenizer.convert_tokens_to_ids(lang_code)

        unk_id = getattr(tokenizer, "unk_token_id", None)
        if lang_id is None or lang_id == unk_id or int(lang_id) < 0:
            raise RuntimeError(
                f"No se pudo resolver el id del idioma '{lang_code}' en el tokenizador NLLB local."
            )

        return int(lang_id)

    def translate(self, text_en: str, model_name: str = "opus_mt") -> str:
        if not text_en.strip():
            return ""

        loaded = self._load(model_name)

        if loaded.kind == "nllb":
            if hasattr(loaded.tokenizer, "src_lang"):
                loaded.tokenizer.src_lang = "eng_Latn"

            encoded = loaded.tokenizer(text_en, return_tensors="pt", truncation=True).to(self.device)
            target_lang_id = self._resolve_nllb_lang_id(loaded.tokenizer, "spa_Latn")
            generated = loaded.model.generate(
                **encoded,
                forced_bos_token_id=target_lang_id,
                max_new_tokens=256,
            )
        else:
            encoded = loaded.tokenizer(text_en, return_tensors="pt", truncation=True).to(self.device)
            generated = loaded.model.generate(**encoded, max_new_tokens=256)

        result = loaded.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        return result.strip()
