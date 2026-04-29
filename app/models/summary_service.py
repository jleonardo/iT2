from __future__ import annotations

from typing import Any

import torch

from app.core.config import Settings
from app.schemas.dtos import SceneDescription


class FinalSummaryService:
    """Builds final ES summaries from scene-level descriptions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._loaded_qwen: dict[str, Any] | None = None

    def available_models(self) -> list[str]:
        return ["baseline", "qwen2.5-instruct"]

    def summarize(
        self,
        scenes: list[SceneDescription],
        length: str,
        model_name: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str]:
        if not scenes:
            return "", "none"

        chosen = (model_name or "").strip().lower() or self.settings.default_summary_model
        if chosen not in self.available_models():
            raise ValueError(f"summary_model no soportado: {chosen}")

        if chosen == "baseline":
            return self._baseline_summary(scenes=scenes, length=length), "rules"

        return self._qwen_summary(
            scenes=scenes,
            length=length,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def _baseline_summary(self, scenes: list[SceneDescription], length: str) -> str:
        limit_by_length = {"short": 2, "normal": 5, "long": 10}
        limit = limit_by_length.get(length, 5)
        parts = [scene.description_es.strip() for scene in scenes if scene.description_es.strip()]
        if not parts:
            return ""
        return " ".join(parts[:limit]).strip()

    def _ensure_qwen_loaded(self) -> dict[str, Any]:
        if self._loaded_qwen is not None:
            return self._loaded_qwen

        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        model_path = self.settings.qwen25_vl_3b_hf_path
        if not model_path.exists():
            raise RuntimeError(
                f"No se encontro checkpoint local para resumen final en: {model_path}. "
                "Ejecuta scripts/prepare_models.py para modo offline."
            )

        dtype = torch.float16 if torch.backends.mps.is_available() else torch.float32
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path),
            local_files_only=self.settings.local_files_only,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        if torch.backends.mps.is_available():
            try:
                model = model.to("mps")
                backend = "transformers-mps"
            except RuntimeError:
                model = model.to("cpu")
                backend = "transformers-cpu"
        else:
            model = model.to("cpu")
            backend = "transformers-cpu"

        model.eval()
        processor = AutoProcessor.from_pretrained(
            str(model_path),
            local_files_only=self.settings.local_files_only,
        )
        self._loaded_qwen = {"model": model, "processor": processor, "backend": backend}
        return self._loaded_qwen

    def _qwen_summary(
        self,
        scenes: list[SceneDescription],
        length: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str]:
        loaded = self._ensure_qwen_loaded()
        model = loaded["model"]
        processor = loaded["processor"]

        style = {
            "short": "Entrega 1 oracion breve.",
            "normal": "Entrega 2 a 4 oraciones con contexto temporal.",
            "long": "Entrega 5 a 8 oraciones, claras y ordenadas en el tiempo.",
        }.get(length, "Entrega 2 a 4 oraciones con contexto temporal.")

        scene_lines = [f"[{s.timestamp}] {s.description_es}" for s in scenes]
        scene_block = "\n".join(scene_lines)
        prompt = (
            "Eres un asistente de resumen audiovisual en espanol. "
            "Resume las escenas sin inventar hechos nuevos, manteniendo orden temporal y evitando repeticiones. "
            f"{style}\n\n"
            "Escenas detectadas:\n"
            f"{scene_block}\n\n"
            "Resumen final:"
        )

        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        chat_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat_prompt], padding=True, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        do_sample = temperature > 0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        generated_ids = model.generate(**inputs, **gen_kwargs)
        input_ids = inputs.get("input_ids")
        trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(input_ids, generated_ids)
        ] if input_ids is not None else generated_ids

        output_text = processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return output_text.strip(), str(loaded["backend"])