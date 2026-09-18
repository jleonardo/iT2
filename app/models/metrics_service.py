from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import torch
from bert_score import score as bertscore_score
from sentence_transformers import SentenceTransformer, util

from app.core.config import Settings
from app.schemas.dtos import EvaluationScores

# bert-score requires explicit num_layers for models not in its built-in registry.
# Layer 9 is the empirically optimal layer for all BERT-base (12-layer) variants.
_BERT_NUM_LAYERS = 9


class MetricsService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        # CPU por defecto para no competir con VLMs; llamar set_device("mps") cuando el
        # VLM esté descargado y haya ancho de banda MPS libre (ej. fase 2 del benchmark).
        self.device = "cpu"
        self._sentence_model: SentenceTransformer | None = None
        self._comet_model: Any | None = None
        self._comet_checked = False

    def set_device(self, device: str) -> None:
        """Cambia el device de cómputo. Resetea el SentenceTransformer cacheado
        para que se recargue en el nuevo device en la próxima llamada."""
        self.device = device
        self._sentence_model = None

    def free_from_device(self) -> None:
        """Mueve los modelos de métricas a CPU y libera memoria MPS.
        Llamar entre VLMs para dejar espacio al siguiente modelo visual."""
        import gc as _gc
        if self._sentence_model is not None:
            try:
                self._sentence_model.to("cpu")
            except Exception:
                pass
            self._sentence_model = None
        # Clear BERTScore's internal global model cache
        try:
            from bert_score import utils as _bsu
            if hasattr(_bsu, "model_dict"):
                _bsu.model_dict.clear()
        except Exception:
            pass
        self.device = "cpu"
        _gc.collect()
        try:
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
                torch.mps.empty_cache()
        except Exception:
            pass

    def _resolve_comet_checkpoint(self) -> Path | None:
        path = self.settings.comet_model_path
        if path.is_file() and path.suffix == ".ckpt":
            return path
        if path.is_dir():
            candidates = sorted(path.rglob("*.ckpt"))
            if candidates:
                return candidates[0]
        return None

    def _load_comet_model(self) -> Any | None:
        if not self.settings.enable_comet:
            return None
        if self._comet_checked:
            return self._comet_model

        self._comet_checked = True
        checkpoint = self._resolve_comet_checkpoint()
        if checkpoint is None:
            return None

        try:
            comet_module = importlib.import_module("comet")
            load_from_checkpoint = getattr(comet_module, "load_from_checkpoint")
        except Exception:
            return None

        try:
            self._comet_model = load_from_checkpoint(str(checkpoint))
        except Exception:
            self._comet_model = None
        return self._comet_model

    def _load_sentence_model(self) -> SentenceTransformer:
        if self._sentence_model is None:
            self._sentence_model = SentenceTransformer(
                str(self.settings.semascore_model_path),
                device=self.device,
            )
        return self._sentence_model

    def _resolve_device(self, device: str | None) -> str:
        return device or self.device

    def _comet_predict_attempts(self, preferred_device: str) -> list[dict[str, Any]]:
        normalized = (preferred_device or "").lower()

        if normalized == "mps" and torch.backends.mps.is_available():
            return [
                {"batch_size": 1, "progress_bar": False, "accelerator": "mps", "num_workers": 0},
                {"batch_size": 1, "progress_bar": False, "gpus": 1, "num_workers": 0},
                {"batch_size": 1, "progress_bar": False, "gpus": 0, "num_workers": 0},
            ]

        if normalized.startswith("cuda") and torch.cuda.is_available():
            return [
                {"batch_size": 1, "progress_bar": False, "gpus": 1, "num_workers": 0},
                {"batch_size": 1, "progress_bar": False, "gpus": 0, "num_workers": 0},
            ]

        return [{"batch_size": 1, "progress_bar": False, "gpus": 0, "num_workers": 0}]

    def _bertscore_model_arg(self) -> str:
        """Return the model identifier to pass to bert-score.

        If the local checkpoint directory exists and is non-empty use its path.
        Otherwise fall back to the canonical HuggingFace model name, which
        bert-score can download automatically on first use.
        """
        path = self.settings.bertscore_model_path
        if path.exists() and any(path.iterdir()):
            return str(path)
        return "bert-base-multilingual-cased"

    def bertscore(
        self,
        generated_es: str,
        reference_es: str,
        device: str | None = None,
    ) -> tuple[float, float, float]:
        p, r, f1 = bertscore_score(
            [generated_es],
            [reference_es],
            model_type=self._bertscore_model_arg(),
            num_layers=_BERT_NUM_LAYERS,
            rescale_with_baseline=False,
            device=self._resolve_device(device),
            verbose=False,
        )
        return float(p.mean().item()), float(r.mean().item()), float(f1.mean().item())

    def semascore(
        self,
        generated_es: str,
        reference_es: str,
        device: str | None = None,
    ) -> float:
        d = self._resolve_device(device)
        model = self._load_sentence_model()
        embeddings = model.encode(
            [generated_es, reference_es],
            convert_to_tensor=True,
            normalize_embeddings=True,
            device=d,
        )
        cosine = float(util.cos_sim(embeddings[0], embeddings[1]).item())
        return max(0.0, min(1.0, (cosine + 1.0) / 2.0))

    @staticmethod
    def _extract_comet_score(prediction: Any) -> float | None:
        raw = prediction
        if hasattr(prediction, "scores"):
            raw = prediction.scores
        elif isinstance(prediction, tuple) and prediction:
            raw = prediction[0]

        if isinstance(raw, (list, tuple)):
            if not raw:
                return None
            raw = raw[0]

        if hasattr(raw, "item"):
            try:
                raw = raw.item()
            except Exception:
                return None

        try:
            return float(raw)
        except Exception:
            return None

    def comet_score(
        self,
        source_text: str | None,
        mt_text: str,
        reference_es: str,
        device: str | None = None,
    ) -> float | None:
        if not source_text:
            return None

        model = self._load_comet_model()
        if model is None:
            return None

        sample = [{"src": source_text, "mt": mt_text, "ref": reference_es}]
        preferred_device = self._resolve_device(device)
        predict_attempts = self._comet_predict_attempts(preferred_device)

        try:
            prediction = None
            for kwargs in predict_attempts:
                try:
                    # COMET execution stays offline because only a local checkpoint is loaded.
                    prediction = model.predict(sample, **kwargs)
                    break
                except TypeError:
                    # Backward-compatible fallback for older COMET predict signatures.
                    prediction = model.predict(sample, batch_size=1, progress_bar=False)
                    break
                except Exception:
                    prediction = None
                    continue
            if prediction is None:
                return None
            return self._extract_comet_score(prediction)
        except Exception:
            return None

    def evaluate(
        self,
        generated_es: str,
        reference_es: str,
        device: str | None = None,
        source_text: str | None = None,
        mt_text: str | None = None,
    ) -> EvaluationScores:
        p, r, f1 = self.bertscore(generated_es, reference_es, device=device)
        sema = self.semascore(generated_es, reference_es, device=device)
        comet = self.comet_score(
            source_text=source_text,
            mt_text=mt_text or generated_es,
            reference_es=reference_es,
            device=device,
        )
        return EvaluationScores(
            bertscore_precision=p,
            bertscore_recall=r,
            bertscore_f1=f1,
            semascore=sema,
            comet_score=comet,
        )
