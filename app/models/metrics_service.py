from __future__ import annotations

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
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._sentence_model: SentenceTransformer | None = None

    def _load_sentence_model(self) -> SentenceTransformer:
        if self._sentence_model is None:
            self._sentence_model = SentenceTransformer(
                str(self.settings.semascore_model_path),
                device=self.device,
            )
        return self._sentence_model

    def _resolve_device(self, device: str | None) -> str:
        return device or self.device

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

    def evaluate(
        self,
        generated_es: str,
        reference_es: str,
        device: str | None = None,
    ) -> EvaluationScores:
        p, r, f1 = self.bertscore(generated_es, reference_es, device=device)
        sema = self.semascore(generated_es, reference_es, device=device)
        return EvaluationScores(
            bertscore_precision=p,
            bertscore_recall=r,
            bertscore_f1=f1,
            semascore=sema,
        )
