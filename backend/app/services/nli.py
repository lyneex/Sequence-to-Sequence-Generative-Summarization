"""Optional NLI-based entailment check for factual consistency."""

from __future__ import annotations

import threading
from typing import Any

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import get_logger

log = get_logger(__name__)

_LOCK = threading.Lock()


class NLIService:
    """Lazy wrapper around a multilingual NLI pipeline.

    Disabled by default because the model is large (~560 MB). Enable with
    ``SUMM_NLI_ENABLED=true``. Any failure degrades gracefully to ``None`` so
    the heuristic faithfulness report is still served.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._pipeline: Any = None
        self._failed = False

    @property
    def enabled(self) -> bool:
        return bool(self.settings.nli_enabled)

    def _load(self) -> Any:
        if not self.enabled or self._failed:
            return None
        if self._pipeline is not None:
            return self._pipeline
        with _LOCK:
            if self._pipeline is not None or self._failed:
                return self._pipeline
            try:
                from transformers import pipeline

                device = -1
                if self.settings.device == "cuda":
                    device = 0
                self._pipeline = pipeline(
                    "text-classification",
                    model=self.settings.nli_model,
                    top_k=None,
                    device=device,
                )
                log.info("Loaded NLI model %s", self.settings.nli_model)
            except Exception as exc:  # pragma: no cover - depends on optional stack
                self._failed = True
                log.warning("NLI model unavailable: %s", exc)
        return self._pipeline

    def check(self, premise: str, hypothesis: str) -> dict[str, Any] | None:
        if not premise.strip() or not hypothesis.strip():
            return None
        pipe = self._load()
        if pipe is None:
            return None
        try:
            raw = pipe(
                {"text": premise[:4000], "text_pair": hypothesis[:1000]},
                truncation=True,
                max_length=512,
            )
            # Newer pipelines return [[{label, score}, ...]] or [{...}, ...].
            if raw and isinstance(raw[0], list):
                raw = raw[0]
            scores: dict[str, float] = {}
            for item in raw or []:
                label = str(item.get("label", "")).lower()
                if "entail" in label:
                    key = "entailment"
                elif "contra" in label:
                    key = "contradiction"
                else:
                    key = "neutral"
                scores[key] = round(float(item.get("score", 0.0)), 6)
            if not scores:
                return None
            label = max(scores, key=scores.get)
            return {
                "label": label,
                "scores": scores,
                "model": self.settings.nli_model,
                "entailment": scores.get("entailment", 0.0),
            }
        except Exception as exc:  # pragma: no cover
            log.warning("NLI inference failed: %s", exc)
            return None
