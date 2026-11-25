"""ROUGE + BERTScore evaluation.

ROUGE is computed with a Unicode-aware tokenizer so that Devanagari, Bengali,
Tamil, Telugu, etc. are not silently stripped (the upstream rouge-score
tokenizer only keeps ``[a-z0-9]``).  BERTScore requires the optional ``ml``
extra; when it is unavailable we return an explicitly-labelled surface proxy
instead of pretending to have a neural score.
"""

from __future__ import annotations

import importlib.util
import math
import time
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache

from rouge_score import rouge_scorer

from backend.app.core.config import Settings, get_settings
from backend.app.schemas.summarization import (
    BertScoreResult,
    MetricBundle,
    RougeScore,
)
from backend.app.services.stopwords import stopwords
from backend.app.services.text_utils import tokenize_unicode, words


class _UnicodeRougeTokenizer:
    """Adapter for rouge-score's tokenizer interface."""

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return tokenize_unicode(text)


_SCORER = rouge_scorer.RougeScorer(
    rouge_types=["rouge1", "rouge2", "rougeL"],
    use_stemmer=False,
    tokenizer=_UnicodeRougeTokenizer(),
)


@lru_cache(maxsize=1)
def bertscore_installed() -> bool:
    return bool(importlib.util.find_spec("bert_score") and importlib.util.find_spec("torch"))


class MetricsService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    # ------------------------------------------------------------------ ROUGE
    def rouge(self, hypothesis: str, references: Sequence[str]) -> dict[str, RougeScore]:
        refs = [ref for ref in references if ref and ref.strip()]
        if not hypothesis.strip() or not refs:
            zero = RougeScore(precision=0.0, recall=0.0, fmeasure=0.0)
            return {"rouge1": zero.model_copy(), "rouge2": zero.model_copy(), "rougeL": zero.model_copy()}

        best: dict[str, RougeScore] = {}
        for metric in ("rouge1", "rouge2", "rougeL"):
            best_score = None
            for ref in refs:
                score = _SCORER.score(target=ref, prediction=hypothesis)[metric]
                if best_score is None or score.fmeasure > best_score.fmeasure:
                    best_score = score
            assert best_score is not None
            best[metric] = RougeScore(
                precision=round(float(best_score.precision), 6),
                recall=round(float(best_score.recall), 6),
                fmeasure=round(float(best_score.fmeasure), 6),
            )
        return best

    # -------------------------------------------------------------- BERTScore
    def bertscore(
        self,
        candidates: Sequence[str],
        references: Sequence[Sequence[str]],
        language: str = "en",
    ) -> list[BertScoreResult]:
        if not candidates:
            return []
        if not self.settings.bertscore_enabled or not bertscore_installed():
            return [
                self._proxy(candidate, refs, language)
                for candidate, refs in zip(candidates, references, strict=True)
            ]

        started = time.perf_counter()
        best = [
            BertScoreResult(precision=0.0, recall=0.0, f1=0.0, backend="bert-score")
            for _ in candidates
        ]
        max_refs = max((len(refs) for refs in references), default=1)
        try:
            from bert_score import score as bert_score_fn

            for ref_index in range(max_refs):
                indices = [i for i, refs in enumerate(references) if ref_index < len(refs)]
                if not indices:
                    continue
                cands = [candidates[i] for i in indices]
                gold = [references[i][ref_index] for i in indices]
                precision, recall, f1 = bert_score_fn(
                    cands,
                    gold,
                    model_type=self.settings.bertscore_model,
                    batch_size=self.settings.bertscore_batch_size,
                    verbose=False,
                    device=None,
                )
                for position, index in enumerate(indices):
                    p = float(precision[position])
                    r = float(recall[position])
                    f = float(f1[position])
                    if f >= (best[index].f1 or 0.0):
                        best[index] = BertScoreResult(
                            precision=round(p, 6),
                            recall=round(r, 6),
                            f1=round(f, 6),
                            backend="bert-score",
                            model=self.settings.bertscore_model,
                            is_proxy=False,
                        )
            elapsed = (time.perf_counter() - started) * 1000.0
            for result in best:
                result.eval_latency_ms = round(elapsed / max(len(candidates), 1), 2)
            return best
        except Exception as exc:  # model download/device failures -> explicit proxy
            note = f"BERTScore unavailable ({type(exc).__name__}: {exc}). Returning a surface proxy."
            results = [
                self._proxy(candidate, refs, language)
                for candidate, refs in zip(candidates, references, strict=True)
            ]
            for result in results:
                result.note = note
            return results

    def _proxy(
        self, candidate: str, references: Sequence[str], language: str = "en"
    ) -> BertScoreResult:
        refs = [ref for ref in references if ref and ref.strip()]
        if not candidate.strip() or not refs:
            return BertScoreResult(
                precision=0.0,
                recall=0.0,
                f1=0.0,
                backend="surface-proxy",
                is_proxy=True,
                note="Empty candidate or reference.",
            )
        # Per-reference scores, max over references (consistent with ROUGE).
        best = (0.0, 0.0, 0.0)
        for ref in refs:
            p = _content_precision(candidate, ref, language)
            r = _content_recall(candidate, ref, language)
            f = _f1(p, r)
            char = _char_cosine(candidate, ref)
            combined = 0.55 * char + 0.45 * f
            if combined >= best[2]:
                best = (round(0.55 * char + 0.45 * p, 6), round(0.55 * char + 0.45 * r, 6), round(combined, 6))
        return BertScoreResult(
            precision=best[0],
            recall=best[1],
            f1=best[2],
            backend="surface-proxy",
            is_proxy=True,
            note=(
                "BERTScore is not installed. This is a character-trigram + content-word "
                "proxy, NOT a neural semantic score. Install requirements-ml.txt for real BERTScore."
            ),
        )

    # -------------------------------------------------------------- combined
    def score(
        self,
        hypothesis: str,
        references: Sequence[str],
        language: str = "en",
        include_bertscore: bool = True,
    ) -> MetricBundle:
        rouge = self.rouge(hypothesis, references)
        bert = None
        if include_bertscore:
            bert = self.bertscore([hypothesis], [list(references)], language)[0]
        return MetricBundle(
            rouge1=rouge["rouge1"],
            rouge2=rouge["rouge2"],
            rougeL=rouge["rougeL"],
            bertscore=bert,
            references=len(references),
        )


def _f1(precision: float, recall: float) -> float:
    if precision + recall <= 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _content_tokens(text: str, language: str) -> set[str]:
    stops = stopwords(language)
    return {
        token.lower()
        for token in words(text)
        if len(token) >= 2 and token.lower() not in stops and not token.isdigit()
    }


def _content_precision(candidate: str, reference: str, language: str = "en") -> float:
    cand = _content_tokens(candidate, language)
    ref = _content_tokens(reference, language)
    if not cand:
        return 0.0
    return len(cand & ref) / len(cand)


def _content_recall(candidate: str, reference: str, language: str = "en") -> float:
    cand = _content_tokens(candidate, language)
    ref = _content_tokens(reference, language)
    if not ref:
        return 0.0
    return len(cand & ref) / len(ref)


def _char_cosine(a: str, b: str, n: int = 3) -> float:
    left = _char_ngrams(a, n)
    right = _char_ngrams(b, n)
    if not left or not right:
        return 0.0
    common = left.keys() & right.keys()
    numerator = sum(left[key] * right[key] for key in common)
    denominator = math.sqrt(sum(v * v for v in left.values()) * sum(v * v for v in right.values()))
    return numerator / denominator if denominator else 0.0


def _char_ngrams(text: str, n: int) -> Counter[str]:
    normalized = " ".join(words(text.lower()))
    if not normalized:
        return Counter()
    if len(normalized) <= n:
        return Counter([normalized])
    return Counter(normalized[i : i + n] for i in range(len(normalized) - n + 1))
