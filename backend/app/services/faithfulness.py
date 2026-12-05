"""Factual-consistency / hallucination analysis.

Abstractive summarizers can invent numbers, entities and polarity that never
appear in the source.  This module provides a transparent, dependency-free
audit that is always available, plus an optional NLI entailment signal:

* number support      - every number in the summary must occur in the source
* entity support      - Latin-script proper nouns / acronyms / quotes
* content support     - content-word coverage (morphology-tolerant)
* negation consistency- a negation added by the summary is a red flag
* optional NLI        - does the source entail the summary?

The resulting score is a *risk indicator*, not a proof of factuality.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.app.core.config import Settings, get_settings
from backend.app.schemas.summarization import (
    FaithfulnessComponent,
    FaithfulnessReport,
    SentenceSupport,
)
from backend.app.services.nli import NLIService
from backend.app.services.stopwords import negation_cues, stopwords
from backend.app.services.text_utils import extract_numbers, split_sentences, words

_LATIN_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9&.'’/-]{1,}(?:\s+(?:of|the|and|for|de|van|von)?\s*[A-Z][a-zA-Z0-9&.'’/-]+)*)\b"
)
_QUOTE_RE = re.compile(r"[\"“”']([^\"“”']{4,80})[\"“”']")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")

_ENTITY_STOPWORDS = {
    "the", "this", "that", "these", "those", "a", "an", "in", "on", "at", "by", "for",
    "with", "from", "as", "but", "and", "or", "it", "he", "she", "they", "we", "i",
    "however", "meanwhile", "after", "before", "during", "his", "her", "their", "its",
    "new", "last", "next", "first", "second", "third", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday", "sunday", "january", "february", "march", "april",
    "may", "june", "july", "august", "september", "october", "november", "december",
}


@dataclass
class _TermStats:
    terms: list[str]
    unsupported: list[str]
    coverage: float


class FaithfulnessService:
    def __init__(self, settings: Settings | None = None, nli: NLIService | None = None) -> None:
        self.settings = settings or get_settings()
        self.nli = nli or NLIService(self.settings)

    # ------------------------------------------------------------- public API
    def analyze(self, source: str, summary: str, language: str = "hi") -> FaithfulnessReport:
        source = (source or "").strip()
        summary = (summary or "").strip()
        if not source or not summary:
            return FaithfulnessReport(
                score=0.0,
                verdict="unsupported",
                components={},
                notes=["Source or summary is empty; factual consistency cannot be assessed."],
            )

        source_numbers = set(extract_numbers(source))
        summary_numbers = extract_numbers(summary)
        unsupported_numbers = [n for n in summary_numbers if n not in source_numbers]
        number_support = (
            1.0 - len(unsupported_numbers) / len(summary_numbers) if summary_numbers else 1.0
        )

        entities = self._entities(summary)
        entity_unsupported = [e for e in entities if not self._contains(source, e)]
        entity_support = (
            1.0 - len(entity_unsupported) / len(entities) if entities else 1.0
        )

        term_stats = self._term_stats(source, summary, language)
        negation_mismatch = self._negation_mismatch(source, summary, language)
        negation_score = 0.0 if negation_mismatch else 1.0

        components: dict[str, FaithfulnessComponent] = {}
        weights: dict[str, float] = {}
        if summary_numbers:
            weights["numbers"] = 0.35
            components["numbers"] = FaithfulnessComponent(
                score=round(number_support, 4),
                weight=0.0,
                detail=(
                    f"{len(summary_numbers) - len(unsupported_numbers)}/{len(summary_numbers)} "
                    "summary numbers occur in the source."
                ),
            )
        if entities:
            weights["entities"] = 0.25
            components["entities"] = FaithfulnessComponent(
                score=round(entity_support, 4),
                weight=0.0,
                detail=(
                    f"{len(entities) - len(entity_unsupported)}/{len(entities)} "
                    "named entities / quoted spans occur in the source."
                ),
            )
        weights["content"] = 0.30
        components["content"] = FaithfulnessComponent(
            score=round(term_stats.coverage, 4),
            weight=0.0,
            detail=(
                f"{len(term_stats.terms) - len(term_stats.unsupported)}/{len(term_stats.terms)} "
                "content terms are supported by the source."
            ),
        )
        weights["negation"] = 0.10
        components["negation"] = FaithfulnessComponent(
            score=negation_score,
            weight=0.0,
            detail=(
                "A negation cue appears in the summary but not in the source."
                if negation_mismatch
                else "No summary-only negation cue detected."
            ),
        )

        total_weight = sum(weights.values())
        base_score = sum(
            components[name].score * weight / total_weight for name, weight in weights.items()
        )
        for name, weight in weights.items():
            components[name].weight = round(weight / total_weight, 4)

        nli_result = self.nli.check(source, summary) if self.settings.nli_enabled else None
        if nli_result is not None:
            nli_score = float(nli_result.get("entailment", 0.0))
            components["nli"] = FaithfulnessComponent(
                score=round(nli_score, 4),
                weight=0.30,
                detail=f"NLI label: {nli_result.get('label')} (source entails summary: {nli_score:.3f}).",
            )
            score = 0.70 * base_score + 0.30 * nli_score
        else:
            score = base_score

        score = round(max(0.0, min(1.0, score)), 4)
        verdict = self._verdict(score)

        sentence_support = self._sentence_support(summary, source, language, source_numbers)
        notes = [
            "Heuristic consistency check: number/entity/content coverage plus negation cues.",
            "This is a risk indicator, not a formal factuality proof. Verify high-stakes claims manually.",
        ]
        if not summary_numbers:
            notes.append("The summary contains no explicit numbers, so the number check was skipped.")
        if not entities:
            notes.append("No Latin-script named entities were detected; entity check was skipped.")
        if not self.settings.nli_enabled:
            notes.append(
                "NLI entailment is disabled (set SUMM_NLI_ENABLED=true to enable a multilingual NLI model)."
            )

        return FaithfulnessReport(
            score=score,
            verdict=verdict,
            components=components,
            unsupported_numbers=unsupported_numbers,
            unsupported_entities=entity_unsupported,
            unsupported_terms=term_stats.unsupported[:12],
            negation_mismatch=negation_mismatch,
            sentence_support=sentence_support,
            nli=nli_result,
            notes=notes,
        )

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _verdict(score: float) -> str:
        if score >= 0.85:
            return "faithful"
        if score >= 0.70:
            return "mostly_faithful"
        if score >= 0.50:
            return "risky"
        return "unsupported"

    @staticmethod
    def _contains(source: str, needle: str) -> bool:
        return needle.lower() in source.lower()

    def _entities(self, text: str) -> list[str]:
        found: list[str] = []
        for match in _LATIN_ENTITY_RE.findall(text):
            phrase = match.strip(" .,'\"“”")
            tokens = [token for token in phrase.split() if token.lower() not in _ENTITY_STOPWORDS]
            phrase = " ".join(tokens)
            if len(phrase) < 2:
                continue
            if phrase.lower() in _ENTITY_STOPWORDS:
                continue
            if phrase not in found:
                found.append(phrase)
        for match in _ACRONYM_RE.findall(text):
            if match not in found:
                found.append(match)
        for match in _QUOTE_RE.findall(text):
            if match not in found:
                found.append(match)
        return found[:30]

    def _term_stats(self, source: str, summary: str, language: str) -> _TermStats:
        stops = stopwords(language)
        source_tokens = {token.lower() for token in words(source)}
        terms: list[str] = []
        for token in words(summary):
            lowered = token.lower()
            if len(lowered) < 2 or lowered in stops or token.isdigit():
                continue
            if lowered not in terms:
                terms.append(lowered)
        unsupported = [term for term in terms if not self._term_in_source(term, source_tokens)]
        coverage = 1.0 - len(unsupported) / len(terms) if terms else 1.0
        return _TermStats(terms=terms, unsupported=unsupported, coverage=coverage)

    @staticmethod
    def _term_in_source(term: str, source_tokens: set[str]) -> bool:
        if term in source_tokens:
            return True
        if len(term) < 4:
            return False
        for token in source_tokens:
            if len(token) < 4:
                continue
            if token.startswith(term) or term.startswith(token):
                return True
            # Morphological tolerance for Indic inflections, e.g. Hindi
            # "आतंकवादी" (singular) vs "आतंकवादियों" (oblique plural): the
            # stem is shared but the final vowel changes, so a prefix check
            # alone fails. Require a long common prefix relative to the
            # shorter token to avoid matching unrelated words.
            common = 0
            for left, right in zip(term, token, strict=False):
                if left != right:
                    break
                common += 1
            if common >= max(4, min(len(term), len(token)) - 2):
                return True
        return False

    def _negation_mismatch(self, source: str, summary: str, language: str) -> bool:
        cues = negation_cues(language)
        if not cues:
            return False
        summary_tokens = [token.lower() for token in words(summary)]
        source_tokens = [token.lower() for token in words(source)]
        summary_negative = any(any(cue in token for cue in cues) for token in summary_tokens)
        source_negative = any(any(cue in token for cue in cues) for token in source_tokens)
        return summary_negative and not source_negative

    def _sentence_support(
        self, summary: str, source: str, language: str, source_numbers: set[str]
    ) -> list[SentenceSupport]:
        stops = stopwords(language)
        source_tokens = {token.lower() for token in words(source)}
        results: list[SentenceSupport] = []
        for sentence in split_sentences(summary):
            nums = [n for n in extract_numbers(sentence) if n not in source_numbers]
            terms = [
                token.lower()
                for token in words(sentence)
                if len(token) >= 2
                and token.lower() not in stops
                and not token.isdigit()
            ]
            unique_terms = list(dict.fromkeys(terms))
            unsupported_terms = [
                term for term in unique_terms if not self._term_in_source(term, source_tokens)
            ]
            term_coverage = (
                1.0 - len(unsupported_terms) / len(unique_terms) if unique_terms else 0.5
            )
            number_score = 0.0 if nums else 1.0
            score = round(0.35 * number_score + 0.65 * term_coverage, 4)
            results.append(
                SentenceSupport(
                    sentence=sentence,
                    score=score,
                    unsupported_numbers=nums,
                    unsupported_terms=unsupported_terms[:8],
                )
            )
        return results
