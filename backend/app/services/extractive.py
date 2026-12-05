"""Extractive baseline and deterministic demo summarizer.

The demo backend never invents content: it selects and lightly compresses
source sentences.  It exists so the API/UI are fully functional without a
multi-gigabyte PyTorch install, and it doubles as the extractive baseline used
in the report's extractive-vs-abstractive discussion.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from backend.app.services.stopwords import stopwords
from backend.app.services.text_utils import clean_text, split_sentences, words

_LEADING_CONNECTORS = re.compile(
    r"^(?:however|moreover|furthermore|meanwhile|additionally|in addition|"
    r"इसके अलावा|इसके साथ ही|हालांकि|इसलिए|तथा|और)\s*[,;:–-]?\s*",
    re.IGNORECASE,
)
_ATTRIBUTION_PATTERNS = [
    re.compile(
        r"^[^.]{0,140}?\b(?:said|says|reported|announced|added|stated|confirmed|noted)\b"
        r"(?:\s+on\s+\w+)?\s+that\s+",
        re.IGNORECASE,
    ),
    re.compile(r"^[^।]{0,160}?(?:कहा|बताया|जानकारी दी|घोषित किया)\s+(?:कि|की)\s+"),
    re.compile(r"^[^।]{0,160}?(?:सांगितले|म्हणाले|जाहीर केले)\s+(?:की|कि)\s+"),
    re.compile(r"^[^।]{0,160}?(?:জানিয়েছে|বলেছে|ঘোষণা করেছে)\s+(?:যে|কি)\s+"),
]
_PARENTHETICAL = re.compile(r"\([^)]{0,200}\)")
_CLAUSE_SPLIT = re.compile(r"[,;–—]\s*")

_TERMINAL = {
    "hi": "।",
    "mr": "।",
    "bn": "।",
    "as": "।",
    "or": "।",
    "pa": "।",
    "en": ".",
    "gu": ".",
    "ta": ".",
    "te": ".",
    "kn": ".",
    "ml": ".",
}


class ExtractiveSummarizer:
    """Frequency + position + redundancy-aware sentence selector."""

    def __init__(self, max_words: int = 60, min_words: int = 8) -> None:
        self.max_words = max_words
        self.min_words = min_words

    def summarize(self, text: str, language: str = "en") -> str:
        text = clean_text(text)
        sentences = split_sentences(text)
        if not sentences:
            return ""
        if len(sentences) == 1:
            return self._finalize(
                [self._trim(self._compress(sentences[0]), self.max_words)], language
            )

        stops = stopwords(language)
        content_per_sentence = [
            [token.lower() for token in words(sentence) if token.lower() not in stops and len(token) >= 2]
            for sentence in sentences
        ]
        frequencies = Counter(token for tokens in content_per_sentence for token in set(tokens))
        max_frequency = max(frequencies.values(), default=1)

        scored: list[tuple[float, int, str]] = []
        for index, (sentence, tokens) in enumerate(
            zip(sentences, content_per_sentence, strict=True)
        ):
            if not tokens:
                score = 0.0
            else:
                score = sum(frequencies[token] / max_frequency for token in set(tokens))
                score /= math.sqrt(len(tokens))
                score += 1.2 if index == 0 else 0.45 if index == 1 else 0.0
                if any(char.isdigit() for char in sentence):
                    score += 0.35
                if len(tokens) < 4:
                    score -= 0.5
            scored.append((score, index, sentence))

        # Greedy selection with a redundancy penalty, capped by the word budget.
        selected: list[tuple[int, str]] = []
        used_words = 0
        for _, index, sentence in sorted(scored, key=lambda item: item[0], reverse=True):
            if used_words >= self.max_words and selected:
                break
            selected_tokens = {token for _, chosen in selected for token in words(chosen.lower())}
            overlap = len(set(content_per_sentence[index]) & selected_tokens) / max(
                len(set(content_per_sentence[index])), 1
            )
            if overlap > 0.65 and selected:
                continue
            compressed = self._compress(sentence)
            compressed_words = len(compressed.split())
            if compressed_words > self.max_words:
                compressed = self._trim(compressed, self.max_words)
                compressed_words = len(compressed.split())
            if selected and used_words + compressed_words > self.max_words:
                remaining = max(self.max_words - used_words, 6)
                compressed = self._trim(compressed, remaining)
                compressed_words = len(compressed.split())
            selected.append((index, compressed))
            used_words += compressed_words
            if used_words >= self.max_words:
                break

        if not selected:
            selected = [(0, self._compress(sentences[0]))]
        selected.sort(key=lambda item: item[0])
        return self._finalize([sentence for _, sentence in selected], language)

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _compress(sentence: str) -> str:
        sentence = _PARENTHETICAL.sub(" ", sentence)
        sentence = _LEADING_CONNECTORS.sub("", sentence.strip())
        for pattern in _ATTRIBUTION_PATTERNS:
            candidate = pattern.sub("", sentence, count=1).strip()
            if candidate != sentence and len(candidate.split()) >= 5:
                sentence = candidate
                break
        sentence = re.sub(r"\s+", " ", sentence).strip()
        if len(sentence.split()) > 45:
            clauses = [part.strip() for part in _CLAUSE_SPLIT.split(sentence) if part.strip()]
            rebuilt = clauses[0]
            for clause in clauses[1:]:
                if len((rebuilt + ", " + clause).split()) > 32:
                    break
                rebuilt += ", " + clause
            sentence = rebuilt
        return sentence

    @staticmethod
    def _trim(text: str, max_words: int) -> str:
        parts = text.split()
        if len(parts) <= max_words:
            return text
        head = " ".join(parts[:max_words])
        # Prefer ending on a clause boundary so the demo summary does not stop
        # mid-phrase; fall back to a word boundary when that would cut too much.
        boundary = max(
            head.rfind("।"),
            head.rfind("."),
            head.rfind(","),
            head.rfind(";"),
            head.rfind("–"),
            head.rfind("—"),
        )
        if boundary >= int(len(head) * 0.55):
            head = head[:boundary]
        return head.rstrip(",;:–—- ") + "…"

    @staticmethod
    def _finalize(sentences: list[str], language: str) -> str:
        cleaned: list[str] = []
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if not re.search(r"[.!?।॥…]$", sentence):
                sentence += _TERMINAL.get(language, ".")
            cleaned.append(sentence)
        return " ".join(cleaned)


class MockAbstractiveSummarizer:
    """Deterministic stand-in for IndicBART used when the ML stack is absent."""

    def __init__(self) -> None:
        self.name = "mock-abstractive"

    def summarize(
        self, text: str, language: str = "hi", max_words: int = 64, min_words: int = 8
    ) -> str:
        return ExtractiveSummarizer(max_words=max_words, min_words=min_words).summarize(
            text, language
        )
