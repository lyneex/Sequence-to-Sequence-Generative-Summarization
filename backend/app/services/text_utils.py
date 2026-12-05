"""Text normalisation, tokenisation and language detection utilities."""

from __future__ import annotations

import html
import re
import unicodedata

from backend.app.core.languages import LANGUAGES, is_supported

_WHITESPACE_RE = re.compile(r"\s+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_GENERATED_TOKEN_RE = re.compile(r"</?s>|<pad>|<unk>|<2[a-zA-Z]{2,3}>")
_TOKEN_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)
_SENTENCE_RE = re.compile(r"(?<=[.!?।॥])\s+|\n+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")

# Unicode blocks -> default language for script detection.
_SCRIPT_RANGES: list[tuple[int, int, str]] = [
    (0x0900, 0x097F, "hi"),
    (0x0980, 0x09FF, "bn"),
    (0x0A00, 0x0A7F, "pa"),
    (0x0A80, 0x0AFF, "gu"),
    (0x0B00, 0x0B7F, "or"),
    (0x0B80, 0x0BFF, "ta"),
    (0x0C00, 0x0C7F, "te"),
    (0x0C80, 0x0CFF, "kn"),
    (0x0D00, 0x0D7F, "ml"),
]


def clean_text(text: str) -> str:
    """Normalise markup, unicode and whitespace while preserving Indic scripts."""
    if not text:
        return ""
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = unicodedata.normalize("NFKC", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def strip_generated_tokens(text: str) -> str:
    """Remove seq2seq control tags that ``skip_special_tokens`` can leave behind.

    IndicBART language tags (``<2hi>``) and ``</s>`` are added tokens, not always
    registered as special tokens, so they survive ``batch_decode`` and would leak
    into the summary (and into number/faithfulness checks).
    """
    text = _GENERATED_TOKEN_RE.sub(" ", text or "")
    return _WHITESPACE_RE.sub(" ", text).strip()


def words(text: str) -> list[str]:
    text = text.replace("\u0964", " ").replace("\u0965", " ").replace("\u0970", " ")
    return _TOKEN_RE.findall(text)


def tokenize_unicode(text: str) -> list[str]:
    """Unicode-aware tokenizer for ROUGE (the default rouge-score tokenizer is ASCII-only)."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u0964", " ").replace("\u0965", " ")
    return [token for token in _TOKEN_RE.findall(text) if token.strip("_")]


def split_sentences(text: str) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    sentences = [part.strip() for part in _SENTENCE_RE.split(text) if part.strip()]
    return sentences or [text]


def detect_language(text: str, default: str = "en") -> str:
    """Best-effort script based language detection (Devanagari -> Hindi)."""
    counts: dict[str, int] = {}
    for char in text:
        codepoint = ord(char)
        for start, end, code in _SCRIPT_RANGES:
            if start <= codepoint <= end:
                counts[code] = counts.get(code, 0) + 1
                break
        else:
            if char.isalpha() and codepoint < 0x0250:
                counts["en"] = counts.get("en", 0) + 1
    if not counts:
        return default
    code = max(counts, key=counts.get)
    return code if is_supported(code) else default


def normalize_digits(text: str) -> str:
    """Convert every Unicode decimal digit (Devanagari, Tamil, ...) to ASCII."""
    out: list[str] = []
    for char in text:
        try:
            digit = unicodedata.digit(char)
        except (TypeError, ValueError):
            out.append(char)
        else:
            out.append(str(digit))
    return "".join(out)


def extract_numbers(text: str) -> list[str]:
    text = normalize_digits(text)
    numbers: list[str] = []
    for match in _NUMBER_RE.findall(text):
        value = match.replace(",", "")
        value = value.rstrip(".")
        if value and value not in numbers:
            numbers.append(value)
    return numbers


def language_display(code: str) -> dict[str, str]:
    info = LANGUAGES.get(code)
    if not info:
        return {"code": code, "name": code, "native_name": code, "script": "Unknown"}
    return {
        "code": info["code"],
        "name": info["name"],
        "native_name": info["native_name"],
        "script": info["script"],
    }


def truncate_words(text: str, max_words: int) -> str:
    parts = text.split()
    if len(parts) <= max_words:
        return text
    return " ".join(parts[:max_words]).rstrip(",;:") + "…"


def compression_ratio(source: str, summary: str) -> float:
    source_len = max(len(source), 1)
    return round(len(summary) / source_len, 4)
