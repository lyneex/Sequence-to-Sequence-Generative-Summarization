"""Language metadata for the eleven Indic languages supported by IndicBART + English."""

from __future__ import annotations

from typing import TypedDict


class LanguageInfo(TypedDict):
    code: str
    name: str
    native_name: str
    script: str
    family: str
    sample_file: str


LANGUAGES: dict[str, LanguageInfo] = {
    "as": {
        "code": "as",
        "name": "Assamese",
        "native_name": "অসমীয়া",
        "script": "Bengali",
        "family": "Indo-Aryan",
        "sample_file": "as_sample.csv",
    },
    "bn": {
        "code": "bn",
        "name": "Bengali",
        "native_name": "বাংলা",
        "script": "Bengali",
        "family": "Indo-Aryan",
        "sample_file": "bn_sample.csv",
    },
    "gu": {
        "code": "gu",
        "name": "Gujarati",
        "native_name": "ગુજરાતી",
        "script": "Gujarati",
        "family": "Indo-Aryan",
        "sample_file": "gu_sample.csv",
    },
    "hi": {
        "code": "hi",
        "name": "Hindi",
        "native_name": "हिन्दी",
        "script": "Devanagari",
        "family": "Indo-Aryan",
        "sample_file": "hi_sample.csv",
    },
    "kn": {
        "code": "kn",
        "name": "Kannada",
        "native_name": "ಕನ್ನಡ",
        "script": "Kannada",
        "family": "Dravidian",
        "sample_file": "kn_sample.csv",
    },
    "ml": {
        "code": "ml",
        "name": "Malayalam",
        "native_name": "മലയാളം",
        "script": "Malayalam",
        "family": "Dravidian",
        "sample_file": "ml_sample.csv",
    },
    "mr": {
        "code": "mr",
        "name": "Marathi",
        "native_name": "मराठी",
        "script": "Devanagari",
        "family": "Indo-Aryan",
        "sample_file": "mr_sample.csv",
    },
    "or": {
        "code": "or",
        "name": "Odia",
        "native_name": "ଓଡ଼ିଆ",
        "script": "Odia",
        "family": "Indo-Aryan",
        "sample_file": "or_sample.csv",
    },
    "pa": {
        "code": "pa",
        "name": "Punjabi",
        "native_name": "ਪੰਜਾਬੀ",
        "script": "Gurmukhi",
        "family": "Indo-Aryan",
        "sample_file": "pa_sample.csv",
    },
    "ta": {
        "code": "ta",
        "name": "Tamil",
        "native_name": "தமிழ்",
        "script": "Tamil",
        "family": "Dravidian",
        "sample_file": "ta_sample.csv",
    },
    "te": {
        "code": "te",
        "name": "Telugu",
        "native_name": "తెలుగు",
        "script": "Telugu",
        "family": "Dravidian",
        "sample_file": "te_sample.csv",
    },
    "en": {
        "code": "en",
        "name": "English",
        "native_name": "English",
        "script": "Latin",
        "family": "Germanic",
        "sample_file": "en_sample.csv",
    },
}

INDIC_CODES: tuple[str, ...] = tuple(code for code in LANGUAGES if code != "en")
ALL_CODES: tuple[str, ...] = tuple(LANGUAGES)

#: Language identifiers understood by IndicBART's ``<2xx>`` control tokens.
INDICBART_LANGUAGE_TOKENS: dict[str, str] = {
    code: f"<2{code}>" for code in LANGUAGES
}


def is_supported(code: str) -> bool:
    return code in LANGUAGES


def is_indic(code: str) -> bool:
    return code in INDIC_CODES


def language_name(code: str) -> str:
    return LANGUAGES.get(code, {"name": code})["name"]


def resolve_language(value: str | None, default: str = "hi") -> str:
    """Normalise a language code or name (``Hindi`` -> ``hi``)."""
    if not value:
        return default
    value = value.strip()
    lower = value.lower()
    if lower in LANGUAGES:
        return lower
    for code, info in LANGUAGES.items():
        if lower == info["name"].lower() or lower == info["native_name"].lower():
            return code
    aliases = {
        "hindi": "hi",
        "english": "en",
        "bengali": "bn",
        "bangla": "bn",
        "assamese": "as",
        "gujarati": "gu",
        "kannada": "kn",
        "malayalam": "ml",
        "marathi": "mr",
        "oriya": "or",
        "odia": "or",
        "punjabi": "pa",
        "tamil": "ta",
        "telugu": "te",
        "eng": "en",
    }
    if lower in aliases:
        return aliases[lower]
    raise ValueError(f"Unsupported language: {value!r}. Supported: {', '.join(ALL_CODES)}")
