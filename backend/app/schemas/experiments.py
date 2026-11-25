"""Experiment contracts."""

from __future__ import annotations

from pydantic import BaseModel, Field


class VocabAnalysisRequest(BaseModel):
    model: str = "ai4bharat/IndicBARTSS"
    compare_model: str = "t5-small"
    languages: list[str] = Field(default_factory=lambda: ["hi", "bn", "ta", "en"])
    texts: dict[str, str] | None = Field(
        default=None,
        description="Optional per-language probe text. Defaults to the bundled samples.",
    )
    train_sentencepiece: bool = False
    sp_vocab_size: int = Field(default=8000, ge=500, le=64000)
