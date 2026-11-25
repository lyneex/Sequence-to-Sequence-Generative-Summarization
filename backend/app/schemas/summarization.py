"""Summarization request/response contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class DecodingParams(BaseModel):
    """Beam-search and length-control knobs forwarded to ``generate``.

    Beam search is enabled whenever ``num_beams > 1`` and is the default.  The
    length penalty follows the GNMT formulation: ``score = log P(y) / lp(y)``
    where ``lp(y) = ((5 + |y|) / 6) ** alpha``.  Values above 1.0 favour longer
    summaries, values below 1.0 favour shorter ones.
    """

    num_beams: int = Field(default=4, ge=1, le=10)
    length_penalty: float = Field(default=1.0, ge=0.0, le=4.0)
    no_repeat_ngram_size: int = Field(default=3, ge=0, le=10)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=3.0)
    min_length: int = Field(default=8, ge=1, le=256)
    max_length: int = Field(default=128, ge=8, le=512)
    early_stopping: bool = True
    do_sample: bool = False
    temperature: float = Field(default=1.0, ge=0.1, le=3.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0, le=200)

    @model_validator(mode="after")
    def _check_lengths(self) -> DecodingParams:
        if self.min_length >= self.max_length:
            raise ValueError("min_length must be smaller than max_length")
        return self


class SummarizeRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=60_000,
        description="Source sentence or document to summarize.",
        examples=["इसरो ने कहा कि चंद्रयान-3 मिशन की सभी प्रणालियाँ सामान्य हैं।"],
    )
    language: str = Field(default="hi", description="ISO code (hi, bn, ta, ...) or language name.")
    model: Literal["auto", "indicbart", "t5", "extractive", "mock"] = "auto"
    decoding: DecodingParams = Field(default_factory=DecodingParams)
    reference: str | None = Field(
        default=None,
        max_length=10_000,
        description="Optional gold summary. When supplied, ROUGE/BERTScore are computed.",
    )
    return_attention: bool = False
    return_faithfulness: bool = True

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be blank")
        return value


class BatchSummarizeRequest(BaseModel):
    items: list[SummarizeRequest] = Field(min_length=1, max_length=16)


class ModelRef(BaseModel):
    id: str
    backend: str
    checkpoint: str | None = None
    device: str | None = None
    is_proxy: bool = False


class RougeScore(BaseModel):
    precision: float = 0.0
    recall: float = 0.0
    fmeasure: float = 0.0


class BertScoreResult(BaseModel):
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    backend: str = "bert-score"
    model: str | None = None
    is_proxy: bool = False
    note: str | None = None
    eval_latency_ms: float | None = None


class MetricBundle(BaseModel):
    rouge1: RougeScore
    rouge2: RougeScore
    rougeL: RougeScore
    rougeLsum: RougeScore | None = None
    bertscore: BertScoreResult | None = None
    references: int = 1
    scale: str = "0-1"


class FaithfulnessComponent(BaseModel):
    score: float
    weight: float
    detail: str


class SentenceSupport(BaseModel):
    sentence: str
    score: float
    unsupported_numbers: list[str] = Field(default_factory=list)
    unsupported_terms: list[str] = Field(default_factory=list)


class FaithfulnessReport(BaseModel):
    score: float
    verdict: Literal["faithful", "mostly_faithful", "risky", "unsupported"]
    components: dict[str, FaithfulnessComponent]
    unsupported_numbers: list[str] = Field(default_factory=list)
    unsupported_entities: list[str] = Field(default_factory=list)
    unsupported_terms: list[str] = Field(default_factory=list)
    negation_mismatch: bool = False
    sentence_support: list[SentenceSupport] = Field(default_factory=list)
    nli: dict[str, Any] | None = None
    notes: list[str] = Field(default_factory=list)


class AttentionToken(BaseModel):
    token: str
    weight: float
    index: int


class AttentionReport(BaseModel):
    available: bool
    method: str
    tokens: list[AttentionToken] = Field(default_factory=list)
    top_spans: list[str] = Field(default_factory=list)
    note: str | None = None


class GenerationStats(BaseModel):
    latency_ms: float
    input_chars: int
    summary_chars: int
    input_tokens: int
    summary_tokens: int
    compression_ratio: float
    decoding: DecodingParams


class SummarizeResponse(BaseModel):
    id: str
    summary: str
    language: str
    model: ModelRef
    stats: GenerationStats
    metrics: MetricBundle | None = None
    faithfulness: FaithfulnessReport | None = None
    attention: AttentionReport | None = None
    warnings: list[str] = Field(default_factory=list)


class BatchSummarizeResponse(BaseModel):
    results: list[SummarizeResponse]
    count: int
    latency_ms: float
