"""Evaluation contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from .summarization import DecodingParams, FaithfulnessReport, MetricBundle, ModelRef


class EvalPair(BaseModel):
    reference: str | list[str] = Field(description="One or more gold summaries.")
    hypothesis: str | None = Field(
        default=None, description="System summary. If omitted it is generated from source."
    )
    source: str | None = None

    @field_validator("reference")
    @classmethod
    def _non_empty_reference(cls, value: str | list[str]) -> str | list[str]:
        if isinstance(value, str) and not value.strip():
            raise ValueError("reference must not be empty")
        if isinstance(value, list) and (not value or any(not v.strip() for v in value)):
            raise ValueError("reference list must contain non-empty strings")
        return value

    @property
    def references(self) -> list[str]:
        return [self.reference] if isinstance(self.reference, str) else self.reference


class EvaluateRequest(BaseModel):
    pairs: list[EvalPair] = Field(min_length=1, max_length=500)
    language: str = "auto"
    bertscore: bool = True
    faithfulness: bool = True


class DatasetEvaluationRequest(BaseModel):
    dataset: str = "indic_sample"
    language: str = "hi"
    split: str = "test"
    limit: int = Field(default=10, ge=1, le=500)
    model: str = "auto"
    decoding: DecodingParams = Field(default_factory=DecodingParams)
    bertscore: bool = True
    faithfulness: bool = True


class ExampleEvaluation(BaseModel):
    id: str
    source: str | None = None
    reference: str | list[str]
    hypothesis: str
    metrics: MetricBundle
    faithfulness: FaithfulnessReport | None = None
    model: ModelRef | None = None
    latency_ms: float | None = None


class AggregateMetrics(BaseModel):
    count: int
    rouge1: float
    rouge2: float
    rougeL: float
    rougeLsum: float | None = None
    bertscore_f1: float | None = None
    bertscore_backend: str | None = None
    faithfulness_score: float | None = None
    avg_latency_ms: float | None = None
    avg_compression_ratio: float | None = None
    scale: str = "0-1"


class EvaluationResponse(BaseModel):
    id: str
    created_at: str
    dataset: str | None = None
    language: str | None = None
    split: str | None = None
    model: ModelRef | None = None
    aggregate: AggregateMetrics
    examples: list[ExampleEvaluation]
    config: dict[str, Any] = Field(default_factory=dict)
    report_path: str | None = None
