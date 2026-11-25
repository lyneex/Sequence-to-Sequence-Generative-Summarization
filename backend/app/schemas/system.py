"""System / metadata contracts."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    environment: str
    model_backend: str
    torch_available: bool
    transformers_available: bool
    bertscore_available: bool
    training_api_enabled: bool
    uptime_seconds: float


class ModelInfo(BaseModel):
    id: str
    name: str
    checkpoint: str | None
    backend: str
    task: str
    languages: list[str]
    status: str
    description: str
    is_default: bool = False
    warning: str | None = None


class MetaResponse(BaseModel):
    app: str
    version: str
    description: str
    objectives: list[dict[str, str]]
    languages: list[dict[str, str]]
    features: list[str]
    default_model: str
    model_backend: str
    docs_url: str
    repository: str = "https://github.com/Mohamed-Kenawy/Text_Summarization_pipeline"
    paper: str = "https://arxiv.org/abs/2203.05437"
    metrics: list[str] = Field(default_factory=lambda: ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore", "Factual consistency"])
