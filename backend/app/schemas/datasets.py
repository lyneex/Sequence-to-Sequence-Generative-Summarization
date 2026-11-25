"""Dataset contracts."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DatasetInfo(BaseModel):
    id: str
    name: str
    description: str
    task: str
    source: str
    languages: list[str]
    splits: list[str] = Field(default_factory=lambda: ["train", "validation", "test"])
    local: bool = True
    requires_ml: bool = False
    citation: str | None = None


class PreviewRow(BaseModel):
    input: str
    target: str


class DatasetPreview(BaseModel):
    dataset: str
    language: str
    split: str
    total: int
    rows: list[PreviewRow]
