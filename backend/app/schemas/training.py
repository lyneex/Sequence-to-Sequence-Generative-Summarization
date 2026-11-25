"""Training job contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class TrainingRequest(BaseModel):
    model_name: str = Field(default="ai4bharat/IndicBARTSS")
    dataset: str = "indicnlg"
    language: str = "hi"
    split: str = "train"
    validation_split: str = "validation"
    output_dir: str | None = None
    num_train_epochs: float = Field(default=1.0, gt=0, le=50)
    per_device_train_batch_size: int = Field(default=4, ge=1, le=64)
    per_device_eval_batch_size: int = Field(default=4, ge=1, le=64)
    learning_rate: float = Field(default=3e-5, gt=0, le=1e-2)
    weight_decay: float = Field(default=0.01, ge=0, le=1)
    warmup_ratio: float = Field(default=0.05, ge=0, le=1)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=64)
    max_input_length: int = Field(default=512, ge=32, le=2048)
    max_target_length: int = Field(default=128, ge=8, le=512)
    max_train_samples: int | None = Field(default=None, ge=1)
    max_eval_samples: int | None = Field(default=None, ge=1)
    num_beams: int = Field(default=4, ge=1, le=10)
    length_penalty: float = Field(default=1.0, ge=0, le=4)
    tie_word_embeddings: bool = True
    init_untied_from_encoder: bool = True
    fp16: bool = False
    seed: int = 42
    save_total_limit: int = 2
    logging_steps: int = 50
    report_to: str = "none"

    def to_ml_config(self) -> dict[str, Any]:
        data = self.model_dump()
        data["output_dir"] = self.output_dir or "artifacts/training/indicbart-ss"
        data["dataset_name"] = data.pop("dataset")
        data["train_split"] = data.pop("split")
        return data


class TrainingJob(BaseModel):
    id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    created_at: str
    started_at: str | None = None
    ended_at: str | None = None
    config: dict[str, Any]
    returncode: int | None = None
    log_tail: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] | None = None
    output_dir: str | None = None
