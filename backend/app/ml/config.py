"""Training / evaluation configuration (YAML friendly)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class TrainConfig(BaseModel):
    # model / data
    model_name: str = "ai4bharat/IndicBARTSS"
    dataset_name: str = "indicnlg"
    language: str = "hi"
    train_split: str = "train"
    validation_split: str = "validation"
    test_split: str = "test"
    output_dir: str = "artifacts/training/indicbart-ss"
    max_train_samples: int | None = 2000
    max_eval_samples: int | None = 200

    # tokenization
    max_input_length: int = 512
    max_target_length: int = 128

    # optimisation
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    gradient_accumulation_steps: int = 1
    fp16: bool = False
    seed: int = 42
    save_total_limit: int = 2
    logging_steps: int = 50
    dataloader_num_workers: int = 0
    report_to: str = "none"
    early_stopping_patience: int = 1

    # generation
    num_beams: int = 4
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 3

    # objective 2: vocabulary / embedding sharing
    tie_word_embeddings: bool = True
    init_untied_from_encoder: bool = True

    # evaluation CLI
    model_path: str | None = None
    split: str = "test"
    limit: int | None = 100
    bertscore: bool = True
    faithfulness: bool = True
    json_out: str | None = None


def load_train_config(path: str | Path, overrides: list[str] | None = None) -> TrainConfig:
    data: dict[str, Any] = {}
    config_path = Path(path)
    if config_path.exists():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    elif config_path.suffix in {".yaml", ".yml"}:
        raise FileNotFoundError(f"Config file not found: {config_path}")

    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Override must look like key=value, got {override!r}")
        key, raw_value = override.split("=", 1)
        key = key.strip()
        try:
            value = yaml.safe_load(raw_value)
        except yaml.YAMLError:
            value = raw_value
        if value == "null":
            value = None
        data[key] = value
    return TrainConfig(**data)


def config_to_yaml(config: TrainConfig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return path


# Fields that are only relevant to the evaluation CLI but harmless in training YAML.
EVAL_ONLY_FIELDS = {"model_path", "split", "limit", "bertscore", "faithfulness", "json_out"}
