"""Dataset/tokenisation helpers shared by training and evaluation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from backend.app.ml.config import TrainConfig
from backend.app.services.datasets import DatasetService, Example
from backend.app.services.metrics import MetricsService
from backend.app.services.text_utils import clean_text


def is_indic_checkpoint(name: str) -> bool:
    lower = name.lower()
    return any(token in lower for token in ("indicbart", "indic-bart", "indic"))


def format_source(text: str, language: str, indic: bool) -> str:
    if indic:
        return f"{text} </s> <2{language}>"
    return f"summarize: {text}"


def format_target(target: str, language: str, indic: bool) -> str:
    if indic:
        return f"<2{language}> {target} </s>"
    return target


def load_examples(config: TrainConfig, split: str, limit: int | None) -> list[Example]:
    service = DatasetService()
    return service.load(
        config.dataset_name,
        language=config.language,
        split=split,
        limit=limit,
    )


def build_tokenized_dataset(
    examples: list[Example],
    tokenizer: Any,
    config: TrainConfig,
    *,
    indic: bool,
):
    from datasets import Dataset

    raw = Dataset.from_list(
        [
            {"id": example.id, "source": example.source, "target": example.target}
            for example in examples
        ]
    )

    def preprocess(batch: dict[str, list[str]]) -> dict[str, Any]:
        sources = [format_source(text, config.language, indic) for text in batch["source"]]
        targets = [format_target(text, config.language, indic) for text in batch["target"]]
        model_inputs = tokenizer(
            sources,
            max_length=config.max_input_length,
            truncation=True,
            add_special_tokens=not indic,
        )
        labels = tokenizer(
            targets,
            max_length=config.max_target_length,
            truncation=True,
            add_special_tokens=not indic,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return raw.map(
        preprocess,
        batched=True,
        remove_columns=raw.column_names,
        desc="Tokenising",
    )


def build_compute_metrics(tokenizer: Any, language: str) -> Callable[[Any], dict[str, float]]:
    metrics = MetricsService()

    def compute_metrics(eval_prediction: Any) -> dict[str, float]:
        predictions, labels = eval_prediction
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        decoded_predictions = tokenizer.batch_decode(
            predictions, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(
            labels, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        rouge1, rouge2, rougeL = [], [], []
        for prediction, reference in zip(decoded_predictions, decoded_labels, strict=True):
            scores = metrics.rouge(clean_text(prediction), [clean_text(reference)])
            rouge1.append(scores["rouge1"].fmeasure)
            rouge2.append(scores["rouge2"].fmeasure)
            rougeL.append(scores["rougeL"].fmeasure)
        return {
            "rouge1": float(np.mean(rouge1)),
            "rouge2": float(np.mean(rouge2)),
            "rougeL": float(np.mean(rougeL)),
        }

    return compute_metrics
