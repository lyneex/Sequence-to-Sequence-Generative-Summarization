"""Fine-tune IndicBART / T5 with Hugging Face Seq2SeqTrainer."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

from backend.app.core.logging import configure_logging, get_logger
from backend.app.ml.config import TrainConfig, load_train_config
from backend.app.ml.data import (
    build_compute_metrics,
    build_tokenized_dataset,
    is_indic_checkpoint,
    load_examples,
)

log = get_logger("backend.app.ml.train")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a seq2seq summarization model.")
    parser.add_argument("--config", required=True, help="YAML config path.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value (repeatable).",
    )
    return parser.parse_args(argv)


def _untie_output_embeddings(model, init_from_encoder: bool) -> None:
    """Break input/output weight sharing, optionally copying the encoder weights first."""
    import torch

    output = model.get_output_embeddings()
    input_embeddings = model.get_input_embeddings()
    if output is None or input_embeddings is None:
        return
    if output.weight.data_ptr() != input_embeddings.weight.data_ptr():
        return
    if init_from_encoder:
        new_weight = input_embeddings.weight.detach().clone()
    else:
        new_weight = torch.empty_like(input_embeddings.weight)
        torch.nn.init.normal_(
            new_weight, mean=0.0, std=float(getattr(model.config, "init_std", 0.02))
        )
    output.weight = torch.nn.Parameter(new_weight.to(output.weight.device))
    model.config.tie_word_embeddings = False


def _configure_generation(model, tokenizer, config: TrainConfig, indic: bool) -> None:
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        generation_config.num_beams = config.num_beams
        generation_config.length_penalty = config.length_penalty
        generation_config.no_repeat_ngram_size = config.no_repeat_ngram_size
        generation_config.max_length = config.max_target_length
    if not indic:
        return
    try:
        language_token_id = tokenizer._convert_token_to_id_with_added_voc(
            f"<2{config.language}>"
        )
    except Exception:
        language_token_id = None
    if language_token_id is not None:
        model.config.decoder_start_token_id = language_token_id
        if hasattr(model, "generation_config"):
            model.generation_config.decoder_start_token_id = language_token_id


def _training_arguments(config: TrainConfig, output_dir: Path, has_eval: bool):
    from transformers import Seq2SeqTrainingArguments

    signature = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    strategy_key = "eval_strategy" if "eval_strategy" in signature else "evaluation_strategy"
    kwargs = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
        "weight_decay": config.weight_decay,
        "warmup_ratio": config.warmup_ratio,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "save_total_limit": config.save_total_limit,
        "logging_steps": config.logging_steps,
        "logging_dir": str(output_dir / "logs"),
        "predict_with_generate": True,
        "generation_max_length": config.max_target_length,
        "generation_num_beams": config.num_beams,
        "seed": config.seed,
        "data_seed": config.seed,
        "dataloader_num_workers": config.dataloader_num_workers,
        "report_to": [] if config.report_to in {"none", ""} else [config.report_to],
        "fp16": bool(config.fp16 and __import__("torch").cuda.is_available()),
        "remove_unused_columns": False,
    }
    if has_eval:
        kwargs.update(
            {
                strategy_key: "epoch",
                "save_strategy": "epoch",
                "load_best_model_at_end": True,
                "metric_for_best_model": "rougeL",
                "greater_is_better": True,
            }
        )
    kwargs.pop("generation_config", None)
    kwargs.pop("generation_config", None)
    return Seq2SeqTrainingArguments(**kwargs)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    config = load_train_config(args.config, args.overrides)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
            DataCollatorForSeq2Seq,
            EarlyStoppingCallback,
            Seq2SeqTrainer,
        )
    except Exception as exc:
        log.error("The ML stack is required for training: %s", exc)
        log.error("Install it with: pip install -r requirements-ml.txt")
        return 2

    indic = is_indic_checkpoint(config.model_name)
    log.info("Loading %s (indic=%s)", config.model_name, indic)
    if indic:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                config.model_name,
                do_lower_case=False,
                use_fast=False,
                keep_accents=True,
            )
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.model_name)

    if config.tie_word_embeddings:
        model.config.tie_word_embeddings = True
        model.tie_weights()
    else:
        _untie_output_embeddings(model, config.init_untied_from_encoder)
    _configure_generation(model, tokenizer, config, indic)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    log.info("Loading and tokenising %s split...", config.dataset_name)
    train_examples = load_examples(config, config.train_split, config.max_train_samples)
    eval_examples = load_examples(config, config.validation_split, config.max_eval_samples)
    train_dataset = build_tokenized_dataset(train_examples, tokenizer, config, indic=indic)
    eval_dataset = build_tokenized_dataset(eval_examples, tokenizer, config, indic=indic)

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, pad_to_multiple_of=8
    )
    training_args = _training_arguments(config, output_dir, has_eval=True)
    callbacks = (
        [EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience)]
        if config.early_stopping_patience > 0
        else []
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=build_compute_metrics(tokenizer, config.language),
        callbacks=callbacks,
        **(
            {"processing_class": tokenizer}
            if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters
            else {"tokenizer": tokenizer}
        ),
    )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    started = time.time()
    log.info("Starting training (%s params)", f"{parameter_count:,}")
    train_result = trainer.train()
    log.info("Evaluating...")
    eval_metrics = trainer.evaluate()
    runtime = round(time.time() - started, 2)

    trainer.save_model(str(output_dir / "best"))
    tokenizer.save_pretrained(str(output_dir / "best"))

    embeddings = {
        "input_embeddings": int(model.get_input_embeddings().weight.numel()),
        "output_embeddings": int(model.get_output_embeddings().weight.numel()),
        "tied": bool(model.config.tie_word_embeddings),
        "shared_parameters": bool(
            model.get_input_embeddings().weight.data_ptr()
            == model.get_output_embeddings().weight.data_ptr()
        ),
    }
    summary = {
        "model_name": config.model_name,
        "dataset": config.dataset_name,
        "language": config.language,
        "train_examples": len(train_examples),
        "eval_examples": len(eval_examples),
        "parameter_count": parameter_count,
        "runtime_seconds": runtime,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "embeddings": embeddings,
        "config": config.model_dump(),
        "output_dir": str(output_dir),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    log.info("Saved metrics to %s", output_dir / "metrics.json")
    print(json.dumps({k: summary[k] for k in ("eval_metrics", "runtime_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
