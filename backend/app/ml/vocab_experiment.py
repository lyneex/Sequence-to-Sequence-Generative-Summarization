"""Objective 2 experiment: measure the impact of vocabulary / embedding sharing.

Usage
-----
    python -m backend.app.ml.vocab_experiment --config configs/indicbart_ss.yaml \
        --variants tied,untied --limit-train 1000 --limit-eval 100

The command always runs the tokenizer-level analysis (fertility, unknown rate,
cross-language vocabulary overlap).  If torch + transformers are available it
then fine-tunes a tied-embedding model and an untied-embedding model with the
same data/seed and evaluates both with ROUGE + BERTScore.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging, get_logger
from backend.app.ml.config import load_train_config
from backend.app.schemas.experiments import VocabAnalysisRequest
from backend.app.services.vocab_experiment import VocabExperimentService

log = get_logger("backend.app.ml.vocab_experiment")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--variants", default="tied,untied")
    parser.add_argument("--languages", default="hi,bn,ta,en")
    parser.add_argument("--limit-train", type=int, default=500)
    parser.add_argument("--limit-eval", type=int, default=50)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--output-root", default="artifacts/experiments/vocab-sharing")
    parser.add_argument("--skip-tokenizer", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    return parser.parse_args(argv)


def _run(command: list[str], log_path: Path, cwd: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as handle:
        handle.write("$ " + " ".join(command) + "\n\n")
        handle.flush()
        process = subprocess.run(command, cwd=str(cwd), stdout=handle, stderr=subprocess.STDOUT)
    return int(process.returncode)


def _tail(path: Path, lines: int = 40) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    config = load_train_config(args.config)
    settings = get_settings()
    root = settings.root_dir
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_root = (root / args.output_root / run_id).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    languages = [code.strip() for code in args.languages.split(",") if code.strip()]

    service = VocabExperimentService(settings)
    tokenizer_report = None
    if not args.skip_tokenizer:
        log.info("Analysing tokenizer fertility and cross-language vocabulary overlap...")
        tokenizer_report = service.analyze(
            VocabAnalysisRequest(
                model=config.model_name,
                compare_model=settings.english_model,
                languages=languages,
            )
        )
        log.info("Tokenizer analysis status: %s", tokenizer_report.get("status"))

    training_report: dict = {
        "status": "skipped" if args.skip_training else "pending",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model": config.model_name,
        "dataset": config.dataset_name,
        "language": config.language,
        "variants": [],
        "notes": [
            "Both variants use the same data, seed and hyper-parameters; only embedding "
            "sharing differs.",
            "Untied embeddings are initialised from the encoder so the comparison isolates "
            "weight sharing during training rather than random initialisation.",
        ],
    }

    try:
        import torch  # noqa: F401
        from transformers import AutoTokenizer  # noqa: F401
    except Exception as exc:
        training_report["status"] = "skipped"
        training_report["reason"] = f"ML stack unavailable: {exc}"
        training_report["install"] = "pip install -r requirements-ml.txt"
        log.warning("Skipping fine-tuning experiment: %s", exc)
        args.skip_training = True

    if not args.skip_training:
        variants = [item.strip() for item in args.variants.split(",") if item.strip()]
        for variant in variants:
            tie = variant == "tied"
            variant_dir = output_root / variant
            variant_dir.mkdir(parents=True, exist_ok=True)
            variant_config = config.model_copy(
                update={
                    "output_dir": str(variant_dir / "model"),
                    "tie_word_embeddings": tie,
                    "init_untied_from_encoder": True,
                    "max_train_samples": args.limit_train,
                    "max_eval_samples": max(args.limit_eval // 2, 1),
                    "num_train_epochs": args.epochs or config.num_train_epochs,
                    "early_stopping_patience": 0,
                    "report_to": "none",
                }
            )
            config_path = variant_dir / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(variant_config.model_dump(), sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            record: dict = {
                "name": variant,
                "tie_word_embeddings": tie,
                "status": "running",
                "config": str(config_path.relative_to(root)),
                "metrics": {},
            }
            log.info("Fine-tuning variant %s...", variant)
            started = time.time()
            code = _run(
                [
                    sys.executable,
                    "-m",
                    "backend.app.ml.train",
                    "--config",
                    str(config_path),
                ],
                variant_dir / "train.log",
                root,
            )
            record["runtime_seconds"] = round(time.time() - started, 2)
            record["train_returncode"] = code
            if code != 0:
                record["status"] = "failed"
                record["log_tail"] = _tail(variant_dir / "train.log")
                training_report["variants"].append(record)
                continue

            # Evaluate the fine-tuned checkpoint with ROUGE + BERTScore.
            eval_json = variant_dir / "evaluation.json"
            eval_code = _run(
                [
                    sys.executable,
                    "-m",
                    "backend.app.ml.evaluate",
                    "--config",
                    str(config_path),
                    "--model-path",
                    str(variant_dir / "model" / "best"),
                    "--split",
                    config.validation_split,
                    "--limit",
                    str(args.limit_eval),
                    "--json-out",
                    str(eval_json),
                    "--set",
                    f"language={config.language}",
                ],
                variant_dir / "eval.log",
                root,
            )
            record["eval_returncode"] = eval_code
            if eval_json.exists():
                payload = json.loads(eval_json.read_text(encoding="utf-8"))
                aggregate = payload.get("aggregate", {})
                record["metrics"] = {
                    "rouge1": round(float(aggregate.get("rouge1", 0)) * 100, 2),
                    "rouge2": round(float(aggregate.get("rouge2", 0)) * 100, 2),
                    "rougeL": round(float(aggregate.get("rougeL", 0)) * 100, 2),
                    "bertscore_f1": (
                        round(float(aggregate["bertscore_f1"]) * 100, 2)
                        if aggregate.get("bertscore_f1") is not None
                        else None
                    ),
                    "faithfulness": (
                        round(float(aggregate["faithfulness_score"]) * 100, 2)
                        if aggregate.get("faithfulness_score") is not None
                        else None
                    ),
                    "examples": aggregate.get("count"),
                }
                record["status"] = "completed"
            else:
                record["status"] = "evaluation_failed"
                record["log_tail"] = _tail(variant_dir / "eval.log")
            training_report["variants"].append(record)

        completed = [item for item in training_report["variants"] if item["status"] == "completed"]
        training_report["status"] = "completed" if completed else "failed"
        if len(completed) == 2:
            tied = next(item for item in completed if item["name"] == "tied")
            untied = next(item for item in completed if item["name"] == "untied")
            training_report["comparison"] = {
                "rougeL_delta_tied_minus_untied": round(
                    tied["metrics"].get("rougeL", 0) - untied["metrics"].get("rougeL", 0), 2
                ),
                "bertscore_delta_tied_minus_untied": (
                    round(
                        (tied["metrics"].get("bertscore_f1") or 0)
                        - (untied["metrics"].get("bertscore_f1") or 0),
                        2,
                    )
                    if tied["metrics"].get("bertscore_f1") is not None
                    and untied["metrics"].get("bertscore_f1") is not None
                    else None
                ),
            }

    training_report["run_dir"] = str(output_root.relative_to(root))
    settings.ensure_dirs()
    training_path = settings.experiments_dir / "vocab_training_experiment.json"
    training_path.write_text(
        json.dumps(training_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    latest = service.latest()
    markdown_path = service.export_markdown(latest)
    print(json.dumps(latest, ensure_ascii=False, indent=2))
    log.info("Experiment report: %s", markdown_path)
    return 0 if training_report["status"] in {"completed", "skipped"} else 1


if __name__ == "__main__":
    sys.exit(main())
