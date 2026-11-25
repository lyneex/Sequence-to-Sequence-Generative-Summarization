"""Evaluate a trained checkpoint or a baseline on a dataset split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging, get_logger
from backend.app.ml.config import load_train_config
from backend.app.schemas.evaluation import DatasetEvaluationRequest
from backend.app.schemas.summarization import DecodingParams
from backend.app.services.evaluation import EvaluationService
from backend.app.services.summarizer import SummarizerService

log = get_logger("backend.app.ml.evaluate")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate summarization on a split.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--backend", choices=["hf", "extractive", "mock"], default="hf")
    parser.add_argument("--kind", choices=["auto", "indic", "t5"], default="auto")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--language", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    config = load_train_config(args.config, args.overrides)

    language = args.language or config.language
    dataset = args.dataset or config.dataset_name
    split = args.split or config.split
    limit = args.limit if args.limit is not None else config.limit
    checkpoint = args.model_path or config.model_path or config.model_name

    if args.kind == "auto":
        kind = "t5" if language == "en" else "indic"
    else:
        kind = args.kind

    settings = get_settings()
    if args.backend == "hf":
        settings.model_backend = "hf"
        settings.strict_model_loading = True
        settings.allow_mock_fallback = False
        if args.model_path:
            if kind == "t5":
                settings.english_model = checkpoint
            else:
                settings.indic_model = checkpoint
        requested_model = "t5" if kind == "t5" else "indicbart"
        if "indic" not in checkpoint.lower() and kind == "indic":
            log.info("Using %s as an Indic checkpoint (decoder starts with <2%s>).", checkpoint, language)
    else:
        requested_model = args.backend

    summarizer = SummarizerService(settings)
    evaluation = EvaluationService(settings, summarizer=summarizer)
    request = DatasetEvaluationRequest(
        dataset=dataset,
        language=language,
        split=split,
        limit=limit or 100,
        model=requested_model,
        decoding=DecodingParams(
            num_beams=config.num_beams,
            length_penalty=config.length_penalty,
            no_repeat_ngram_size=config.no_repeat_ngram_size,
            max_length=config.max_target_length,
        ),
        bertscore=config.bertscore,
        faithfulness=config.faithfulness,
    )
    log.info(
        "Evaluating %s (%s) on %s/%s, limit=%s",
        checkpoint if args.backend == "hf" else args.backend,
        kind,
        dataset,
        split,
        request.limit,
    )
    response = evaluation.evaluate_dataset(request)
    markdown = evaluation.export_markdown(response)

    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(response.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        log.info("Wrote JSON report to %s", path)

    print(evaluation.to_markdown(response))
    log.info("Markdown report: %s", markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
