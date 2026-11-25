"""Evaluation orchestration, report persistence and markdown export."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings, get_settings
from backend.app.core.errors import ValidationAppError
from backend.app.core.languages import resolve_language
from backend.app.core.logging import get_logger
from backend.app.schemas.evaluation import (
    AggregateMetrics,
    DatasetEvaluationRequest,
    EvaluateRequest,
    EvaluationResponse,
    ExampleEvaluation,
)
from backend.app.schemas.summarization import MetricBundle, SummarizeRequest
from backend.app.services.datasets import DatasetService
from backend.app.services.faithfulness import FaithfulnessService
from backend.app.services.metrics import MetricsService
from backend.app.services.summarizer import SummarizerService, get_summarizer
from backend.app.services.text_utils import compression_ratio, detect_language

log = get_logger(__name__)


class EvaluationService:
    def __init__(
        self,
        settings: Settings | None = None,
        summarizer: SummarizerService | None = None,
        metrics: MetricsService | None = None,
        faithfulness: FaithfulnessService | None = None,
        datasets: DatasetService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.summarizer = summarizer or get_summarizer()
        self.metrics = metrics or MetricsService(self.settings)
        self.faithfulness = faithfulness or FaithfulnessService(self.settings)
        self.datasets = datasets or DatasetService(self.settings)
        self._lock = threading.Lock()

    # ------------------------------------------------------------- public API
    def evaluate_pairs(self, request: EvaluateRequest, config: dict[str, Any] | None = None) -> EvaluationResponse:
        pairs = request.pairs
        language = request.language
        if not language or language.lower() == "auto":
            sample = pairs[0].source or (
                pairs[0].reference if isinstance(pairs[0].reference, str) else pairs[0].reference[0]
            )
            language = detect_language(sample)
        else:
            language = resolve_language(language)

        hypotheses: list[str] = []
        models = []
        latencies: list[float] = []
        for pair in pairs:
            if pair.hypothesis and pair.hypothesis.strip():
                hypotheses.append(pair.hypothesis.strip())
                latencies.append(0.0)
            else:
                if not pair.source:
                    raise ValidationAppError(
                        "Each pair needs either a hypothesis or a source from which to generate one."
                    )
                result = self.summarizer.summarize(
                    SummarizeRequest(
                        text=pair.source,
                        language=language,
                        model="auto",
                        return_faithfulness=False,
                        return_attention=False,
                    )
                )
                hypotheses.append(result.summary)
                models.append(result.model)
                latencies.append(result.stats.latency_ms)

        references = [pair.references for pair in pairs]
        bert_scores = (
            self.metrics.bertscore(hypotheses, references, language) if request.bertscore else None
        )

        examples: list[ExampleEvaluation] = []
        for index, pair in enumerate(pairs):
            rouge = self.metrics.rouge(hypotheses[index], references[index])
            bundle = MetricBundle(
                rouge1=rouge["rouge1"],
                rouge2=rouge["rouge2"],
                rougeL=rouge["rougeL"],
                references=len(references[index]),
            )
            bundle.bertscore = bert_scores[index] if bert_scores else None
            faithfulness = None
            if request.faithfulness and pair.source:
                faithfulness = self.faithfulness.analyze(pair.source, hypotheses[index], language)
            examples.append(
                ExampleEvaluation(
                    id=f"pair-{index + 1}",
                    source=pair.source,
                    reference=pair.reference,
                    hypothesis=hypotheses[index],
                    metrics=bundle,
                    faithfulness=faithfulness,
                    model=models[index] if index < len(models) else None,
                    latency_ms=latencies[index] or None,
                )
            )

        response = EvaluationResponse(
            id=self._new_id(),
            created_at=datetime.now(timezone.utc).isoformat(),
            language=language,
            model=models[0] if models else None,
            aggregate=self._aggregate(examples),
            examples=examples,
            config=config or {},
        )
        return self._persist(response)

    def evaluate_dataset(self, request: DatasetEvaluationRequest) -> EvaluationResponse:
        language = request.language
        if not language or language.lower() == "auto":
            language = "en" if request.dataset == "english_sample" else "hi"
        examples = self.datasets.load(
            request.dataset, language=language, split=request.split, limit=request.limit
        )
        if not examples:
            raise ValidationAppError("The dataset split returned no examples.")

        started = time.perf_counter()
        rows: list[ExampleEvaluation] = []
        model_ref = None
        for example in examples:
            result = self.summarizer.summarize(
                SummarizeRequest(
                    text=example.source,
                    language=language,
                    model=request.model,
                    decoding=request.decoding,
                    reference=example.target,
                    return_faithfulness=False,
                    return_attention=False,
                )
            )
            model_ref = result.model
            faithfulness = (
                self.faithfulness.analyze(example.source, result.summary, language)
                if request.faithfulness
                else None
            )
            metrics = result.metrics or self.metrics.score(
                result.summary, [example.target], language, include_bertscore=request.bertscore
            )
            if not request.bertscore:
                metrics.bertscore = None
            rows.append(
                ExampleEvaluation(
                    id=example.id,
                    source=example.source,
                    reference=example.target,
                    hypothesis=result.summary,
                    metrics=metrics,
                    faithfulness=faithfulness,
                    model=result.model,
                    latency_ms=result.stats.latency_ms,
                )
            )

        response = EvaluationResponse(
            id=self._new_id(),
            created_at=datetime.now(timezone.utc).isoformat(),
            dataset=request.dataset,
            language=language,
            split=request.split,
            model=model_ref,
            aggregate=self._aggregate(rows),
            examples=rows,
            config={
                "decoding": request.decoding.model_dump(),
                "bertscore": request.bertscore,
                "faithfulness": request.faithfulness,
                "limit": request.limit,
                "model": request.model,
                "wall_clock_seconds": round(time.perf_counter() - started, 2),
            },
        )
        return self._persist(response)

    # ------------------------------------------------------------- persistence
    def _new_id(self) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        return f"eval-{stamp}-{uuid.uuid4().hex[:5]}"

    def _persist(self, response: EvaluationResponse) -> EvaluationResponse:
        self.settings.ensure_dirs()
        payload = response.model_dump(mode="json")
        path = self.settings.evaluations_dir / f"{response.id}.json"
        with self._lock:
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            latest = self.settings.evaluations_dir / "latest.json"
            latest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            index_path = self.settings.evaluations_dir / "index.json"
            index = []
            if index_path.exists():
                try:
                    index = json.loads(index_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    index = []
            index.insert(
                0,
                {
                    "id": response.id,
                    "created_at": response.created_at,
                    "dataset": response.dataset,
                    "language": response.language,
                    "count": response.aggregate.count,
                    "rouge1": response.aggregate.rouge1,
                    "rouge2": response.aggregate.rouge2,
                    "rougeL": response.aggregate.rougeL,
                    "bertscore_f1": response.aggregate.bertscore_f1,
                    "file": path.name,
                },
            )
            index_path.write_text(
                json.dumps(index[:50], ensure_ascii=False, indent=2), encoding="utf-8"
            )
        response.report_path = (
            str(path.relative_to(self.settings.root_dir)).replace("\\", "/")
            if path.is_relative_to(self.settings.root_dir)
            else str(path)
        )
        return response

    def latest(self) -> EvaluationResponse | None:
        path = self.settings.evaluations_dir / "latest.json"
        if not path.exists():
            return None
        try:
            return EvaluationResponse.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("Could not read latest evaluation: %s", exc)
            return None

    def list_reports(self) -> list[dict[str, Any]]:
        path = self.settings.evaluations_dir / "index.json"
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []

    def get(self, evaluation_id: str) -> EvaluationResponse | None:
        safe = "".join(char for char in evaluation_id if char.isalnum() or char in "-_")
        path = self.settings.evaluations_dir / f"{safe}.json"
        if not path.exists():
            return None
        return EvaluationResponse.model_validate_json(path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ stats
    def _aggregate(self, examples: Sequence[ExampleEvaluation]) -> AggregateMetrics:
        count = len(examples)
        if not count:
            return AggregateMetrics(count=0, rouge1=0.0, rouge2=0.0, rougeL=0.0)
        rouge1 = sum(item.metrics.rouge1.fmeasure for item in examples) / count
        rouge2 = sum(item.metrics.rouge2.fmeasure for item in examples) / count
        rougeL = sum(item.metrics.rougeL.fmeasure for item in examples) / count
        bert = [
            item.metrics.bertscore.f1
            for item in examples
            if item.metrics.bertscore and item.metrics.bertscore.f1 is not None
        ]
        bert_backend = next(
            (
                item.metrics.bertscore.backend
                for item in examples
                if item.metrics.bertscore is not None
            ),
            None,
        )
        faith = [item.faithfulness.score for item in examples if item.faithfulness is not None]
        latencies = [item.latency_ms for item in examples if item.latency_ms]
        ratios = [
            compression_ratio(item.source, item.hypothesis)
            for item in examples
            if item.source
        ]
        return AggregateMetrics(
            count=count,
            rouge1=round(rouge1, 6),
            rouge2=round(rouge2, 6),
            rougeL=round(rougeL, 6),
            bertscore_f1=round(sum(bert) / len(bert), 6) if bert else None,
            bertscore_backend=bert_backend,
            faithfulness_score=round(sum(faith) / len(faith), 6) if faith else None,
            avg_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else None,
            avg_compression_ratio=round(sum(ratios) / len(ratios), 4) if ratios else None,
        )

    # --------------------------------------------------------------- reporting
    @staticmethod
    def to_markdown(response: EvaluationResponse, max_examples: int = 20) -> str:
        agg = response.aggregate
        lines = [
            f"# Evaluation report `{response.id}`",
            "",
            f"- **Created:** {response.created_at}",
            f"- **Dataset:** {response.dataset or 'custom pairs'}",
            f"- **Language:** {response.language or 'mixed'}",
            f"- **Split:** {response.split or '—'}",
            f"- **Examples:** {agg.count}",
            "",
            "## Aggregate metrics (0–100)",
            "",
            "| Metric | Score |",
            "|---|---:|",
            f"| ROUGE-1 (F1) | {agg.rouge1 * 100:.2f} |",
            f"| ROUGE-2 (F1) | {agg.rouge2 * 100:.2f} |",
            f"| ROUGE-L (F1) | {agg.rougeL * 100:.2f} |",
        ]
        if agg.bertscore_f1 is not None:
            backend = agg.bertscore_backend or "unknown"
            suffix = " *(proxy)*" if "proxy" in backend else ""
            lines.append(f"| BERTScore F1{suffix} | {agg.bertscore_f1 * 100:.2f} |")
        if agg.faithfulness_score is not None:
            lines.append(f"| Faithfulness score | {agg.faithfulness_score * 100:.2f} |")
        if agg.avg_latency_ms is not None:
            lines.append(f"| Avg latency (ms) | {agg.avg_latency_ms:.2f} |")
        if agg.avg_compression_ratio is not None:
            lines.append(f"| Avg compression ratio | {agg.avg_compression_ratio:.3f} |")

        lines += [
            "",
            "## Examples",
            "",
            "| # | Hypothesis | R-1 | R-2 | R-L | Faithfulness |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for index, item in enumerate(response.examples[:max_examples], start=1):
            hypothesis = item.hypothesis.replace("|", "\\|").replace("\n", " ")
            if len(hypothesis) > 140:
                hypothesis = hypothesis[:137] + "…"
            faith = f"{item.faithfulness.score * 100:.1f}" if item.faithfulness else "—"
            lines.append(
                f"| {index} | {hypothesis} | {item.metrics.rouge1.fmeasure * 100:.1f} | "
                f"{item.metrics.rouge2.fmeasure * 100:.1f} | "
                f"{item.metrics.rougeL.fmeasure * 100:.1f} | {faith} |"
            )
        if len(response.examples) > max_examples:
            lines.append(f"\n*Showing {max_examples} of {len(response.examples)} examples.*")
        lines.append("")
        return "\n".join(lines)

    def export_markdown(self, response: EvaluationResponse, path: Path | None = None) -> Path:
        target = path or (self.settings.evaluations_dir / f"{response.id}.md")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_markdown(response), encoding="utf-8")
        return target
