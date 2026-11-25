"""Vocabulary-sharing analysis (Objective 2).

Two complementary measurements are provided:

1. **Tokenizer-level** (always runnable with ``transformers``): fertility
   (subword tokens per whitespace word), unknown-token rate and cross-language
   vocabulary overlap for a shared multilingual SentencePiece vocabulary
   (IndicBARTSS) versus an English-centric BPE vocabulary (T5).
2. **Training-level** (CLI, requires torch): fine-tune tied vs untied
   input/output embeddings and compare ROUGE/BERTScore.  See
   :mod:`backend.app.ml.vocab_experiment`.

The analysis is deliberately transparent: no fabricated scores are ever
returned when a dependency or checkpoint is missing.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import get_logger
from backend.app.schemas.experiments import VocabAnalysisRequest
from backend.app.services.datasets import DatasetService

log = get_logger(__name__)

_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class VocabExperimentService:
    def __init__(self, settings: Settings | None = None, datasets: DatasetService | None = None) -> None:
        self.settings = settings or get_settings()
        self.datasets = datasets or DatasetService(self.settings)
        self.analysis_path = self.settings.experiments_dir / "vocab_tokenizer_analysis.json"
        self.training_path = self.settings.experiments_dir / "vocab_training_experiment.json"

    # ---------------------------------------------------------------- analysis
    def analyze(self, request: VocabAnalysisRequest) -> dict[str, Any]:
        if not importlib.util.find_spec("transformers"):
            return {
                "status": "unavailable",
                "generated_at": _now(),
                "reason": "transformers is not installed.",
                "install": "pip install -r requirements-ml.txt",
                "note": (
                    "Vocabulary statistics require the model tokenizers. Install the ML extras and "
                    "re-run this analysis; nothing is fabricated when dependencies are missing."
                ),
            }

        texts = self._collect_texts(request)
        report: dict[str, Any] = {
            "status": "completed",
            "generated_at": _now(),
            "request": request.model_dump(),
            "models": [],
            "pairwise_overlap": {},
            "definition": {
                "fertility": "subword tokens / whitespace words (lower is more efficient)",
                "unk_rate": "unknown tokens / all tokens (lower is better)",
                "shared_vocab_index": (
                    "mean pairwise Jaccard overlap of non-UNK token-id sets across languages; "
                    "higher means the same subword units are reused across languages. Unknown "
                    "tokens are excluded so a large UNK rate cannot inflate the score"
                ),
            },
            "notes": [
                "A single shared multilingual vocabulary reduces embedding parameters and "
                "encourages cross-lingual transfer, at the cost of a larger softmax.",
                "Cross-language Jaccard is diluted when one 64k vocabulary covers eleven scripts; "
                "fertility and unknown-token rate are the more direct indicators of coverage.",
                "IndicBART writes each language in its native script, so script-specific subword "
                "pieces are expected even when the vocabulary is shared.",
                "Training-level tied-vs-untied results are produced by "
                "python -m backend.app.ml.vocab_experiment and are shown separately.",
            ],
        }

        for role, checkpoint in (("primary", request.model), ("compare", request.compare_model)):
            try:
                tokenizer = self._load_tokenizer(checkpoint)
                stats = self._tokenizer_stats(tokenizer, texts)
                stats.update(
                    {
                        "role": role,
                        "checkpoint": checkpoint,
                        "vocabulary_type": self._vocab_type(checkpoint),
                    }
                )
                report["models"].append(stats)
                report["pairwise_overlap"][role] = stats.pop("pairwise_overlap")
            except Exception as exc:
                log.warning("Tokenizer analysis failed for %s: %s", checkpoint, exc)
                report["models"].append(
                    {
                        "role": role,
                        "checkpoint": checkpoint,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                report["status"] = "partial"

        if not any("error" not in model for model in report["models"]):
            report["status"] = "unavailable"
            report["reason"] = "No tokenizer could be loaded. Check network access / model names."

        with _LOCK:
            self.settings.ensure_dirs()
            self.analysis_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return report

    def latest(self) -> dict[str, Any]:
        result: dict[str, Any] = {"analysis": None, "training": None}
        if self.analysis_path.exists():
            try:
                result["analysis"] = json.loads(self.analysis_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                result["analysis"] = None
        if self.training_path.exists():
            try:
                result["training"] = json.loads(self.training_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                result["training"] = None
        result["available"] = bool(result["analysis"] or result["training"])
        result["hint"] = (
            None
            if result["available"]
            else "Run the tokenizer analysis from the Experiments page or execute "
            "`python -m backend.app.ml.vocab_experiment`."
        )
        return result

    # ---------------------------------------------------------------- helpers
    def _collect_texts(self, request: VocabAnalysisRequest) -> dict[str, str]:
        if request.texts:
            return {code: text for code, text in request.texts.items() if text and text.strip()}
        texts: dict[str, str] = {}
        for language in request.languages:
            if language == "en":
                dataset = "english_sample"
            else:
                dataset = "indic_sample"
            try:
                examples = self.datasets.load(dataset, language=language, split="train")
                texts[language] = "\n".join(example.source for example in examples)
            except Exception as exc:
                log.warning("No probe text for %s: %s", language, exc)
        return texts

    @staticmethod
    def _load_tokenizer(checkpoint: str) -> Any:
        from transformers import AutoTokenizer

        kwargs: dict[str, Any] = {}
        if "IndicBART" in checkpoint or "indic" in checkpoint.lower():
            kwargs = {"do_lower_case": False, "use_fast": False, "keep_accents": True}
        try:
            return AutoTokenizer.from_pretrained(checkpoint, **kwargs)
        except Exception:
            return AutoTokenizer.from_pretrained(checkpoint)

    def _tokenizer_stats(self, tokenizer: Any, texts: dict[str, str]) -> dict[str, Any]:
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
        unk_id = getattr(tokenizer, "unk_token_id", None)
        backend = type(tokenizer).__name__
        languages: list[dict[str, Any]] = []
        id_sets: dict[str, set[int]] = {}

        for code, text in texts.items():
            encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
            if encoded and isinstance(encoded[0], list):
                encoded = [token for row in encoded for token in row]
            token_strings = tokenizer.convert_ids_to_tokens(encoded)
            word_count = max(len(text.split()), 1)
            token_count = max(len(encoded), 1)
            unknown = sum(1 for token_id in encoded if unk_id is not None and token_id == unk_id)
            # Exclude UNK ids from the overlap sets: otherwise every unknown token
            # would count as a "shared" unit and inflate cross-language similarity.
            id_sets[code] = {token_id for token_id in encoded if token_id != unk_id}
            languages.append(
                {
                    "language": code,
                    "words": word_count,
                    "tokens": token_count,
                    "fertility": round(token_count / word_count, 4),
                    "chars_per_token": round(len(text) / token_count, 4),
                    "unk_rate": round(unknown / token_count, 6),
                    "vocab_used": len(set(encoded)),
                    "sample_tokens": [
                        token.replace("▁", " ") for token in token_strings[:40]
                    ],
                }
            )

        pairwise: dict[str, float] = {}
        scores: list[float] = []
        for left, right in combinations(sorted(id_sets), 2):
            union = id_sets[left] | id_sets[right]
            intersection = id_sets[left] & id_sets[right]
            jaccard = len(intersection) / len(union) if union else 0.0
            pairwise[f"{left}-{right}"] = round(jaccard, 4)
            scores.append(jaccard)

        return {
            "tokenizer": backend,
            "vocab_size": vocab_size,
            "languages": languages,
            "shared_vocab_index": round(sum(scores) / len(scores), 4) if scores else None,
            "mean_fertility": round(
                sum(item["fertility"] for item in languages) / len(languages), 4
            )
            if languages
            else None,
            "pairwise_overlap": pairwise,
        }

    @staticmethod
    def _vocab_type(checkpoint: str) -> str:
        lower = checkpoint.lower()
        if "indicbart" in lower:
            return "shared multilingual SentencePiece (11 Indic languages + English)"
        if checkpoint.startswith("t5") or "t5" in lower:
            return "English-centric SentencePiece/BPE (not shared with Indic)"
        return "unknown"

    # --------------------------------------------------------------- reporting
    @staticmethod
    def to_markdown(report: dict[str, Any]) -> str:
        analysis = report.get("analysis") or report
        lines = [
            "# Vocabulary-sharing analysis",
            "",
            f"Generated: {analysis.get('generated_at', '—')}",
            "",
            "| Model | Vocabulary type | Vocab size | Mean fertility | Shared-vocab index |",
            "|---|---|---:|---:|---:|",
        ]
        for model in analysis.get("models", []):
            if "error" in model:
                lines.append(f"| `{model['checkpoint']}` | — | — | — | error |")
                continue
            lines.append(
                f"| `{model['checkpoint']}` | {model['vocabulary_type']} | "
                f"{model['vocab_size']:,} | {model['mean_fertility']} | "
                f"{model['shared_vocab_index']} |"
            )
        lines += [
            "",
            "## Per-language tokenization",
            "",
            "| Model | Language | Words | Tokens | Fertility | Unknown rate | Coverage |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for model in analysis.get("models", []):
            for row in model.get("languages", []) or []:
                coverage = max(0.0, 1.0 - float(row["unk_rate"]))
                lines.append(
                    f"| `{model['checkpoint']}` | {row['language']} | {row['words']:,} | "
                    f"{row['tokens']:,} | {row['fertility']} | {row['unk_rate']} | "
                    f"{coverage:.4f} |"
                )

        pairwise = report.get("pairwise_overlap") or analysis.get("pairwise_overlap") or {}
        for role, matrix in pairwise.items():
            if not matrix:
                continue
            codes = sorted({code for key in matrix for code in key.split("-")})
            lines += [
                "",
                f"### Pairwise overlap — {role}",
                "",
                "Jaccard similarity of non-UNK token-id sets (diagonal = 1).",
                "",
                "| | " + " | ".join(code.upper() for code in codes) + " |",
                "|---|" + "---:|" * len(codes),
            ]
            for left in codes:
                cells = []
                for right in codes:
                    if left == right:
                        cells.append("1.0000")
                    else:
                        value = matrix.get(f"{left}-{right}", matrix.get(f"{right}-{left}"))
                        cells.append(f"{value:.4f}" if value is not None else "—")
                lines.append(f"| **{left.upper()}** | " + " | ".join(cells) + " |")

        training = report.get("training")
        if training and training.get("variants"):
            lines += [
                "",
                "## Tied vs untied embedding fine-tuning",
                "",
                "| Variant | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |",
                "|---|---:|---:|---:|---:|",
            ]
            for variant in training["variants"]:
                metrics = variant.get("metrics", {})
                lines.append(
                    f"| {variant.get('name')} | {metrics.get('rouge1', '—')} | "
                    f"{metrics.get('rouge2', '—')} | {metrics.get('rougeL', '—')} | "
                    f"{metrics.get('bertscore_f1', '—')} |"
                )
        lines.append("")
        return "\n".join(lines)

    def export_markdown(self, report: dict[str, Any], path: Path | None = None) -> Path:
        target = path or (self.settings.experiments_dir / "vocab_sharing.md")
        target.write_text(self.to_markdown(report), encoding="utf-8")
        return target
