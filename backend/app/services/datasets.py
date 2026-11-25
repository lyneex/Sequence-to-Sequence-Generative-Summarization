"""Dataset loading for the bundled demo corpora, CNN/DailyMail and IndicNLG."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backend.app.core.config import Settings, get_settings
from backend.app.core.errors import DatasetNotFoundError, UnsupportedLanguageError
from backend.app.core.languages import INDIC_CODES, LANGUAGES, is_indic, resolve_language
from backend.app.schemas.datasets import DatasetInfo, DatasetPreview, PreviewRow
from backend.app.services.text_utils import clean_text

SOURCE_COLUMNS = ("input", "article", "text", "source", "document")
TARGET_COLUMNS = ("target", "summary", "highlights", "headline", "title")


@dataclass
class Example:
    id: str
    source: str
    target: str
    language: str
    dataset: str


class DatasetService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    # ------------------------------------------------------------- discovery
    def available_sample_languages(self) -> list[str]:
        return sorted(
            path.name.split("_sample")[0]
            for path in self.settings.samples_dir.glob("*_sample.csv")
        )

    def list_datasets(self) -> list[DatasetInfo]:
        languages = self.available_sample_languages()
        datasets = [
            DatasetInfo(
                id="indic_sample",
                name="Indic demo sample",
                description=(
                    "Small synthetic sentence-summarization examples for Hindi, Bengali, Tamil, "
                    "Marathi and Telugu. Ideal for UI demos and smoke tests."
                ),
                task="sentence summarization",
                source="bundled (data/samples)",
                languages=[code for code in languages if code != "en"],
            ),
            DatasetInfo(
                id="english_sample",
                name="English demo documents",
                description=(
                    "Three short news-style documents with reference highlights, used to exercise "
                    "the document-level T5 path and the evaluation dashboard."
                ),
                task="document summarization",
                source="bundled (data/samples)",
                languages=["en"],
            ),
            DatasetInfo(
                id="indicnlg",
                name="IndicNLG — MultiIndicSentenceSummarizationSS",
                description=(
                    "The official AI4Bharat sentence-summarization benchmark (11 languages, "
                    "~431K pairs). Downloaded from Hugging Face on first use."
                ),
                task="sentence summarization",
                source="Hugging Face: ai4bharat/IndicSentenceSummarization",
                languages=list(INDIC_CODES),
                splits=["train", "validation", "test"],
                local=False,
                requires_ml=True,
                citation="Kumar et al., IndicNLG Suite, EMNLP 2022 (arXiv:2203.05437)",
            ),
            DatasetInfo(
                id="cnn_dailymail",
                name="CNN / DailyMail",
                description=(
                    "English document summarization corpus used by the original notebook. "
                    "Place train.csv / validation.csv / test.csv under data/raw/cnn_dailymail/."
                ),
                task="document summarization",
                source="https://www.kaggle.com/datasets/gowrishankarp/newspaper-text-summarization-cnn-dailymail",
                languages=["en"],
                local=self._cnn_dir() is not None,
                requires_ml=False,
            ),
        ]
        return datasets

    def info(self, dataset: str) -> DatasetInfo:
        for item in self.list_datasets():
            if item.id == dataset:
                return item
        raise DatasetNotFoundError(
            f"Unknown dataset {dataset!r}",
            details={"available": [item.id for item in self.list_datasets()]},
        )

    # ---------------------------------------------------------------- loading
    def load(
        self,
        dataset: str,
        language: str = "hi",
        split: str = "test",
        limit: int | None = None,
        offset: int = 0,
    ) -> list[Example]:
        if split not in {"train", "validation", "test", "dev"}:
            raise DatasetNotFoundError(f"Unsupported split {split!r}")
        try:
            language = resolve_language(language)
        except ValueError as exc:
            raise UnsupportedLanguageError(str(exc)) from exc

        if dataset in {"indic_sample", "english_sample"}:
            examples = self._load_sample(dataset, language)
        elif dataset == "cnn_dailymail":
            examples = self._load_cnn(language, split)
        elif dataset == "indicnlg":
            examples = self._load_indicnlg(language, split)
        else:
            raise DatasetNotFoundError(
                f"Unknown dataset {dataset!r}",
                details={"available": [item.id for item in self.list_datasets()]},
            )

        examples = examples[offset:]
        if limit is not None:
            examples = examples[:limit]
        return examples

    def preview(self, dataset: str, language: str, split: str, limit: int = 5) -> DatasetPreview:
        examples = self.load(dataset, language, split, limit=limit)
        total = self.count(dataset, language, split)
        return DatasetPreview(
            dataset=dataset,
            language=language,
            split=split,
            total=total,
            rows=[PreviewRow(input=item.source, target=item.target) for item in examples],
        )

    def count(self, dataset: str, language: str, split: str) -> int:
        """Cheap row count used by the dataset browser."""
        try:
            language = resolve_language(language)
        except ValueError:
            return 0
        if dataset == "indic_sample":
            path = self.settings.samples_dir / f"{language}_sample.csv"
        elif dataset == "english_sample":
            path = self.settings.samples_dir / "en_sample.csv"
        elif dataset == "cnn_dailymail":
            directory = self._cnn_dir()
            path = directory / f"{split}.csv" if directory else None
        else:
            path = None
        if path is not None and Path(path).exists():
            try:
                return int(sum(1 for _ in Path(path).open(encoding="utf-8")) - 1)
            except OSError:
                return 0
        try:
            return len(self.load(dataset, language, split, limit=None))
        except Exception:
            return 0

    # ---------------------------------------------------------------- private
    def _load_sample(self, dataset: str, language: str) -> list[Example]:
        if dataset == "indic_sample":
            if language == "en":
                raise DatasetNotFoundError(
                    "Use dataset=english_sample for English documents.",
                    details={"hint": "english_sample"},
                )
            path = self.settings.samples_dir / f"{language}_sample.csv"
        elif dataset == "english_sample":
            if language != "en":
                raise DatasetNotFoundError(
                    "english_sample only contains English documents. Choose english_sample for en."
                )
            path = self.settings.samples_dir / "en_sample.csv"
        else:  # pragma: no cover - guarded by load()
            raise DatasetNotFoundError(f"Unknown sample dataset {dataset!r}")
        if not path.exists():
            available = [code for code in self.available_sample_languages() if code != "en"]
            raise DatasetNotFoundError(
                f"No bundled sample for language {language!r}.",
                details={"available_languages": available, "hint": "Use dataset=indicnlg for full coverage."},
            )
        return self._read_csv(path, language, dataset)

    def _read_csv(self, path: Path, language: str, dataset: str) -> list[Example]:
        try:
            frame = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            frame = pd.read_csv(path, encoding="utf-8-sig")
        return self._frame_to_examples(frame, language, dataset, prefix=path.stem)

    @staticmethod
    def _frame_to_examples(
        frame: pd.DataFrame, language: str, dataset: str, prefix: str = "row"
    ) -> list[Example]:
        columns = {column.lower().strip(): column for column in frame.columns}
        source_column = next((columns[name] for name in SOURCE_COLUMNS if name in columns), None)
        target_column = next((columns[name] for name in TARGET_COLUMNS if name in columns), None)
        if source_column is None or target_column is None:
            raise DatasetNotFoundError(
                "The file must contain source/target columns "
                f"(accepted: {', '.join(SOURCE_COLUMNS)} / {', '.join(TARGET_COLUMNS)}).",
                details={"columns": list(frame.columns)},
            )
        id_column = columns.get("id")
        examples: list[Example] = []
        for index, row in frame.iterrows():
            source = clean_text(str(row[source_column]) if pd.notna(row[source_column]) else "")
            target = clean_text(str(row[target_column]) if pd.notna(row[target_column]) else "")
            if not source or not target:
                continue
            identifier = str(row[id_column]) if id_column and pd.notna(row[id_column]) else f"{prefix}-{index}"
            examples.append(
                Example(
                    id=identifier,
                    source=source,
                    target=target,
                    language=language,
                    dataset=dataset,
                )
            )
        if not examples:
            raise DatasetNotFoundError("No valid rows found after cleaning the dataset.")
        return examples

    def _cnn_dir(self) -> Path | None:
        candidates = [
            self.settings.raw_dir / "cnn_dailymail",
            self.settings.data_dir / "cnn_dailymail",
        ]
        for candidate in candidates:
            if any((candidate / f"{split}.csv").exists() for split in ("train", "validation", "test")):
                return candidate
        return None

    def _load_cnn(self, language: str, split: str) -> list[Example]:
        if language != "en":
            raise UnsupportedLanguageError("CNN/DailyMail is an English corpus.")
        directory = self._cnn_dir()
        if directory is None:
            raise DatasetNotFoundError(
                "CNN/DailyMail CSV files were not found.",
                details={
                    "expected": "data/raw/cnn_dailymail/{train,validation,test}.csv",
                    "download": "https://www.kaggle.com/datasets/gowrishankarp/newspaper-text-summarization-cnn-dailymail",
                },
            )
        path = directory / f"{split}.csv"
        if not path.exists():
            raise DatasetNotFoundError(
                f"Split {split!r} not found under {directory}.",
                details={"found": sorted(item.name for item in directory.glob("*.csv"))},
            )
        return self._read_csv(path, "en", "cnn_dailymail")

    def _load_indicnlg(self, language: str, split: str) -> list[Example]:
        if not is_indic(language):
            raise UnsupportedLanguageError(
                "IndicNLG covers the eleven Indic languages, not English."
            )
        if not importlib.util.find_spec("datasets"):
            raise DatasetNotFoundError(
                "The Hugging Face 'datasets' package is required for IndicNLG.",
                details={"install": "pip install -r requirements-ml.txt"},
            )
        try:
            from datasets import load_dataset

            split_name = "validation" if split == "dev" else split
            dataset = load_dataset(
                "ai4bharat/IndicSentenceSummarization",
                language,
                split=split_name,
                cache_dir=str(self.settings.hf_cache_dir) if self.settings.hf_cache_dir else None,
            )
        except Exception as exc:
            raise DatasetNotFoundError(
                f"Could not load IndicNLG for {language}/{split}: {exc}",
                details={
                    "dataset": "ai4bharat/IndicSentenceSummarization",
                    "install": "pip install -r requirements-ml.txt",
                    "offline_hint": "Use dataset=indic_sample for an offline demo.",
                },
            ) from exc

        examples: list[Example] = []
        for index, row in enumerate(dataset):
            source = clean_text(str(row.get("input", "")))
            target = clean_text(str(row.get("target", "")))
            if not source or not target:
                continue
            examples.append(
                Example(
                    id=str(row.get("id", index)),
                    source=source,
                    target=target,
                    language=language,
                    dataset="indicnlg",
                )
            )
        if not examples:
            raise DatasetNotFoundError("IndicNLG returned no usable rows.")
        return examples

    # ----------------------------------------------------------------- stats
    def language_coverage(self) -> list[dict[str, str]]:
        return [
            {
                "code": code,
                "name": info["name"],
                "native_name": info["native_name"],
                "script": info["script"],
                "has_sample": "yes" if (self.settings.samples_dir / info["sample_file"]).exists() else "no",
            }
            for code, info in LANGUAGES.items()
        ]
