"""Dataset service tests."""

from __future__ import annotations

import pytest

from backend.app.core.errors import DatasetNotFoundError
from backend.app.services.datasets import DatasetService


@pytest.fixture(scope="module")
def service() -> DatasetService:
    return DatasetService()


def test_dataset_catalog_contains_all_sources(service):
    ids = {item.id for item in service.list_datasets()}
    assert {"indic_sample", "english_sample", "indicnlg", "cnn_dailymail"} <= ids


def test_hindi_sample_loads(service):
    examples = service.load("indic_sample", language="hi", split="test")
    assert len(examples) >= 6
    assert all(example.source and example.target for example in examples)
    assert examples[0].language == "hi"


def test_english_sample_loads(service):
    examples = service.load("english_sample", language="en", split="test", limit=2)
    assert len(examples) == 2
    assert examples[0].dataset == "english_sample"


def test_preview_reports_total(service):
    preview = service.preview("indic_sample", "hi", "test", limit=3)
    assert len(preview.rows) == 3
    assert preview.total >= 6


def test_missing_sample_language(service):
    with pytest.raises(DatasetNotFoundError):
        service.load("indic_sample", language="gu", split="test")


def test_english_sample_rejects_hindi(service):
    with pytest.raises(DatasetNotFoundError):
        service.load("english_sample", language="hi", split="test")


def test_cnn_missing_gives_instructions(service):
    if (service.settings.raw_dir / "cnn_dailymail").exists():
        pytest.skip("CNN/DailyMail is installed locally")
    with pytest.raises(DatasetNotFoundError) as error:
        service.load("cnn_dailymail", language="en", split="test")
    assert "data/raw/cnn_dailymail" in str(error.value.details)


def test_unknown_dataset(service):
    with pytest.raises(DatasetNotFoundError):
        service.load("nope", language="en", split="test")
