"""Summarization service tests (demo backend)."""

from __future__ import annotations

import pytest

from backend.app.core.errors import UnsupportedLanguageError
from backend.app.schemas.summarization import DecodingParams, SummarizeRequest
from backend.app.services.summarizer import SummarizerService
from backend.app.services.text_utils import strip_generated_tokens


@pytest.fixture(scope="module")
def service() -> SummarizerService:
    return SummarizerService()


def test_generated_language_tags_are_stripped():
    assert (
        strip_generated_tokens("<2hi> अनंतनाग में दो आतंकवादी ढेर</s>")
        == "अनंतनाग में दो आतंकवादी ढेर"
    )
    assert strip_generated_tokens("<pad> hello <unk> world") == "hello world"


def test_mock_summary_is_non_empty_and_shorter(service, hindi_source):
    response = service.summarize(
        SummarizeRequest(
            text=hindi_source,
            language="hi",
            decoding=DecodingParams(max_length=32, min_length=4),
            reference="चंद्रयान-3 की लैंडिंग की तैयारी पूरी",
            return_attention=True,
        )
    )
    assert response.summary
    assert len(response.summary) < len(hindi_source)
    assert response.model.id == "mock"
    assert response.model.is_proxy is True
    assert response.stats.compression_ratio < 1.0
    assert response.metrics is not None
    assert response.metrics.rouge1.fmeasure > 0.2
    assert response.faithfulness is not None
    assert response.attention is not None
    assert response.attention.method == "lexical-salience"
    assert any("Demo backend" in warning for warning in response.warnings)


def test_extractive_baseline(service, hindi_source):
    response = service.summarize(
        SummarizeRequest(text=hindi_source, language="hi", model="extractive")
    )
    assert response.model.id == "extractive"
    assert response.model.backend == "extractive-baseline"
    assert response.summary


def test_english_documents(service):
    text = (
        "The rover will study the lunar soil for two weeks. Scientists hope the data will "
        "improve understanding of water ice near the south pole. A successful landing would "
        "make India the fourth country to soft-land on the Moon."
    )
    response = service.summarize(SummarizeRequest(text=text, language="en"))
    assert response.language == "en"
    assert response.summary
    assert "." in response.summary


def test_attention_language_auto_detection(service, hindi_source):
    response = service.summarize(SummarizeRequest(text=hindi_source, language="auto"))
    assert response.language == "hi"


def test_t5_rejects_indic_language(service, hindi_source):
    with pytest.raises(UnsupportedLanguageError):
        service.summarize(SummarizeRequest(text=hindi_source, language="hi", model="t5"))


def test_unknown_language_rejected(service, hindi_source):
    with pytest.raises(UnsupportedLanguageError):
        service.summarize(SummarizeRequest(text=hindi_source, language="klingon"))


def test_batch_endpoint_service(service, hindi_source):
    from backend.app.schemas.summarization import BatchSummarizeRequest

    response = service.summarize_batch(
        BatchSummarizeRequest(
            items=[
                SummarizeRequest(text=hindi_source, language="hi"),
                SummarizeRequest(text=hindi_source, language="hi", model="extractive"),
            ]
        )
    )
    assert response.count == 2
    assert {item.model.id for item in response.results} == {"mock", "extractive"}
