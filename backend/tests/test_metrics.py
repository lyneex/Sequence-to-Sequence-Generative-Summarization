"""Tests for ROUGE and the BERTScore fallback."""

from __future__ import annotations

from backend.app.services.metrics import MetricsService


def test_rouge_identical_english():
    service = MetricsService()
    score = service.rouge(
        "India won the series after beating Australia by six wickets.",
        ["India won the series after beating Australia by six wickets."],
    )
    assert score["rouge1"].fmeasure == 1.0
    assert score["rouge2"].fmeasure == 1.0
    assert score["rougeL"].fmeasure == 1.0


def test_rouge_identical_hindi_uses_unicode_tokenizer():
    sentence = "भारत ने ऑस्ट्रेलिया को छह विकेट से हराया।"
    service = MetricsService()
    score = service.rouge(sentence, [sentence])
    assert score["rouge1"].fmeasure == 1.0
    assert score["rougeL"].fmeasure == 1.0


def test_rouge_unrelated_is_low():
    service = MetricsService()
    score = service.rouge(
        "The weather was sunny in the capital.",
        ["Parliament passed a new budget after a long debate."],
    )
    assert score["rouge1"].fmeasure < 0.4


def test_rouge_multiple_references_takes_best():
    service = MetricsService()
    score = service.rouge(
        "India beat Australia by six wickets.",
        [
            "Parliament debated the budget.",
            "India beat Australia by six wickets.",
        ],
    )
    assert score["rouge1"].fmeasure == 1.0


def test_bertscore_proxy_is_labelled():
    service = MetricsService()
    result = service.bertscore(
        ["India won the match."],
        [["India won the match.", "India was victorious."]],
        language="en",
    )[0]
    assert result.f1 is not None
    assert 0.0 <= result.f1 <= 1.0
    # The test environment intentionally disables BERTScore.
    assert result.is_proxy is True
    assert "proxy" in result.backend


def test_metric_bundle_reference_count():
    service = MetricsService()
    bundle = service.score("hello world", ["hello world", "hi world"], "en")
    assert bundle.references == 2
    assert bundle.rouge1.fmeasure == 1.0
