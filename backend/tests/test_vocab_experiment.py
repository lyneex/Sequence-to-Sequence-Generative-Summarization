"""Vocabulary analysis unit tests using a fake tokenizer."""

from __future__ import annotations

import pytest

from backend.app.services.vocab_experiment import VocabExperimentService


class FakeTokenizer:
    vocab_size = 50
    unk_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        mapping = {
            "one two": [1, 2],
            "one two three": [1, 2, 3],
            "alpha": [4],
        }
        return {"input_ids": mapping[text]}

    def convert_ids_to_tokens(self, ids):
        return [f"t{index}" for index in ids]


def test_tokenizer_stats_fertility_and_overlap():
    service = VocabExperimentService()
    stats = service._tokenizer_stats(
        FakeTokenizer(), {"a": "one two", "b": "one two three", "c": "alpha"}
    )
    assert stats["vocab_size"] == 50
    assert len(stats["languages"]) == 3
    language_a = next(item for item in stats["languages"] if item["language"] == "a")
    assert language_a["fertility"] == 1.0
    assert stats["pairwise_overlap"]["a-b"] == pytest.approx(2 / 3, rel=1e-3)
    assert stats["shared_vocab_index"] is not None
    assert 0.0 <= stats["shared_vocab_index"] <= 1.0


def test_latest_is_empty_before_running():
    report = VocabExperimentService().latest()
    assert "analysis" in report
    assert "training" in report
    assert isinstance(report["available"], bool)


def test_markdown_rendering_handles_models():
    service = VocabExperimentService()
    report = {
        "analysis": {
            "generated_at": "2026-01-01T00:00:00Z",
            "models": [
                {
                    "checkpoint": "ai4bharat/IndicBARTSS",
                    "vocabulary_type": "shared",
                    "vocab_size": 64000,
                    "mean_fertility": 1.3,
                    "shared_vocab_index": 0.4,
                    "languages": [
                        {"language": "hi", "words": 10, "tokens": 13, "fertility": 1.3, "unk_rate": 0.0}
                    ],
                }
            ],
        },
        "training": None,
    }
    markdown = service.to_markdown(report)
    assert "Vocabulary-sharing analysis" in markdown
    assert "IndicBARTSS" in markdown
