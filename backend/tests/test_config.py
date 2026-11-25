"""Config loading tests."""

from __future__ import annotations

from backend.app.ml.config import load_train_config


def test_load_yaml_config():
    config = load_train_config("configs/indicbart_ss.yaml")
    assert config.model_name == "ai4bharat/IndicBARTSS"
    assert config.language == "hi"
    assert config.tie_word_embeddings is True
    assert config.num_beams == 4


def test_cli_overrides():
    config = load_train_config(
        "configs/indicbart_ss.yaml",
        ["num_train_epochs=3", "language=bn", "max_train_samples=null", "learning_rate=1e-4"],
    )
    assert config.num_train_epochs == 3
    assert config.language == "bn"
    assert config.max_train_samples is None
    assert config.learning_rate == 1e-4


def test_missing_config_raises():
    try:
        load_train_config("configs/does-not-exist.yaml")
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")
