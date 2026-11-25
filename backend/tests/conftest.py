"""Test configuration. Must set environment variables before importing the app."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

_TEST_ARTIFACTS = Path(tempfile.mkdtemp(prefix="summ-test-artifacts-"))
os.environ["SUMM_ARTIFACTS_DIR"] = str(_TEST_ARTIFACTS)
os.environ["SUMM_MODEL_BACKEND"] = "mock"
os.environ["SUMM_BERTSSCORE_ENABLED"] = "false"
os.environ["SUMM_NLI_ENABLED"] = "false"
os.environ["SUMM_ENVIRONMENT"] = "test"
os.environ["SUMM_LOG_LEVEL"] = "WARNING"
os.environ["SUMM_ENABLE_TRAINING_API"] = "true"
os.environ["SUMM_ENABLE_EXPERIMENTS_API"] = "true"

from fastapi.testclient import TestClient  # noqa: E402

from backend.app.api import deps  # noqa: E402
from backend.app.core.config import reset_settings_cache  # noqa: E402
from backend.app.main import app  # noqa: E402
from backend.app.services.summarizer import reset_summarizer  # noqa: E402


@pytest.fixture(scope="session")
def client() -> TestClient:
    reset_settings_cache()
    reset_summarizer()
    deps.get_dataset_service.cache_clear()
    deps.get_evaluation_service.cache_clear()
    deps.get_vocab_service.cache_clear()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def hindi_source() -> str:
    return (
        "भारतीय अंतरिक्ष अनुसंधान संगठन ने शुक्रवार को कहा कि चंद्रयान-3 मिशन की सभी प्रणालियाँ "
        "सामान्य रूप से काम कर रही हैं और अगले सप्ताह नियोजित लैंडिंग के लिए तैयारी पूरी कर ली गई है।"
    )
