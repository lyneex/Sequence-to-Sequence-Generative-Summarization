"""Vocabulary-sharing experiment endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import PlainTextResponse

from backend.app.api.deps import get_vocab_service
from backend.app.core.config import get_settings
from backend.app.core.errors import FeatureDisabledError
from backend.app.schemas.experiments import VocabAnalysisRequest
from backend.app.services.vocab_experiment import VocabExperimentService

router = APIRouter(tags=["experiments"])


def _ensure_enabled() -> None:
    if not get_settings().enable_experiments_api:
        raise FeatureDisabledError("The experiments API is disabled on this deployment.")


@router.get("/experiments/vocab-sharing", summary="Latest vocabulary-sharing results")
def latest(service: VocabExperimentService = Depends(get_vocab_service)) -> dict:
    return service.latest()


@router.post(
    "/experiments/vocab-sharing/analyze",
    summary="Run tokenizer fertility / overlap analysis",
)
def analyze(
    request: VocabAnalysisRequest,
    service: VocabExperimentService = Depends(get_vocab_service),
) -> dict:
    _ensure_enabled()
    return service.analyze(request)


@router.get(
    "/experiments/vocab-sharing/markdown",
    response_class=PlainTextResponse,
    summary="Markdown experiment report",
)
def markdown(service: VocabExperimentService = Depends(get_vocab_service)) -> str:
    report = service.latest()
    if not report.get("available"):
        return "# Vocabulary-sharing analysis\n\nNo experiment has been run yet.\n"
    return service.to_markdown(report)
