"""Summarization endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.deps import get_summarizer_service
from backend.app.schemas.summarization import (
    BatchSummarizeRequest,
    BatchSummarizeResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from backend.app.services.summarizer import SummarizerService

router = APIRouter(tags=["summarization"])


@router.post("/summarize", response_model=SummarizeResponse, summary="Summarize text")
def summarize(
    request: SummarizeRequest,
    service: SummarizerService = Depends(get_summarizer_service),
) -> SummarizeResponse:
    return service.summarize(request)


@router.post(
    "/summarize/batch",
    response_model=BatchSummarizeResponse,
    summary="Summarize several inputs",
)
def summarize_batch(
    request: BatchSummarizeRequest,
    service: SummarizerService = Depends(get_summarizer_service),
) -> BatchSummarizeResponse:
    return service.summarize_batch(request)


@router.post(
    "/summarize/compare",
    summary="Compare extractive and abstractive outputs",
)
def compare(
    request: SummarizeRequest,
    service: SummarizerService = Depends(get_summarizer_service),
) -> dict:
    extractive = service.summarize(request.model_copy(update={"model": "extractive"}))
    abstractive = service.summarize(request.model_copy(update={"model": "auto"}))
    return {
        "extractive": extractive.model_dump(mode="json"),
        "abstractive": abstractive.model_dump(mode="json"),
    }
