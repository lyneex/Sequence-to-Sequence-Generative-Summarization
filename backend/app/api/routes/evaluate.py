"""Evaluation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse

from backend.app.api.deps import get_evaluation_service
from backend.app.schemas.evaluation import (
    DatasetEvaluationRequest,
    EvaluateRequest,
    EvaluationResponse,
)
from backend.app.services.evaluation import EvaluationService

router = APIRouter(tags=["evaluation"])


@router.post("/evaluate", response_model=EvaluationResponse, summary="Score summary pairs")
def evaluate(
    request: EvaluateRequest,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationResponse:
    return service.evaluate_pairs(request)


@router.post(
    "/evaluate/dataset",
    response_model=EvaluationResponse,
    summary="Generate and score a dataset split",
)
def evaluate_dataset(
    request: DatasetEvaluationRequest,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationResponse:
    return service.evaluate_dataset(request)


@router.get("/evaluations", summary="List recent evaluation reports")
def list_evaluations(service: EvaluationService = Depends(get_evaluation_service)) -> list[dict]:
    return service.list_reports()


@router.get(
    "/evaluations/latest",
    response_model=EvaluationResponse,
    summary="Latest evaluation report",
)
def latest_evaluation(service: EvaluationService = Depends(get_evaluation_service)) -> EvaluationResponse:
    report = service.latest()
    if report is None:
        raise HTTPException(status_code=404, detail="No evaluation report exists yet.")
    return report


@router.get(
    "/evaluations/{evaluation_id}",
    response_model=EvaluationResponse,
    summary="Evaluation report by id",
)
def get_evaluation(
    evaluation_id: str,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationResponse:
    report = service.get(evaluation_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Evaluation report not found.")
    return report


@router.get(
    "/evaluations/{evaluation_id}/markdown",
    response_class=PlainTextResponse,
    summary="Markdown version of a report",
)
def evaluation_markdown(
    evaluation_id: str,
    service: EvaluationService = Depends(get_evaluation_service),
) -> str:
    report = service.get(evaluation_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Evaluation report not found.")
    return service.to_markdown(report)
