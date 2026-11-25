"""Training job endpoints (enabled only when SUMM_ENABLE_TRAINING_API=true)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.deps import get_training_manager
from backend.app.core.config import get_settings
from backend.app.core.errors import FeatureDisabledError
from backend.app.schemas.training import TrainingJob, TrainingRequest
from backend.app.services.jobs import JobManager
from backend.app.services.summarizer import hf_stack_available

router = APIRouter(tags=["training"])


def _ensure_enabled() -> None:
    if not get_settings().enable_training_api:
        raise FeatureDisabledError("The training API is disabled on this deployment.")


@router.get("/training/status", summary="Training capability and recent jobs")
def training_status(manager: JobManager = Depends(get_training_manager)) -> dict:
    settings = get_settings()
    return {
        "enabled": settings.enable_training_api,
        "ml_stack_available": hf_stack_available(),
        "jobs": [job.model_dump(mode="json") for job in manager.list()],
    }


@router.post("/training/jobs", response_model=TrainingJob, summary="Launch a fine-tuning job")
def create_job(
    request: TrainingRequest,
    manager: JobManager = Depends(get_training_manager),
) -> TrainingJob:
    _ensure_enabled()
    if not hf_stack_available():
        raise FeatureDisabledError(
            "Training requires torch and transformers. Install requirements-ml.txt first.",
        )
    return manager.create(request)


@router.get("/training/jobs", response_model=list[TrainingJob], summary="List jobs")
def list_jobs(manager: JobManager = Depends(get_training_manager)) -> list[TrainingJob]:
    return manager.list()


@router.get("/training/jobs/{job_id}", response_model=TrainingJob, summary="Job status")
def get_job(job_id: str, manager: JobManager = Depends(get_training_manager)) -> TrainingJob:
    return manager.get(job_id)


@router.post(
    "/training/jobs/{job_id}/cancel",
    response_model=TrainingJob,
    summary="Cancel a running job",
)
def cancel_job(job_id: str, manager: JobManager = Depends(get_training_manager)) -> TrainingJob:
    _ensure_enabled()
    return manager.cancel(job_id)
