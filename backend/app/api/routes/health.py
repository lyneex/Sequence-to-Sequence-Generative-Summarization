"""Health and readiness endpoints."""

from __future__ import annotations

import time

from fastapi import APIRouter

from backend.app.core.config import get_settings
from backend.app.core.runtime import START_TIME
from backend.app.schemas.system import HealthResponse
from backend.app.services.metrics import bertscore_installed
from backend.app.services.summarizer import (
    torch_installed,
    transformers_installed,
)

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health")
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        model_backend=settings.model_backend,
        torch_available=torch_installed(),
        transformers_available=transformers_installed(),
        bertscore_available=bertscore_installed(),
        training_api_enabled=settings.enable_training_api,
        uptime_seconds=round(time.time() - START_TIME, 2),
    )
