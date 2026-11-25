"""Domain errors and FastAPI exception handlers."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .logging import get_logger

log = get_logger(__name__)


class AppError(Exception):
    """Base class for expected, user-facing errors."""

    status_code = 400
    code = "bad_request"

    def __init__(self, message: str, *, details: Any | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class ValidationAppError(AppError):
    status_code = 422
    code = "validation_error"


class UnsupportedLanguageError(AppError):
    status_code = 422
    code = "unsupported_language"


class ModelUnavailableError(AppError):
    status_code = 503
    code = "model_unavailable"


class DatasetNotFoundError(AppError):
    status_code = 404
    code = "dataset_not_found"


class JobNotFoundError(AppError):
    status_code = 404
    code = "job_not_found"


class FeatureDisabledError(AppError):
    status_code = 403
    code = "feature_disabled"


class ExperimentsDisabledError(AppError):
    status_code = 403
    code = "experiments_disabled"


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                    "path": request.url.path,
                }
            },
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("Unhandled error on %s: %s", request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected error occurred. Check the server logs.",
                    "path": request.url.path,
                }
            },
        )
