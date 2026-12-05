"""FastAPI application factory and entrypoint."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import (
    datasets,
    evaluate,
    experiments,
    health,
    summarize,
    system,
    training,
)
from backend.app.core.config import get_settings
from backend.app.core.errors import register_exception_handlers
from backend.app.core.logging import configure_logging, get_logger

log = get_logger(__name__)

DESCRIPTION = """
**Project 19 — Sequence-to-Sequence Generative Summarization**

A complete abstractive summarization service built around the IndicNLG
*MultiIndicSentenceSummarizationSS* benchmark and the IndicBART encoder-decoder.

* Beam search with a GNMT length penalty
* ROUGE-1 / ROUGE-2 / ROUGE-L with a Unicode-aware tokenizer
* BERTScore semantic fidelity (optional ML extra)
* Factual-consistency / hallucination audit
* Decoder cross-attention inspection
* Reproducible training, evaluation and vocabulary-sharing experiments

If the optional PyTorch stack is not installed, the service automatically serves a
deterministic demo backend and says so in every response.
"""

TAGS_METADATA = [
    {"name": "health", "description": "Liveness and dependency status."},
    {"name": "system", "description": "Project metadata, language coverage and model catalog."},
    {"name": "summarization", "description": "Abstractive and extractive summarization."},
    {"name": "evaluation", "description": "ROUGE, BERTScore and faithfulness reports."},
    {"name": "datasets", "description": "Bundled samples, CNN/DailyMail and IndicNLG."},
    {"name": "training", "description": "Fine-tuning job management (requires the ML stack)."},
    {"name": "experiments", "description": "Vocabulary-sharing measurements (Objective 2)."},
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.ensure_dirs()
    log.info(
        "Starting %s v%s (env=%s, backend=%s, ml_stack=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
        settings.model_backend,
        _ml_stack(),
    )
    yield
    log.info("Shutting down %s", settings.app_name)


def _ml_stack() -> bool:
    from backend.app.services.summarizer import hf_stack_available

    return hf_stack_available()


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=DESCRIPTION,
        openapi_tags=TAGS_METADATA,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Process-Time-ms", "X-Request-ID"],
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.middleware("http")
    async def add_request_metadata(request: Request, call_next):
        started = time.perf_counter()
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000.0
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-ms"] = f"{elapsed:.1f}"
        return response

    register_exception_handlers(app)

    prefix = settings.api_prefix
    for router in (
        health.router,
        system.router,
        summarize.router,
        evaluate.router,
        datasets.router,
        training.router,
        experiments.router,
    ):
        app.include_router(router, prefix=prefix)

    @app.get("/health", tags=["health"], include_in_schema=False)
    def health_alias():
        return health.health()

    @app.get("/docs", include_in_schema=False)
    def docs_index() -> RedirectResponse:
        return RedirectResponse("/api/docs")

    @app.get("/docs/{name}", include_in_schema=False)
    def markdown_doc(name: str) -> PlainTextResponse:
        """Serve the written documentation as Markdown (report, architecture, API)."""
        if not name.lower().endswith(".md"):
            raise HTTPException(status_code=404, detail="Documentation file not found.")
        safe = name.replace("\\", "/").split("/")[-1]
        path = (settings.root_dir / "docs" / safe).resolve()
        docs_root = (settings.root_dir / "docs").resolve()
        if not path.is_relative_to(docs_root) or not path.is_file():
            raise HTTPException(status_code=404, detail="Documentation file not found.")
        return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown")

    _mount_frontend(app, settings.frontend_dir)

    return app


def _mount_frontend(app: FastAPI, directory: Path) -> None:
    index = directory / "index.html"
    if index.exists():
        app.mount("/", StaticFiles(directory=str(directory), html=True), name="frontend")
        log.info("Serving frontend from %s", directory)
        return

    @app.get("/", include_in_schema=False)
    def root() -> JSONResponse:
        return JSONResponse(
            {
                "app": get_settings().app_name,
                "version": get_settings().app_version,
                "message": "Frontend not found. Use /api/docs for the OpenAPI UI.",
                "docs": "/api/docs",
            }
        )


app = create_app()
