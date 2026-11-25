"""Metadata, model catalog and language endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.deps import get_summarizer_service
from backend.app.core.config import get_settings
from backend.app.core.languages import LANGUAGES
from backend.app.schemas.system import MetaResponse, ModelInfo
from backend.app.services.summarizer import SummarizerService

router = APIRouter(tags=["system"])


@router.get("/models", response_model=list[ModelInfo], summary="Available models")
def models(service: SummarizerService = Depends(get_summarizer_service)) -> list[ModelInfo]:
    return service.model_infos()


@router.get("/models/status", summary="Inference runtime status")
def model_status(service: SummarizerService = Depends(get_summarizer_service)) -> dict:
    return service.status()


@router.get("/languages", summary="Supported languages")
def languages() -> list[dict[str, str]]:
    return [
        {
            "code": code,
            "name": info["name"],
            "native_name": info["native_name"],
            "script": info["script"],
            "family": info["family"],
        }
        for code, info in LANGUAGES.items()
    ]


@router.get("/meta", response_model=MetaResponse, summary="Project metadata")
def meta() -> MetaResponse:
    settings = get_settings()
    return MetaResponse(
        app=settings.app_name,
        version=settings.app_version,
        description=(
            "Sequence-to-sequence abstractive summarization over the IndicNLG "
            "MultiIndicSentenceSummarizationSS corpus (IndicBART) and English documents (T5), "
            "with beam search, ROUGE, BERTScore, factual-consistency auditing and vocabulary-"
            "sharing experiments."
        ),
        objectives=[
            {
                "id": "1",
                "title": "Train a seq2seq model",
                "implementation": "IndicBARTSS fine-tuning + T5 English document path; "
                "training API/CLI with Seq2SeqTrainer.",
            },
            {
                "id": "2",
                "title": "Measure vocabulary-sharing impact",
                "implementation": "Tokenizer fertility/overlap analysis + tied vs untied "
                "embedding fine-tuning experiment.",
            },
            {
                "id": "3",
                "title": "Ensure factual consistency",
                "implementation": "Number/entity/content/negation audit plus optional NLI "
                "entailment.",
            },
            {
                "id": "4",
                "title": "Validate with ROUGE + BERTScore",
                "implementation": "Unicode-aware ROUGE-1/2/L and BERTScore, persisted evaluation "
                "reports and markdown tables.",
            },
        ],
        languages=[
            {
                "code": code,
                "name": info["name"],
                "native_name": info["native_name"],
                "script": info["script"],
            }
            for code, info in LANGUAGES.items()
        ],
        features=[
            "IndicBARTSS / T5 inference with beam search and length penalty",
            "Batch summarization and extractive-vs-abstractive comparison",
            "ROUGE-1/2/L (Unicode-aware) and BERTScore",
            "Factual consistency audit (numbers, entities, negation, optional NLI)",
            "Decoder cross-attention visualisation",
            "Dataset evaluation and persisted reports",
            "Vocabulary-sharing analysis and tied/untied experiment CLI",
            "Training job manager with live log tail",
        ],
        default_model="auto",
        model_backend=settings.model_backend,
        docs_url="/api/docs",
    )
