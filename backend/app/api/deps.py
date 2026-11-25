"""FastAPI dependency providers."""

from __future__ import annotations

from functools import lru_cache

from backend.app.services.datasets import DatasetService
from backend.app.services.evaluation import EvaluationService
from backend.app.services.jobs import JobManager, get_job_manager
from backend.app.services.summarizer import SummarizerService, get_summarizer
from backend.app.services.vocab_experiment import VocabExperimentService


@lru_cache(maxsize=1)
def get_dataset_service() -> DatasetService:
    return DatasetService()


@lru_cache(maxsize=1)
def get_evaluation_service() -> EvaluationService:
    return EvaluationService()


@lru_cache(maxsize=1)
def get_vocab_service() -> VocabExperimentService:
    return VocabExperimentService()


def get_training_manager() -> JobManager:
    return get_job_manager()


def get_summarizer_service() -> SummarizerService:
    return get_summarizer()
