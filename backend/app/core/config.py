"""Application settings loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_prefix="SUMM_",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ app
    app_name: str = "Indic Summarization Studio"
    app_version: str = "1.0.0"
    environment: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"
    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:8000,http://127.0.0.1:8000"
    )

    # ----------------------------------------------------------------- paths
    root_dir: Path = ROOT_DIR
    data_dir: Path = ROOT_DIR / "data"
    artifacts_dir: Path = ROOT_DIR / "artifacts"
    frontend_dir: Path = ROOT_DIR / "frontend"
    configs_dir: Path = ROOT_DIR / "configs"

    # ----------------------------------------------------------------- model
    model_backend: Literal["auto", "hf", "mock"] = "auto"
    allow_mock_fallback: bool = True
    strict_model_loading: bool = False
    hf_local_files_only: bool = False
    hf_cache_dir: Path | None = None

    indic_model: str = "ai4bharat/MultiIndicSentenceSummarizationSS"
    indic_base_model: str = "ai4bharat/IndicBARTSS"
    english_model: str = "t5-small"
    device: str = "auto"
    # "eager" supports output_attentions (cross-attention inspection) on every
    # torch version; "sdpa" is faster but silently disables attention maps.
    attention_implementation: Literal["eager", "sdpa"] = "eager"

    # -------------------------------------------------------------- decoding
    default_num_beams: int = Field(default=4, ge=1, le=10)
    default_length_penalty: float = Field(default=1.0, ge=0.0, le=4.0)
    default_no_repeat_ngram_size: int = Field(default=3, ge=0, le=10)
    default_min_length: int = Field(default=8, ge=1)
    default_max_length: int = Field(default=128, ge=8)
    max_input_length: int = 512
    max_target_length: int = 128
    max_summary_length: int = 512
    max_document_chars: int = 20_000
    max_batch_items: int = 16

    # ------------------------------------------------------------ evaluation
    bertscore_enabled: bool = True
    bertscore_model: str = "bert-base-multilingual-cased"
    bertscore_batch_size: int = 8
    nli_enabled: bool = False
    nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

    # --------------------------------------------------------------- runtime
    enable_training_api: bool = True
    enable_experiments_api: bool = True
    job_poll_seconds: float = 2.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def jobs_dir(self) -> Path:
        return self.artifacts_dir / "jobs"

    @property
    def evaluations_dir(self) -> Path:
        return self.artifacts_dir / "evaluations"

    @property
    def experiments_dir(self) -> Path:
        return self.artifacts_dir / "experiments"

    def ensure_dirs(self) -> None:
        for path in (
            self.artifacts_dir,
            self.evaluations_dir,
            self.experiments_dir,
            self.jobs_dir,
            self.samples_dir,
            self.raw_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


def reset_settings_cache() -> None:
    """Used by tests after changing environment variables."""
    get_settings.cache_clear()
