"""Training-job manager: launches the ML CLI as a subprocess and tracks it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from backend.app.core.config import Settings, get_settings
from backend.app.core.errors import JobNotFoundError
from backend.app.core.logging import get_logger
from backend.app.schemas.training import TrainingJob, TrainingRequest

log = get_logger(__name__)


class JobManager:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self._processes: dict[str, subprocess.Popen[bytes]] = {}
        self._lock = threading.RLock()
        self._recover_stale_jobs()

    # ------------------------------------------------------------------ create
    def create(self, request: TrainingRequest) -> TrainingJob:
        job_id = f"job-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:5]}"
        job_dir = self.settings.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        output_dir = request.output_dir or f"artifacts/training/{job_id}"
        config = request.to_ml_config()
        config["output_dir"] = output_dir
        config_path = job_dir / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

        log_path = job_dir / "train.log"
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        command = [
            sys.executable,
            "-m",
            "backend.app.ml.train",
            "--config",
            str(config_path),
        ]
        with log_path.open("wb") as log_handle:
            process = subprocess.Popen(
                command,
                cwd=str(self.settings.root_dir),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=env,
            )

        job = TrainingJob(
            id=job_id,
            status="running",
            created_at=datetime.now(timezone.utc).isoformat(),
            started_at=datetime.now(timezone.utc).isoformat(),
            config=config,
            output_dir=output_dir,
        )
        with self._lock:
            self._processes[job_id] = process
            self._write(job)
        log.info("Started training job %s (pid=%s)", job_id, process.pid)
        return self._with_logs(job)

    # ------------------------------------------------------------------- reads
    def list(self) -> list[TrainingJob]:
        jobs: list[TrainingJob] = []
        for path in sorted(self.settings.jobs_dir.glob("*/job.json"), reverse=True):
            try:
                job = TrainingJob.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            jobs.append(self._refresh(job))
        return jobs

    def get(self, job_id: str) -> TrainingJob:
        path = self._job_path(job_id)
        if not path.exists():
            raise JobNotFoundError(f"Training job {job_id!r} was not found.")
        job = TrainingJob.model_validate_json(path.read_text(encoding="utf-8"))
        return self._refresh(job)

    def cancel(self, job_id: str) -> TrainingJob:
        with self._lock:
            process = self._processes.get(job_id)
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
        job = self.get(job_id)
        if job.status == "running":
            job.status = "cancelled"
            job.ended_at = datetime.now(timezone.utc).isoformat()
            job.returncode = -1
            self._write(job)
        return self._with_logs(job)

    # ---------------------------------------------------------------- internals
    def _job_path(self, job_id: str) -> Path:
        safe = "".join(char for char in job_id if char.isalnum() or char in "-_")
        return self.settings.jobs_dir / safe / "job.json"

    def _write(self, job: TrainingJob) -> None:
        path = self._job_path(job.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(job.model_dump_json(indent=2), encoding="utf-8")

    def _refresh(self, job: TrainingJob) -> TrainingJob:
        if job.status not in {"queued", "running"}:
            return self._with_logs(job)
        process = self._processes.get(job.id)
        if process is None:
            return self._with_logs(job)
        returncode = process.poll()
        if returncode is None:
            return self._with_logs(job)

        job.returncode = int(returncode)
        job.ended_at = datetime.now(timezone.utc).isoformat()
        job.status = "completed" if returncode == 0 else "failed"
        job.metrics = self._read_metrics(job)
        with self._lock:
            self._processes.pop(job.id, None)
            self._write(job)
        log.info("Training job %s finished with code %s", job.id, returncode)
        return self._with_logs(job)

    def _read_metrics(self, job: TrainingJob) -> dict[str, Any] | None:
        candidates = []
        if job.output_dir:
            candidates.append(self.settings.root_dir / job.output_dir / "metrics.json")
        candidates.append(self.settings.jobs_dir / job.id / "metrics.json")
        for path in candidates:
            if path.exists():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    return None
        return None

    def _with_logs(self, job: TrainingJob) -> TrainingJob:
        log_path = self.settings.jobs_dir / job.id / "train.log"
        job.log_tail = _tail(log_path, lines=80)
        return job

    def _recover_stale_jobs(self) -> None:
        """Mark jobs left 'running' by a previous server process as interrupted."""
        for path in self.settings.jobs_dir.glob("*/job.json"):
            try:
                job = TrainingJob.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if job.status == "running":
                job.status = "failed"
                job.ended_at = job.ended_at or datetime.now(timezone.utc).isoformat()
                job.log_tail = _tail(path.parent / "train.log", lines=20)
                job.log_tail.append("Server restarted while the job was running; marked as failed.")
                path.write_text(job.model_dump_json(indent=2), encoding="utf-8")


def _tail(path: Path, lines: int = 80) -> list[str]:
    if not path.exists():
        return []
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 64_000))
            data = handle.read().decode("utf-8", errors="replace")
        return data.splitlines()[-lines:]
    except OSError:
        return []


_manager: JobManager | None = None
_manager_lock = threading.Lock()


def get_job_manager() -> JobManager:
    global _manager
    if _manager is None:
        with _manager_lock:
            if _manager is None:
                _manager = JobManager()
    return _manager
