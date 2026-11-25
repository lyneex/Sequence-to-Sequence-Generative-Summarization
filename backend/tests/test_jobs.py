"""Job manager tests."""

from __future__ import annotations

import pytest

from backend.app.core.errors import JobNotFoundError
from backend.app.services.jobs import JobManager


def test_job_manager_lists_empty_or_persisted_jobs():
    manager = JobManager()
    jobs = manager.list()
    assert isinstance(jobs, list)
    assert all(job.id.startswith("job-") for job in jobs)


def test_missing_job_raises():
    manager = JobManager()
    with pytest.raises(JobNotFoundError):
        manager.get("job-does-not-exist")
