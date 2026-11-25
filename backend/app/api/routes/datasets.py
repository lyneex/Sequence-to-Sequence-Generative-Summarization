"""Dataset discovery and preview endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from backend.app.api.deps import get_dataset_service
from backend.app.schemas.datasets import DatasetInfo, DatasetPreview
from backend.app.services.datasets import DatasetService

router = APIRouter(tags=["datasets"])


@router.get("/datasets", response_model=list[DatasetInfo], summary="Available datasets")
def datasets(service: DatasetService = Depends(get_dataset_service)) -> list[DatasetInfo]:
    return service.list_datasets()


@router.get("/datasets/{dataset_id}", response_model=DatasetInfo, summary="Dataset metadata")
def dataset(
    dataset_id: str,
    service: DatasetService = Depends(get_dataset_service),
) -> DatasetInfo:
    return service.info(dataset_id)


@router.get(
    "/datasets/{dataset_id}/preview",
    response_model=DatasetPreview,
    summary="Preview dataset rows",
)
def preview(
    dataset_id: str,
    language: str = Query(default="hi"),
    split: str = Query(default="test"),
    limit: int = Query(default=5, ge=1, le=50),
    service: DatasetService = Depends(get_dataset_service),
) -> DatasetPreview:
    return service.preview(dataset_id, language=language, split=split, limit=limit)
