"""Canonical internal data model.

Coordinate convention
---------------------
Bounding boxes are stored in COCO convention ``[x, y, width, height]`` in absolute
pixel units, with ``(x, y)`` the top-left corner. Conversion helpers live in
``annotalens.metrics.iou``. Every metric in the package consumes this convention.

Provenance
----------
Every annotation carries a ``source_type`` (see :class:`SourceType`) so that simulated
or experimentally corrupted records can never be confused with genuine human labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import pandas as pd
from pydantic import BaseModel, Field, field_validator


class SourceType(str, Enum):
    """Provenance class of a dataset record."""

    ORIGINAL_REFERENCE = "original_reference"   # original public reference data (e.g. COCO)
    HUMAN_INDEPENDENT = "human_independent"     # genuine independent human annotation
    SIMULATED = "simulated"                     # simulated annotator behaviour
    CORRUPTED = "corrupted"                     # experimentally corrupted annotation (O5)

    @property
    def label(self) -> str:
        return {
            "original_reference": "Original public reference data",
            "human_independent": "Genuine independent human annotation",
            "simulated": "Simulated annotation",
            "corrupted": "Experimentally corrupted annotation",
        }[self.value]

    @property
    def is_genuine(self) -> bool:
        return self in (SourceType.ORIGINAL_REFERENCE, SourceType.HUMAN_INDEPENDENT)


class DatasetInfo(BaseModel):
    dataset_id: str
    dataset_name: str
    source: str
    version: str = "1.0"
    data_type: SourceType
    creation_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    license: str | None = None
    description: str | None = None


class ImageRecord(BaseModel):
    image_id: int
    file_name: str
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    file_path: str | None = None


class AnnotatorRecord(BaseModel):
    annotator_id: str
    annotator_type: SourceType
    profile_metadata: dict = Field(default_factory=dict)


class AnnotationRecord(BaseModel):
    annotation_id: int
    image_id: int
    annotator_id: str
    category_id: int
    category_name: str
    bbox: list[float] = Field(min_length=4, max_length=4)
    timestamp: datetime | None = None
    source_type: SourceType
    stage: int | None = None

    @field_validator("bbox")
    @classmethod
    def _finite(cls, v: list[float]) -> list[float]:
        import math

        if not all(isinstance(c, (int, float)) and math.isfinite(c) for c in v):
            raise ValueError("bbox coordinates must be finite numbers")
        return [float(c) for c in v]


ANNOTATION_COLUMNS = [
    "annotation_id", "image_id", "annotator_id", "category_id", "category_name",
    "x", "y", "w", "h", "timestamp", "source_type", "stage", "valid", "validation_note",
]
IMAGE_COLUMNS = ["image_id", "file_name", "width", "height", "file_path"]


@dataclass
class AnnotationStore:
    """In-memory container for one (possibly multi-annotator) annotation dataset.

    ``annotations`` holds one row per box with columns :data:`ANNOTATION_COLUMNS`.
    Invalid records are kept with ``valid == False`` and a ``validation_note`` rather
    than being silently discarded; analyses use :meth:`valid_annotations`.
    """

    info: DatasetInfo
    images: pd.DataFrame
    annotations: pd.DataFrame
    categories: dict[int, str]
    annotators: dict[str, AnnotatorRecord] = field(default_factory=dict)
    validation_issues: list = field(default_factory=list)

    def __post_init__(self) -> None:
        for col in ANNOTATION_COLUMNS:
            if col not in self.annotations.columns:
                default = True if col == "valid" else None
                self.annotations[col] = default
        self.annotations = self.annotations[ANNOTATION_COLUMNS + [
            c for c in self.annotations.columns if c not in ANNOTATION_COLUMNS
        ]]
        for col in IMAGE_COLUMNS:
            if col not in self.images.columns:
                self.images[col] = None

    # ------------------------------------------------------------------ access
    def valid_annotations(self) -> pd.DataFrame:
        return self.annotations[self.annotations["valid"].astype(bool)].copy()

    @property
    def annotator_ids(self) -> list[str]:
        return sorted(self.annotations["annotator_id"].dropna().unique().tolist())

    def annotations_for(self, annotator_id: str, valid_only: bool = True) -> pd.DataFrame:
        df = self.valid_annotations() if valid_only else self.annotations
        return df[df["annotator_id"] == annotator_id]

    def image_ids_for(self, annotator_id: str) -> set[int]:
        """Images an annotator *worked on*.

        If the annotator's coverage is recorded in ``profile_metadata['assigned_images']``
        it is used (so that images annotated as empty count); otherwise coverage is
        inferred from the images on which the annotator produced at least one box.
        """
        rec = self.annotators.get(annotator_id)
        if rec and "assigned_images" in rec.profile_metadata:
            return set(int(i) for i in rec.profile_metadata["assigned_images"])
        return set(self.annotations_for(annotator_id)["image_id"].astype(int).unique())

    def source_type_of(self, annotator_id: str) -> SourceType | None:
        rec = self.annotators.get(annotator_id)
        return rec.annotator_type if rec else None

    def summary(self) -> dict:
        ann = self.annotations
        return {
            "dataset": self.info.dataset_name,
            "data_type": self.info.data_type.value,
            "images": int(len(self.images)),
            "annotations": int(len(ann)),
            "valid_annotations": int(ann["valid"].astype(bool).sum()),
            "invalid_annotations": int((~ann["valid"].astype(bool)).sum()),
            "annotators": len(self.annotator_ids),
            "categories": len(self.categories),
            "has_timestamps": bool(ann["timestamp"].notna().any()),
            "validation_issues": len(self.validation_issues),
        }
