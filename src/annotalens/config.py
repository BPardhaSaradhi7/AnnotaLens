"""Centralised configuration: project paths and analysis parameters.

All thresholds and weights used by the analytical modules live here so that every
reported number can be traced back to one documented setting.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = Path(os.environ.get("ANNOTALENS_DATA_DIR") or PROJECT_ROOT / "data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
MANIFEST_DIR = DATA_DIR / "manifests"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_SEED = 42

# COCO object-size convention (area in pixels^2).
COCO_SMALL_MAX_AREA = 32.0**2
COCO_MEDIUM_MAX_AREA = 96.0**2


class PriorityWeights(BaseModel):
    """Weights of the transparent review-priority score (see review_priority.py).

    The score of an image is ``sum_k w_k * c_k / sum_k w_k`` where every component
    ``c_k`` lies in [0, 1]. Weights are relative; they need not sum to one.
    """

    localization: float = Field(1.0, ge=0)
    class_label: float = Field(1.5, ge=0)
    missing: float = Field(1.5, ge=0)
    extra: float = Field(1.0, ge=0)
    uncertainty: float = Field(0.5, ge=0)
    recurrence: float = Field(1.0, ge=0)

    @field_validator("recurrence")
    @classmethod
    def _not_all_zero(cls, v: float, info) -> float:  # noqa: D401
        others = [info.data.get(k, 0.0) for k in ("localization", "class_label", "missing", "extra", "uncertainty")]
        if v == 0 and all(o == 0 for o in others):
            raise ValueError("At least one priority weight must be positive.")
        return v


class AnalysisConfig(BaseModel):
    """Parameters controlling matching, disagreement decomposition and statistics."""

    match_iou_threshold: float = Field(
        0.5, gt=0, le=1, description="Minimum IoU for two boxes to be considered the same object."
    )
    localization_iou_threshold: float = Field(
        0.75, gt=0, le=1, description="Matched pairs below this IoU are flagged as localization disagreements."
    )
    ambiguity_margin: float = Field(
        0.1, ge=0, le=1,
        description="A match is 'uncertain' if a competing candidate's IoU is within this margin of the chosen one.",
    )
    expansion_tolerance: float = Field(
        0.05, ge=0, description="|median log area ratio| below this is reported as no systematic size tendency."
    )
    min_observations: int = Field(20, ge=1, description="Minimum sample size before a statistical test is reported.")
    significance_level: float = Field(0.05, gt=0, lt=1)
    n_periods: int = Field(4, ge=2, description="Chronological periods for drift analysis when no stage label exists.")
    min_confusion_count: int = Field(3, ge=1, description="Minimum confusions before a class pair is called ambiguous.")
    priority_weights: PriorityWeights = Field(default_factory=PriorityWeights)

    @field_validator("localization_iou_threshold")
    @classmethod
    def _loc_ge_match(cls, v: float, info) -> float:
        m = info.data.get("match_iou_threshold")
        if m is not None and v < m:
            raise ValueError("localization_iou_threshold must be >= match_iou_threshold")
        return v
