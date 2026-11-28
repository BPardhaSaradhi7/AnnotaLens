"""Validation of raw COCO-style annotation dictionaries.

Validation never mutates or drops data: it returns a list of :class:`ValidationIssue`
records. The loader marks affected annotations as invalid and keeps them visible.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import pandas as pd

from annotalens.metrics.iou import is_valid_box


@dataclass
class ValidationIssue:
    severity: str        # "error" (record unusable) | "warning" (usable, suspicious)
    record_type: str     # dataset | image | category | annotation
    record_id: str | None
    field: str | None
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def issues_to_frame(issues: list[ValidationIssue]) -> pd.DataFrame:
    cols = ["severity", "record_type", "record_id", "field", "message"]
    return pd.DataFrame([i.to_dict() for i in issues], columns=cols)


def validate_coco(data: dict, bbox_tolerance: float = 1.0) -> tuple[list[ValidationIssue], set[int]]:
    """Validate a COCO dict.

    Returns ``(issues, invalid_annotation_ids)``. Annotations with an ``error`` issue
    are listed in ``invalid_annotation_ids`` (by their position-stable ``id``).
    """
    issues: list[ValidationIssue] = []
    invalid: set[int] = set()

    if not isinstance(data, dict):
        return [ValidationIssue("error", "dataset", None, None, "Top-level JSON is not an object")], invalid
    for key in ("images", "annotations", "categories"):
        if key not in data:
            issues.append(ValidationIssue("error", "dataset", None, key, f"Missing top-level key '{key}'"))
        elif not isinstance(data[key], list):
            issues.append(ValidationIssue("error", "dataset", None, key, f"'{key}' is not a list"))
    images = data.get("images") if isinstance(data.get("images"), list) else []
    anns = data.get("annotations") if isinstance(data.get("annotations"), list) else []
    cats = data.get("categories") if isinstance(data.get("categories"), list) else []

    # Images
    img_dims: dict[int, tuple[float | None, float | None]] = {}
    for dup, n in Counter(i.get("id") for i in images if isinstance(i, dict)).items():
        if n > 1:
            issues.append(ValidationIssue("error", "image", str(dup), "id", f"Duplicate image id ({n} occurrences)"))
    for img in images:
        if not isinstance(img, dict) or "id" not in img:
            issues.append(ValidationIssue("error", "image", None, "id", "Image record without id"))
            continue
        iid = img["id"]
        w, h = img.get("width"), img.get("height")
        if not img.get("file_name"):
            issues.append(ValidationIssue("warning", "image", str(iid), "file_name", "Missing file_name"))
        ok_dims = isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0
        if not ok_dims:
            issues.append(ValidationIssue("warning", "image", str(iid), "width/height",
                                          "Missing or non-positive dimensions; bounds checks skipped"))
        img_dims[iid] = (float(w), float(h)) if ok_dims else (None, None)

    # Categories
    cat_ids = set()
    for dup, n in Counter(c.get("id") for c in cats if isinstance(c, dict)).items():
        if n > 1:
            issues.append(ValidationIssue("error", "category", str(dup), "id", f"Duplicate category id ({n})"))
    for c in cats:
        if not isinstance(c, dict) or "id" not in c:
            issues.append(ValidationIssue("error", "category", None, "id", "Category without id"))
            continue
        cat_ids.add(c["id"])
        if not c.get("name"):
            issues.append(ValidationIssue("warning", "category", str(c["id"]), "name", "Category without name"))

    # Annotations
    ann_counts = Counter(a.get("id") for a in anns if isinstance(a, dict))
    for dup, n in ann_counts.items():
        if n > 1:
            issues.append(ValidationIssue("error", "annotation", str(dup), "id", f"Duplicate annotation id ({n})"))
            if isinstance(dup, int):
                invalid.add(dup)
    for a in anns:
        if not isinstance(a, dict) or "id" not in a:
            issues.append(ValidationIssue("error", "annotation", None, "id", "Annotation without id"))
            continue
        aid = a["id"]

        def bad(field: str, msg: str, severity: str = "error") -> None:
            issues.append(ValidationIssue(severity, "annotation", str(aid), field, msg))
            if severity == "error":
                invalid.add(aid)

        for req in ("image_id", "category_id", "bbox"):
            if req not in a:
                bad(req, f"Missing field '{req}'")
        if "image_id" in a and a["image_id"] not in img_dims:
            bad("image_id", f"References unknown image {a['image_id']}")
        if "category_id" in a and a["category_id"] not in cat_ids:
            bad("category_id", f"References unknown category {a['category_id']}")
        if "bbox" in a:
            bbox = a["bbox"]
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                bad("bbox", "bbox must be a list of four numbers [x, y, w, h]")
            else:
                w, h = img_dims.get(a.get("image_id"), (None, None))
                ok, reason = is_valid_box(bbox, w, h, tolerance=bbox_tolerance)
                if not ok:
                    bad("bbox", reason or "invalid bbox")
        if a.get("iscrowd") == 1:
            bad("iscrowd", "Crowd region (iscrowd=1); excluded from object matching", severity="warning")
    return issues, invalid
