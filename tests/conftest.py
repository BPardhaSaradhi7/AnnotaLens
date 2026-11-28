"""Small hand-built fixtures with known, hand-computed outcomes."""

from __future__ import annotations

import pandas as pd
import pytest

from annotalens.data.schemas import AnnotationStore, AnnotatorRecord, DatasetInfo, SourceType

CATS = {1: "car", 2: "truck", 3: "person"}


def make_store(rows: list[tuple], images: list[int] | None = None, annotators: dict | None = None) -> AnnotationStore:
    """rows: (ann_id, image_id, annotator, category_id, x, y, w, h[, stage])"""
    recs = []
    for r in rows:
        stage = r[8] if len(r) > 8 else None
        recs.append({"annotation_id": r[0], "image_id": r[1], "annotator_id": r[2], "category_id": r[3],
                     "category_name": CATS[r[3]], "x": r[4], "y": r[5], "w": r[6], "h": r[7],
                     "timestamp": pd.NaT, "source_type": "simulated", "stage": stage,
                     "valid": True, "validation_note": None})
    img_ids = images or sorted({r[1] for r in rows})
    imgs = pd.DataFrame([{"image_id": i, "file_name": f"{i}.jpg", "width": 200, "height": 200, "file_path": None}
                         for i in img_ids])
    names = sorted({r[2] for r in rows} | set(annotators or {}))
    recs_ann = {a: AnnotatorRecord(annotator_id=a, annotator_type=SourceType.SIMULATED,
                                   profile_metadata={"assigned_images": img_ids, **((annotators or {}).get(a, {}))})
                for a in names}
    info = DatasetInfo(dataset_id="fixture", dataset_name="fixture", source="test", data_type=SourceType.SIMULATED)
    return AnnotationStore(info=info, images=imgs, annotations=pd.DataFrame(recs), categories=dict(CATS),
                           annotators=recs_ann)


@pytest.fixture
def tiny_store() -> AnnotationStore:
    """Image 1: ref has car A, car B, person C.
    - cand matches A exactly (IoU 1.0) with correct class,
    - cand matches B with a shifted box (IoU 0.6) labelled 'truck' (class disagreement),
    - cand misses C,
    - cand adds an extra box far from everything.
    Image 2: both annotators draw nothing (empty image).
    """
    rows = [
        (1, 1, "ref", 1, 10, 10, 40, 40),
        (2, 1, "ref", 1, 100, 100, 50, 50),
        (3, 1, "ref", 3, 10, 120, 30, 60),
        (11, 1, "cand", 1, 10, 10, 40, 40),
        (12, 1, "cand", 2, 112.5, 100, 50, 50),   # shift 12.5 of 50 → IoU = 37.5*50/(62.5*50) = 0.6
        (13, 1, "cand", 1, 150, 10, 30, 30),
    ]
    return make_store(rows, images=[1, 2])
