import json

import pytest

from annotalens.data.schemas import SourceType
from annotalens.ingestion.acquisition import select_subset
from annotalens.ingestion.coco_loader import load_coco, merge_stores, store_from_coco, store_to_coco
from annotalens.ingestion.dataset_manifest import build_manifest


def _coco():
    return {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 80},
                   {"id": 2, "file_name": "b.jpg", "width": 100, "height": 80}],
        "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "truck"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [90, 10, 30, 20]},   # exceeds width
            {"id": 3, "image_id": 9, "category_id": 1, "bbox": [0, 0, 5, 5]},       # unknown image
            {"id": 4, "image_id": 2, "category_id": 7, "bbox": [0, 0, 5, 5]},       # unknown category
            {"id": 5, "image_id": 2, "category_id": 1, "bbox": [0, 0, -5, 5]},      # negative width
            {"id": 5, "image_id": 2, "category_id": 1, "bbox": [1, 1, 5, 5]},       # duplicate id
            {"id": 6, "image_id": 2, "category_id": 1},                              # missing bbox
            {"id": 7, "image_id": 2, "category_id": 2, "bbox": [5, 5, 10, 10]},
        ],
    }


def test_validation_flags_but_keeps_records():
    s = store_from_coco(_coco())
    assert len(s.annotations) == 8                      # nothing silently dropped
    valid = set(s.valid_annotations().annotation_id)
    assert valid == {1, 7}
    msgs = " ".join(i.message for i in s.validation_issues)
    for needle in ("exceeds image width", "unknown image", "unknown category", "non-positive", "Duplicate",
                   "Missing field 'bbox'"):
        assert needle in msgs
    assert s.annotators["reference"].annotator_type == SourceType.ORIGINAL_REFERENCE
    assert s.annotators["reference"].profile_metadata["assigned_images"] == [1, 2]
    assert not s.annotations.timestamp.notna().any()  # no invented timestamps


def test_missing_top_level_key():
    with pytest.raises(ValueError):
        store_from_coco({"images": [], "annotations": []})


def test_roundtrip_and_merge(tmp_path):
    s = store_from_coco(_coco())
    p = tmp_path / "x.json"
    p.write_text(json.dumps(store_to_coco(s)))
    s2 = load_coco(p)
    assert set(s2.valid_annotations().annotation_id) == {1, 7}
    other = store_from_coco(_coco(), default_annotator="ann2", default_source_type=SourceType.HUMAN_INDEPENDENT)
    m = merge_stores([s, other])
    assert m.annotations.annotation_id.is_unique
    assert set(m.annotator_ids) == {"reference", "ann2"}
    assert "original_annotation_id" in m.annotations


def test_manifest():
    m = build_manifest(store_from_coco(_coco()))
    assert m["summary"]["invalid_annotations"] == 6 and m["validation"]["errors"] > 0


def test_select_subset_deterministic():
    coco = {"images": [{"id": i, "file_name": f"{i}.jpg", "width": 10, "height": 10} for i in range(20)],
            "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "dog"}],
            "annotations": [{"id": i, "image_id": i, "category_id": 1 if i % 2 else 2, "bbox": [0, 0, 2, 2],
                             "iscrowd": 0} for i in range(20)]}
    a = select_subset(coco, 5, ["car"], seed=1)
    b = select_subset(coco, 5, ["car"], seed=1)
    assert a == b and len(a["images"]) == 5
    assert all(x["category_id"] == 1 for x in a["annotations"])
    with pytest.raises(ValueError):
        select_subset(coco, 5, ["unicorn"])
