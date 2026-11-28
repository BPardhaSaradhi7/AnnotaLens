import copy
import json

import pytest

from annotalens.experiments.experiment_config import ExperimentConfig, build_variants
from annotalens.experiments.noise_generator import NoiseSpec, apply_noise, coco_to_yolo_labels
from annotalens.experiments.result_comparison import compare_to_baseline, load_results
from annotalens.metrics.iou import box_iou


@pytest.fixture
def coco():
    images = [{"id": i, "file_name": f"img{i}.jpg", "width": 100, "height": 100} for i in range(1, 11)]
    anns = [{"id": k, "image_id": 1 + (k - 1) % 10, "category_id": 1 + k % 3, "bbox": [10, 10, 30, 30],
             "area": 900, "iscrowd": 0} for k in range(1, 41)]
    cats = [{"id": 1, "name": "car"}, {"id": 2, "name": "truck"}, {"id": 3, "name": "person"}]
    return {"images": images, "annotations": anns, "categories": cats}


@pytest.mark.parametrize("ntype", ["displacement", "scale", "class_flip", "omission", "insertion"])
def test_original_untouched_and_exact_count(coco, ntype):
    orig = copy.deepcopy(coco)
    noisy, log = apply_noise(coco, NoiseSpec(ntype, 0.2, seed=1))
    assert coco == orig
    assert len(log) == 8  # round(0.2 * 40)
    n = len(noisy["annotations"])
    assert n == {"omission": 32, "insertion": 48}.get(ntype, 40)


def test_reproducible(coco):
    a, _ = apply_noise(coco, NoiseSpec("displacement", 0.3, seed=5))
    b, _ = apply_noise(coco, NoiseSpec("displacement", 0.3, seed=5))
    c, _ = apply_noise(coco, NoiseSpec("displacement", 0.3, seed=6))
    assert a == b and a != c


def test_noise_effects(coco):
    noisy, log = apply_noise(coco, NoiseSpec("class_flip", 0.1, seed=2))
    assert all(e["old_category_id"] != e["new_category_id"] for e in log)
    noisy, log = apply_noise(coco, NoiseSpec("displacement", 0.1, seed=2))
    for e in log:
        assert box_iou(e["old_bbox"], e["new_bbox"]) < 1.0
        x, y, w, h = e["new_bbox"]
        assert x >= 0 and y >= 0 and x + w <= 100 and y + h <= 100


def test_invalid_spec():
    with pytest.raises(ValueError):
        NoiseSpec("blur", 0.1)
    with pytest.raises(ValueError):
        NoiseSpec("omission", 1.5)


def test_yolo_labels(coco):
    labels = coco_to_yolo_labels(coco)
    line = labels["img1"][0].split()
    assert line[1:] == ["0.250000", "0.250000", "0.300000", "0.300000"]


def test_build_variants_and_results(coco, tmp_path):
    cfg = ExperimentConfig(noise_types=["omission"], noise_rates=[0.1], val_fraction=0.2)
    m = build_variants(coco, "images", tmp_path, cfg)
    assert [v["name"] for v in m["variants"]] == ["clean", "omission_10"]
    assert (tmp_path / "omission_10" / "data.yaml").exists()
    # validation labels identical across variants (clean reference)
    v_clean = sorted((tmp_path / "clean" / "labels" / "val").glob("*.txt"))
    v_noisy = sorted((tmp_path / "omission_10" / "labels" / "val").glob("*.txt"))
    assert [p.read_text() for p in v_clean] == [p.read_text() for p in v_noisy]
    # image population for Ultralytics layout (copy mode is Windows-safe)
    from annotalens.experiments.experiment_config import link_images
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for i in coco["images"]:
        (img_dir / i["file_name"]).write_bytes(b"x")
    assert link_images(m, img_dir, tmp_path / "clean", copy=True) == m["train_images"] + m["val_images"]
    assert not (tmp_path / "clean" / "images" / "test").exists()
    assert len(list((tmp_path / "clean" / "images" / "val").iterdir())) == m["val_images"]
    # result comparison only uses provided files
    res = tmp_path / "results"
    for name, mp in (("clean", 0.5), ("omission_10", 0.4)):
        (res / name).mkdir(parents=True)
        (res / name / "results_summary.json").write_text(json.dumps(
            {"variant": name, "noise_type": None if name == "clean" else "omission",
             "rate": 0.0 if name == "clean" else 0.1, "precision": 0.6, "recall": 0.5, "map50": mp,
             "map50_95": mp / 2}))
    cmp = compare_to_baseline(load_results(res)).set_index("variant")
    assert cmp.loc["omission_10", "delta_map50"] == pytest.approx(-0.1)
    assert load_results(tmp_path / "nothing").empty
