"""O5 experiment preparation: config, variants, integrity guarantees, runner, aggregation, results import.

No GPU / Ultralytics: training is replaced by a fake ``train_fn`` that writes an
Ultralytics-format results.csv and returns metrics, exercising every code path the
Kaggle notebook uses.
"""

import copy
import json
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest

from annotalens.experiments import runner
from annotalens.experiments.experiment_config import (TEST_DIR_NAME, ExperimentConfig, build_variants, link_images,
                                                      split_images)
from annotalens.experiments.noise_generator import NOISE_TYPES, NoiseSpec, apply_noise
from annotalens.experiments.result_comparison import compare_to_baseline, load_results

CSV_HEADER = ("epoch,train/box_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),"
              "metrics/mAP50-95(B),val/box_loss")


@pytest.fixture
def coco():
    rng = np.random.default_rng(0)
    images = [{"id": 1000 + i, "file_name": f"{i:012d}.jpg", "width": 640, "height": 480} for i in range(50)]
    anns, k = [], 1
    for img in images:
        for _ in range(int(rng.integers(1, 6))):
            x, y = rng.uniform(0, 500), rng.uniform(0, 350)
            anns.append({"id": k, "image_id": img["id"], "category_id": int(rng.choice([1, 3, 8])),
                         "bbox": [float(x), float(y), 60.0, 50.0], "area": 3000.0, "iscrowd": 0})
            k += 1
    cats = [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}, {"id": 8, "name": "truck"}]
    return {"images": images, "annotations": anns, "categories": cats}


@pytest.fixture
def cfg():
    return ExperimentConfig(epochs=3)


# ------------------------------------------------------------------ configuration
def test_default_design_is_21_and_pilot_is_subset(cfg):
    full = cfg.select("full")
    assert len(full) == 21 and full[0] == "clean"
    assert {f"{t}_{r:02d}" for t in NOISE_TYPES for r in (5, 10, 20, 30)} == set(full[1:])
    pilot = cfg.select("pilot")
    assert pilot == ["clean"] + [f"{t}_30" for t in NOISE_TYPES] and set(pilot) <= set(full)
    assert cfg.select(["omission_10", "clean"]) == ["omission_10", "clean"]
    with pytest.raises(ValueError):
        cfg.select(["omission_15"])


def test_config_loading_strict(tmp_path, cfg):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg.to_dict()))
    assert ExperimentConfig.from_json(p).to_dict() == cfg.to_dict()
    # file exported by the dashboard's Configure tab (subset of keys) loads with defaults
    dash = {"name": "x", "model": "yolov8n.pt", "epochs": 30, "imgsz": 640, "batch": 16, "seed": 42,
            "val_fraction": 0.2, "noise_types": list(NOISE_TYPES), "noise_rates": [0.05, 0.1, 0.2, 0.3],
            "deterministic": True}
    assert len(ExperimentConfig.from_dict(dash).variants()) == 21
    with pytest.raises(ValueError, match="unknown"):
        ExperimentConfig.from_dict({**dash, "epoch": 5})
    for bad in ({"noise_types": ["blur"]}, {"noise_rates": [0]}, {"eval_weights": "median"}, {"val_fraction": 1}):
        with pytest.raises(ValueError):
            ExperimentConfig(**bad)


def test_config_hash_semantics(cfg):
    h = cfg.config_hash()
    assert ExperimentConfig(epochs=3, train_seeds=[1, 2, 3], pilot_rates=[0.1]).config_hash() == h
    assert ExperimentConfig(epochs=4).config_hash() != h
    assert ExperimentConfig(epochs=3, imgsz=320).config_hash() != h


def test_patience_defaults_to_epochs(cfg):
    assert cfg.effective_patience == 3


# ------------------------------------------------------------------ variants & integrity
def _stems(files):
    return {f.rsplit(".", 1)[0] for f in files}


def test_three_way_split_isolation(coco, cfg, tmp_path):
    before = copy.deepcopy(coco)
    m = build_variants(coco, "imgs", tmp_path, cfg)
    assert coco == before                                            # clean source untouched
    sp = m["split"]
    tr, va, te = (set(sp[k]["image_ids"]) for k in ("train", "val", "test"))
    assert not (tr & va or tr & te or va & te)                       # no image in two splits
    assert tr | va | te == {i["id"] for i in coco["images"]}         # every image in exactly one split
    assert (len(tr), len(va), len(te)) == (30, 8, 12)                # 0.60 / 0.15 / 0.25 of 50
    assert not (set(m["train_files"]) & set(m["val_files"]) or set(m["train_files"]) & set(m["test_files"])
                or set(m["val_files"]) & set(m["test_files"]))
    for k in ("train", "val", "test"):                               # manifest records split metadata
        for key in ("image_ids", "n_annotations", "class_instances", "annotation_ids_sha",
                    "clean_annotations_sha", "yolo_label_sha"):
            assert key in sp[k]
    assert sp["classes_missing"] == {"train": [], "val": [], "test": []}


def test_split_identical_across_variants_and_runs(coco, cfg, tmp_path):
    a = build_variants(coco, "imgs", tmp_path / "a", cfg)
    b = build_variants(coco, "imgs", tmp_path / "b", ExperimentConfig(epochs=3, noise_rates=[0.5]))
    for k in ("train", "val", "test"):          # split depends only on data + seed + fractions
        assert a["split"][k]["image_ids"] == b["split"][k]["image_ids"]
    assert {(v["val_label_sha"], v["test_label_sha"]) for v in a["variants"]} == {
        (a["val_label_sha"], a["test_label_sha"])}


def test_label_integrity_val_and_test_identical_and_clean(coco, cfg, tmp_path):
    m = build_variants(coco, "imgs", tmp_path, cfg)
    clean_val = {p.name: p.read_bytes() for p in (tmp_path / "clean" / "labels" / "val").glob("*.txt")}
    for v in m["variants"]:
        vdir = tmp_path / v["name"]
        got = {p.name: p.read_bytes() for p in (vdir / "labels" / "val").glob("*.txt")}
        assert got == clean_val                                      # byte-identical clean validation
    # test labels equal labels freshly computed from the untouched clean annotations
    from annotalens.experiments.noise_generator import coco_to_yolo_labels
    test_ids = set(m["split"]["test"]["image_ids"])
    expected = coco_to_yolo_labels({**coco, "images": [i for i in coco["images"] if i["id"] in test_ids],
                                    "annotations": [a for a in coco["annotations"] if a["image_id"] in test_ids]})
    for stem, lines in expected.items():
        assert (tmp_path / TEST_DIR_NAME / "labels" / "test" / f"{stem}.txt").read_text().split("\n")[:len(lines)] == lines


def test_noise_only_touches_training_annotations(coco, cfg, tmp_path):
    m = build_variants(coco, "imgs", tmp_path, cfg)
    train_ids = set(m["split"]["train"]["image_ids"])
    for v in m["variants"][1:]:
        log = json.loads((tmp_path / v["name"] / "noise_log.json").read_text())
        assert log and all(e["image_id"] in train_ids for e in log)
        assert v["n_changes"] == round(v["rate"] * m["train_annotations"])


def test_test_set_isolated_from_training(coco, cfg, tmp_path):
    import yaml

    img_dir = tmp_path / "shared"
    img_dir.mkdir()
    for i in coco["images"]:
        (img_dir / i["file_name"]).write_bytes(b"jpg")
    vroot = tmp_path / "v"
    m = build_variants(coco, str(img_dir), vroot, cfg)
    for v in cfg.select("full"):
        link_images(m, img_dir, vroot / v)
    link_images(m, img_dir, vroot / TEST_DIR_NAME, splits=("test",))
    test_stems = _stems(m["test_files"])
    for v in cfg.select("full"):
        d = yaml.safe_load((vroot / v / "data.yaml").read_text())
        assert set(d) >= {"train", "val"} and "test" not in d          # training config never names a test split
        present = {p.stem for p in (vroot / v).rglob("*") if p.is_file() and p.suffix in (".jpg", ".txt")}
        assert not present & test_stems                              # no test image or label in a variant
        runner.check_training_yaml(vroot / v / "data.yaml", m["test_files"])
    t = yaml.safe_load((vroot / TEST_DIR_NAME / "data.yaml").read_text())
    assert t["test"] == "images/test" and {p.name for p in (vroot / TEST_DIR_NAME / "images" / "test").iterdir()} \
        == set(m["test_files"])
    # a leaked test image is detected before training
    leak = vroot / "clean" / "images" / "train" / m["test_files"][0]
    leak.write_bytes(b"jpg")
    with pytest.raises(ValueError, match="held-out test images"):
        runner.check_training_yaml(vroot / "clean" / "data.yaml", m["test_files"])
    with pytest.raises(ValueError, match="must not contain a 'test' key"):
        runner.check_training_yaml(vroot / TEST_DIR_NAME / "data.yaml")


def test_stratified_split_covers_rare_classes():
    # 40 images: 36 'person'-only, 4 with a rare class -> a random 25 % test split often misses it
    images = [{"id": i, "file_name": f"{i}.jpg", "width": 10, "height": 10} for i in range(40)]
    anns = [{"id": i, "image_id": i, "category_id": 2 if i < 4 else 1, "bbox": [0, 0, 5, 5]} for i in range(40)]
    coco = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "p"}, {"id": 2, "name": "r"}]}
    for seed in range(10):
        tr, va, te = split_images(coco, 0.15, 0.25, seed)
        rare = {0, 1, 2, 3}
        assert rare & set(tr) and rare & set(te) and rare & set(va)
        assert (len(tr), len(va), len(te)) == (24, 6, 10)


def test_split_fraction_validation():
    with pytest.raises(ValueError):
        ExperimentConfig(val_fraction=0.5, test_fraction=0.4)


def test_variants_and_changes(coco, cfg, tmp_path):
    m = build_variants(coco, "imgs", tmp_path, cfg)
    assert len(m["variants"]) == 21 and (tmp_path / TEST_DIR_NAME / "data.yaml").exists()
    clean = next(v for v in m["variants"] if v["name"] == "clean")
    assert clean["n_changes"] == 0
    n_train = m["train_annotations"]
    for v in m["variants"][1:]:
        assert v["n_changes"] == round(v["rate"] * n_train)          # exact, training annotations only
        assert v["train_label_sha"] != clean["train_label_sha"]


def test_build_subset_of_variants_only(coco, cfg, tmp_path):
    m = build_variants(coco, "imgs", tmp_path, cfg, names=cfg.select("pilot"))
    assert len(m["variants"]) == 21                                  # manifest describes the full design
    built = {p.name for p in tmp_path.iterdir() if p.is_dir()}
    assert built == set(cfg.select("pilot")) | {TEST_DIR_NAME}


def test_deterministic_generation(coco, cfg, tmp_path):
    a = build_variants(coco, "imgs", tmp_path / "a", cfg)
    b = build_variants(coco, "imgs", tmp_path / "b", cfg)
    assert [v["train_label_sha"] for v in a["variants"]] == [v["train_label_sha"] for v in b["variants"]]
    c = build_variants(coco, "imgs", tmp_path / "c", ExperimentConfig(epochs=3, seed=7))
    assert a["train_files"] != c["train_files"]                      # seed controls the split


def test_split_is_seeded_and_disjoint(coco):
    tr, va, te = split_images(coco, 0.15, 0.25, 42)
    assert split_images(coco, 0.15, 0.25, 42) == (tr, va, te)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    assert split_images(coco, 0.15, 0.25, 7) != (tr, va, te)


def test_noise_nested_across_rates(coco):
    small, log_s = apply_noise(coco, NoiseSpec("omission", 0.05, seed=3))
    large, log_l = apply_noise(coco, NoiseSpec("omission", 0.20, seed=3))
    assert {e["annotation_id"] for e in log_s} < {e["annotation_id"] for e in log_l}
    _, d_s = apply_noise(coco, NoiseSpec("displacement", 0.05, seed=3))
    _, d_l = apply_noise(coco, NoiseSpec("displacement", 0.20, seed=3))
    big = {e["annotation_id"]: e["new_bbox"] for e in d_l}
    assert all(big[e["annotation_id"]] == e["new_bbox"] for e in d_s)   # same objects, same magnitude
    _, i_s = apply_noise(coco, NoiseSpec("insertion", 0.05, seed=3))
    _, i_l = apply_noise(coco, NoiseSpec("insertion", 0.20, seed=3))
    assert [e["image_id"] for e in i_s] == [e["image_id"] for e in i_l][:len(i_s)]


def test_hardlink_layout(coco, cfg, tmp_path):
    img_dir = tmp_path / "shared"
    img_dir.mkdir()
    for i in coco["images"]:
        (img_dir / i["file_name"]).write_bytes(b"jpg")
    m = build_variants(coco, str(img_dir), tmp_path / "v", cfg, names=["clean"])
    assert link_images(m, img_dir, tmp_path / "v" / "clean", mode="hardlink") == m["train_images"] + m["val_images"]
    linked = tmp_path / "v" / "clean" / "images" / "train" / m["train_files"][0]
    assert linked.read_bytes() == b"jpg" and linked.parent.parent.parent.name == "clean"
    with pytest.raises(FileNotFoundError):
        link_images({**m, "train_files": ["nope.jpg"], "val_files": []}, img_dir, tmp_path / "x")


# ------------------------------------------------------------------ runner
def _fake_train(fail: set[str] = frozenset(), base: float = 0.60, bad_metrics: set[str] = frozenset()):
    """Pretend training: mAP degrades with noise rate (purely for exercising code paths)."""
    def fn(variant, seed, data_yaml, test_yaml, work_dir):
        assert test_yaml.parent.name == TEST_DIR_NAME                # every model scored on the held-out test set
        assert TEST_DIR_NAME not in str(data_yaml)
        if variant in fail:
            raise RuntimeError("CUDA out of memory (simulated)")
        rate = 0.0 if variant == "clean" else int(variant.rsplit("_", 1)[1]) / 100
        m50 = base * (1 - rate)
        csv = work_dir / "ultra_results.csv"
        rows = [f"{e},{1.0 / e:.3f},0.5,0.4,{m50 * e / 3:.4f},{m50 * e / 6:.4f},1.0" for e in (1, 2, 3)]
        csv.write_text(CSV_HEADER + "\n" + "\n".join(rows) + "\n")
        metrics = {"precision": 0.5, "recall": 0.4, "map50": m50, "map50_95": m50 / 2}
        if variant in bad_metrics:
            metrics["map50"] = float("nan")
        return {"metrics": metrics, "metrics_alt": dict(metrics), "results_csv": csv, "args_yaml": None,
                "weights": None, "train_seconds": 1.5}
    return fn


@pytest.fixture
def prepared(coco, cfg, tmp_path):
    vroot = tmp_path / "variants"
    m = build_variants(coco, "imgs", vroot, cfg)
    return m, vroot, tmp_path / "results"


def test_execute_resume_and_failures(prepared, cfg):
    m, vroot, res = prepared
    plan = runner.plan_runs(cfg, "pilot", res)
    assert len(plan) == 6
    out = runner.execute_plan(plan, cfg, vroot, res, _fake_train(fail={"scale_30"}, bad_metrics={"insertion_30"}),
                              manifest=m, log=lambda s: None)
    assert len(out["completed"]) == 4 and set(out["failed"]) == {"scale_30/seed_42", "insertion_30/seed_42"}
    st = runner.read_status(runner.run_dir(res, "scale_30", 42))
    assert st["status"] == "failed" and "out of memory" in st["error"]
    assert not (runner.run_dir(res, "insertion_30", 42) / "results_summary.json").exists()   # no invented metric
    summary = json.loads((runner.run_dir(res, "omission_30", 42) / "results_summary.json").read_text())
    for key in ("precision", "recall", "map50", "map50_95", "train_seconds", "best_epoch", "final_epoch",
                "noise_type", "rate", "noise_seed", "seed", "status", "config", "config_hash", "eval_weights",
                "train_label_sha", "val_label_sha", "n_label_changes", "nature"):
        assert key in summary, key
    assert summary["final_epoch"] == 3 and summary["best_epoch"] == 3 and summary["noise_seed"] == cfg.seed
    assert (runner.run_dir(res, "omission_30", 42) / "results.csv").exists()
    # resume: only the failures remain; with retry disabled nothing remains
    assert sorted(runner.plan_runs(cfg, "pilot", res)) == [("insertion_30", 42), ("scale_30", 42)]
    assert runner.plan_runs(cfg, "pilot", res, retry_failed=False) == []
    # full mode after pilot: pilot runs count towards the full design
    assert len(runner.plan_runs(cfg, "full", res)) == 21 - 4


def test_time_budget_leaves_runs_pending(prepared, cfg):
    m, vroot, res = prepared
    plan = runner.plan_runs(cfg, "full", res)
    out = runner.execute_plan(plan, cfg, vroot, res, _fake_train(), manifest=m, time_budget_s=1.0,
                              initial_run_estimate_s=5.0, log=lambda s: None)
    assert out["completed"] == [] and len(out["skipped_time_budget"]) == 21


def test_import_previous_session(prepared, cfg, tmp_path):
    m, vroot, res = prepared
    prev = tmp_path / "kaggle_input" / "prev_output" / "results"
    runner.execute_plan(runner.plan_runs(cfg, "pilot", prev), cfg, vroot, prev, _fake_train(), manifest=m,
                        log=lambda s: None)
    other = ExperimentConfig(epochs=99)
    prev2 = tmp_path / "kaggle_input" / "other_output" / "results"
    runner.execute_plan([("omission_05", 42)], other, vroot, prev2, _fake_train(), manifest=m, log=lambda s: None)
    imp = runner.import_previous_results([tmp_path / "kaggle_input"], res, cfg)
    assert len(imp["imported"]) == 6 and imp["rejected_config_mismatch"] == ["omission_05/seed_42"]
    assert len(runner.plan_runs(cfg, "full", res)) == 15
    assert runner.import_previous_results([tmp_path / "kaggle_input"], res, cfg)["imported"] == []   # idempotent
    # label-hash check: a run trained on different labels is refused even with a matching config hash
    tampered = {**m, "variants": [{**v, "train_label_sha": "x"} if v["name"] == "clean" else v for v in m["variants"]]}
    imp2 = runner.import_previous_results([tmp_path / "kaggle_input"], tmp_path / "fresh", cfg, manifest=tampered)
    assert imp2["rejected_data_mismatch"] == ["clean/seed_42"] and len(imp2["imported"]) == 5


def test_consolidate_and_comparison(prepared, cfg):
    m, vroot, res = prepared
    runner.execute_plan(runner.plan_runs(cfg, "full", res), cfg, vroot, res, _fake_train(fail={"scale_05"}),
                        manifest=m, log=lambda s: None)
    status = runner.consolidate(res, cfg)
    assert status["status_counts"] == {"completed": 20, "failed": 1} and not status["complete"]
    idx = pd.read_csv(res / "runs_index.csv")
    assert len(idx) == 21 and idx.loc[idx.variant == "scale_05", "status"].item() == "failed"
    cmp = pd.read_csv(res / "comparison.csv")
    assert "scale_05" not in set(cmp.variant) and len(cmp) == 20
    row = cmp[cmp.variant == "omission_30"].iloc[0]
    assert row.delta_map50 == pytest.approx(-0.18) and row.rel_map50_pct == pytest.approx(-30.0)
    assert row.direction_map50 == "degradation" and row.direction_precision == "no change"
    assert cmp.loc[cmp.variant == "clean", "direction_map50"].item() == "baseline"
    assert {"train_seconds", "best_epoch", "final_epoch", "n_runs"} <= set(cmp.columns)


def test_parse_training_log(tmp_path):
    p = tmp_path / "results.csv"
    p.write_text(CSV_HEADER + "\n1,1,0.5,0.4,0.30,0.20,1\n2,1,0.5,0.4,0.50,0.30,1\n3,1,0.5,0.4,0.40,0.25,1\n")
    info = runner.parse_training_log(p)
    assert {k: info[k] for k in ("best_epoch", "final_epoch", "epochs_completed")} == \
        {"best_epoch": 2, "final_epoch": 3, "epochs_completed": 3}
    assert info["best_fitness"] == pytest.approx(0.32)
    assert info["val_map50"] == 0.40 and info["val_best_map50"] == 0.50     # validation, final vs best epoch


def test_primary_metrics_are_test_and_validation_kept_separate(prepared, cfg):
    m, vroot, res = prepared
    runner.execute_plan([("clean", 42), ("omission_30", 42)], cfg, vroot, res, _fake_train(), manifest=m,
                        log=lambda s: None)
    s = json.loads((runner.run_dir(res, "omission_30", 42) / "results_summary.json").read_text())
    assert s["metrics_split"] == "test" and s["eval_dataset"] == TEST_DIR_NAME
    assert s["map50"] == pytest.approx(0.42)                                 # test metric from train_fn
    assert s["val_map50"] == pytest.approx(0.42) and "val_best_map50" in s   # training-log validation, separate
    assert s["test_label_sha"] == m["test_label_sha"] and "test_metrics_best_weights" in s
    cmp = compare_to_baseline(load_results(res))
    assert set(cmp.metrics_split) == {"test"} and "val_map50" in cmp and "delta_val_map50" not in cmp


def test_comparison_never_mixes_test_and_validation_rows():
    rows = pd.DataFrame([
        {"variant": "clean", "noise_type": None, "rate": 0.0, "precision": .5, "recall": .5, "map50": .50,
         "map50_95": .3, "metrics_split": "test"},
        {"variant": "omission_10", "noise_type": "omission", "rate": .1, "precision": .5, "recall": .5,
         "map50": .45, "map50_95": .3, "metrics_split": "test"},
        {"variant": "scale_10", "noise_type": "scale", "rate": .1, "precision": .9, "recall": .9, "map50": .90,
         "map50_95": .9, "metrics_split": "validation (training log)"},
    ])
    cmp = compare_to_baseline(rows)
    assert set(cmp.variant) == {"clean", "omission_10"} and set(cmp.metrics_split) == {"test"}


def test_training_refuses_config_exposing_test(prepared, cfg):
    m, vroot, res = prepared
    yml = vroot / "clean" / "data.yaml"
    yml.write_text(yml.read_text() + "test: images/test\n")
    out = runner.execute_plan([("clean", 42)], cfg, vroot, res, _fake_train(), manifest=m, log=lambda s: None)
    assert out["failed"] == ["clean/seed_42"]
    assert "test" in runner.read_status(runner.run_dir(res, "clean", 42))["error"]


def test_repeated_seeds_aggregate(prepared):
    m, vroot, res = prepared
    cfg2 = ExperimentConfig(epochs=3, train_seeds=[1, 2])
    runner.execute_plan(runner.plan_runs(cfg2, ["clean", "omission_10"], res), cfg2, vroot, res, _fake_train(),
                        manifest=m, log=lambda s: None)
    cmp = compare_to_baseline(load_results(res))
    assert set(cmp.n_runs) == {2}


def test_legacy_csv_fallback_with_seed_folders(tmp_path):
    for v, m50 in (("clean", 0.5), ("omission_10", 0.4)):
        d = tmp_path / "runs" / v / "seed_42"
        d.mkdir(parents=True)
        (d / "results.csv").write_text(CSV_HEADER + f"\n1,1,0.5,0.4,{m50},0.2,1\n")
    r = load_results(tmp_path).set_index("variant")
    assert r.loc["omission_10", "rate"] == 0.1 and r.loc["omission_10", "seed"] == 42


# ------------------------------------------------------------------ dashboard import contract
def test_results_zip_imports_into_dashboard(prepared, cfg, tmp_path):
    from streamlit.testing.v1 import AppTest

    m, vroot, res = prepared
    runner.execute_plan(runner.plan_runs(cfg, "pilot", res), cfg, vroot, res, _fake_train(), manifest=m,
                        log=lambda s: None)
    runner.consolidate(res, cfg)
    zip_path = shutil.make_archive(str(tmp_path / "annotalens_results"), "zip", res)   # exactly as the notebook
    extracted = tmp_path / "experiments_dir" / "results"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extracted)
    assert len(load_results(extracted)) == 6
    script = f"""
from pathlib import Path
from annotalens.dashboard.pages import experiments
experiments.EXPERIMENTS_DIR = Path(r"{tmp_path / 'experiments_dir'}")
experiments.render()
"""
    at = AppTest.from_string(script, default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not any("No experiment results" in i.value for i in at.info)
    assert any("Experiment status" in c.value for c in at.caption)
    assert any("held-out clean test set" in c.value for c in at.caption)   # import contract: test-set metrics
    assert not at.warning
