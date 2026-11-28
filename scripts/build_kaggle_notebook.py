"""Regenerate notebooks/kaggle/annotalens_noise_experiment.ipynb from the cell sources below."""

from __future__ import annotations

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = [
("md", """# AnnotaLens – O5 controlled annotation-noise → YOLO model-impact experiment

Runs on a **Kaggle or Google Colab GPU runtime** (enable GPU + Internet). Do not run locally.

Pipeline: COCO val2017 subset (clean reference) → controlled noisy training-label variants
(displacement, scale, class flip, omission, insertion × rates) → identical YOLO training per variant
→ evaluation on the **same clean validation labels** → `results_summary.json` per run.

**Integrity rules:** noise rates are experimental settings; every number in the results comes from
an actual training run in this notebook; original COCO annotations are never modified.
With ~150 images, single runs are noisy – use several `TRAIN_SEEDS` before drawing conclusions."""),
("md", "## 1 · Setup"),
("code", """import os, subprocess, sys, json, shutil
from pathlib import Path

# Option A: clone your repository (set REPO_URL). Option B: attach the project as a Kaggle dataset
# and set PROJECT_DIR to it.
REPO_URL = os.environ.get("ANNOTALENS_REPO", "")          # e.g. https://github.com/<you>/AnnotaLens.git
WORK = Path("/kaggle/working") if Path("/kaggle").exists() else Path("/content")
PROJECT_DIR = WORK / "AnnotaLens"
if not PROJECT_DIR.exists():
    if REPO_URL:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(PROJECT_DIR)], check=True)
    else:
        candidates = list(Path("/kaggle/input").glob("*/AnnotaLens")) if Path("/kaggle/input").exists() else []
        assert candidates, "Set REPO_URL or attach the AnnotaLens project as a Kaggle dataset."
        shutil.copytree(candidates[0], PROJECT_DIR)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.3.40", "-e", str(PROJECT_DIR)], check=True)
sys.path.insert(0, str(PROJECT_DIR / "src"))
os.chdir(PROJECT_DIR)
import torch
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")"""),
("md", "## 2 · Configuration"),
("code", """from annotalens.experiments.experiment_config import ExperimentConfig

cfg_file = PROJECT_DIR / "experiment_config.json"   # optional: exported from the dashboard
cfg = ExperimentConfig(**json.loads(cfg_file.read_text())) if cfg_file.exists() else ExperimentConfig()
N_IMAGES = 150
CATEGORIES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
TRAIN_SEEDS = [cfg.seed]            # e.g. [42, 43, 44] for repeated runs
QUICK_TEST = False                  # True: 2 variants x 3 epochs to check the pipeline
if QUICK_TEST:
    cfg.noise_types, cfg.noise_rates, cfg.epochs = ["omission"], [0.3], 3
print(json.dumps(cfg.to_dict(), indent=1)); print("variants:", len(cfg.variants()))"""),
("md", "## 3 · Data: COCO val2017 subset (official source, ~253 MB annotation zip + selected images)"),
("code", """def run(*args):
    r = subprocess.run([sys.executable, "scripts/prepare_dataset.py", *args], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:]); assert r.returncode == 0

run("--download-annotations")
run("--select", str(N_IMAGES), "--categories", *CATEGORIES, "--seed", str(cfg.seed))
run("--download-images")
SUBSET_JSON = PROJECT_DIR / "data/processed/coco_subset/instances_subset.json"
IMAGE_DIR = PROJECT_DIR / "data/processed/coco_subset/images"
clean = json.loads(SUBSET_JSON.read_text())
print(len(clean["images"]), "images,", len(clean["annotations"]), "annotations")"""),
("md", "## 4 · Build clean + noisy variants (validation labels always clean)"),
("code", """from annotalens.experiments.experiment_config import build_variants, link_images

VARIANT_DIR = WORK / "variants"
manifest = build_variants(clean, str(IMAGE_DIR), VARIANT_DIR, cfg)
for v in manifest["variants"]:
    link_images(manifest, IMAGE_DIR, VARIANT_DIR / v["name"], copy=True)  # copies avoid symlink label-path issues
print([ (v["name"], v["n_changes"]) for v in manifest["variants"] ])"""),
("md", "## 5 · Train and evaluate every variant with identical settings"),
("code", """import platform
from ultralytics import YOLO
import ultralytics

RESULTS = WORK / "results"
RESULTS.mkdir(exist_ok=True)
for seed in TRAIN_SEEDS:
    for v in manifest["variants"]:
        out = RESULTS / v["name"] / f"seed_{seed}"
        if (out / "results_summary.json").exists():
            continue                                    # resumable after a session restart
        model = YOLO(cfg.model)
        model.train(data=str(VARIANT_DIR / v["name"] / "data.yaml"), epochs=cfg.epochs, imgsz=cfg.imgsz,
                    batch=cfg.batch, seed=seed, deterministic=cfg.deterministic, project=str(WORK / "runs"),
                    name=f"{v['name']}_s{seed}", exist_ok=True, verbose=False, plots=False)
        m = model.val(data=str(VARIANT_DIR / v["name"] / "data.yaml"), imgsz=cfg.imgsz, verbose=False)
        out.mkdir(parents=True, exist_ok=True)
        summary = {"variant": v["name"], "noise_type": v["noise_type"], "rate": v["rate"], "seed": seed,
                   "n_label_changes": v["n_changes"], "train_label_sha": v["train_label_sha"],
                   "precision": float(m.box.mp), "recall": float(m.box.mr),
                   "map50": float(m.box.map50), "map50_95": float(m.box.map),
                   "config": cfg.to_dict(), "ultralytics": ultralytics.__version__,
                   "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "python": platform.python_version()}
        (out / "results_summary.json").write_text(json.dumps(summary, indent=2))
        run_dir = WORK / "runs" / f"{v['name']}_s{seed}"
        if (run_dir / "results.csv").exists():
            shutil.copy(run_dir / "results.csv", out / "training_log.csv")
        print(v["name"], seed, {k: round(summary[k], 4) for k in ("precision", "recall", "map50", "map50_95")})
shutil.copy(VARIANT_DIR / "experiment_manifest.json", RESULTS / "experiment_manifest.json")"""),
("md", "## 6 · Compare with the clean baseline and export"),
("code", """from annotalens.experiments.result_comparison import load_results, compare_to_baseline
cmp = compare_to_baseline(load_results(RESULTS))
display(cmp)
shutil.make_archive(str(WORK / "annotalens_results"), "zip", RESULTS)
print("Download", WORK / "annotalens_results.zip", "and upload it on the dashboard's Model Impact page.")"""),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines})
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle" / "annotalens_noise_experiment.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print(f"Wrote {out}")
