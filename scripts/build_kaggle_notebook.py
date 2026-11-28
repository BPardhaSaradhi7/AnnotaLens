"""Regenerate notebooks/kaggle/annotalens_noise_experiment.ipynb from the cell sources below.

The notebook is a thin layer over tested library code (annotalens.experiments.*).
"""

from __future__ import annotations

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = [
("md", """# AnnotaLens · O5 – Controlled annotation-noise → YOLOv8n model-impact experiment

**Nature of the experiment: controlled simulation.** Training labels are corrupted synthetically
(displacement, scaling, class flips, omissions, insertions at 5/10/20/30 %). This does **not** model real
human annotator behaviour.

| Design element | Setting |
|---|---|
| Data | COCO val2017 subset (150 images, 6 vehicle/person classes) |
| Split | one seeded, class-aware **three-way** image split for all runs: **train** 90 / **val** 22 / **test** 38 |
| Configurations | 1 clean baseline + 5 noise types × 4 rates = **21** |
| Noise | **training labels only**, seeded, *nested* across rates |
| Validation | clean, identical in all runs; used by Ultralytics during training (monitoring, best.pt) only |
| Test | clean, identical in all runs; **never seen by `train()`**; scored once per run after training |
| Model | identical YOLOv8n pretrained weights (SHA-256 recorded), identical hyper-parameters, no early stopping |
| Primary metrics | precision, recall, mAP@0.5, mAP@0.5:0.95 on the **held-out test set**, last-epoch weights |
| Records | per run: noise type/rate/seed, training seed, config hash, train/val/test label hashes, test metrics, separate `val_*` training-log metrics, duration, best/final epoch, status |

**Kaggle setup:** GPU accelerator (T4/P100) · Internet ON (pip + pretrained weights) ·
attach datasets `annotalens-code` and `annotalens-coco-subset` (built by `scripts/package_for_kaggle.py`) ·
for later sessions also attach the previous session's notebook output to resume."""),
("md", "## 0 · Settings (the only cell you normally edit)"),
("code", """RUN_MODE = "pilot"          # "pilot" (clean + each type at 30 %) | "full" (21 configs) | ["clean", "omission_10", ...]
TRAIN_SEEDS = None          # None → use experiment_config.json; e.g. [42, 43, 44] for repeated runs
TIME_BUDGET_HOURS = 11.0    # stop starting new runs after this (Kaggle sessions end at 12 h)
RETRY_FAILED = True         # re-attempt runs that failed in earlier sessions
SAVE_WEIGHTS = True         # copy best.pt/last.pt to /kaggle/working/artifacts (not part of results ZIP)
ALLOW_COCO_DOWNLOAD = False # only if the coco-subset dataset is not attached (~253 MB official download)
ULTRALYTICS_SPEC = "ultralytics==8.3.40"   # pinned; change only deliberately (recorded in every run)
QUICK_SMOKE_TEST = False    # True → 1 epoch, 2 runs, written to a separate folder (pipeline check only)"""),
("md", "## 1 · Environment: GPU, dependencies, inputs"),
("code", """import os, sys, json, time, shutil, subprocess, hashlib, platform
from pathlib import Path

# Official Ultralytics weights are trusted; newer torch defaults to weights_only=True, which older
# Ultralytics releases cannot load. Must be set before torch is imported.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd() / "kaggle_working"
WORK.mkdir(parents=True, exist_ok=True)

def find(pattern, max_depth=6):
    if not INPUT.exists():
        return []
    hits = []
    for p in INPUT.rglob(pattern):
        if len(p.relative_to(INPUT).parts) <= max_depth:
            hits.append(p)
    return sorted(hits)

code_hits = find("annotalens/__init__.py")
assert code_hits, "Attach the 'annotalens-code' dataset (built with scripts/package_for_kaggle.py)."
PROJECT_DIR = code_hits[0].parents[2]
sys.path.insert(0, str(PROJECT_DIR / "src"))
print("AnnotaLens code:", PROJECT_DIR)

# Only Ultralytics is installed; the project's pinned local stack (streamlit, numpy 2.1, ...) is NOT,
# to avoid replacing Kaggle's CUDA-matched torch/numpy.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", ULTRALYTICS_SPEC], check=True)
import torch, numpy, pandas, ultralytics
from ultralytics import YOLO

assert torch.cuda.is_available(), "No GPU: enable a GPU accelerator (Settings → Accelerator). Never run this locally."
ENV = {"gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count(),
       "cuda": torch.version.cuda, "torch": torch.__version__, "ultralytics": ultralytics.__version__,
       "numpy": numpy.__version__, "pandas": pandas.__version__, "python": platform.python_version()}
print(json.dumps(ENV, indent=1))
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])"""),
("md", "## 2 · Configuration and clean source data"),
("code", """from annotalens.experiments.experiment_config import ExperimentConfig, build_variants, link_images, TEST_DIR_NAME
from annotalens.experiments import runner

# A config placed in its own attached dataset overrides the packaged one. Copies inside previous
# results folders (next to experiment_manifest.json) are records, never overrides.
override = [p for p in find("experiment_config.json")
            if PROJECT_DIR not in p.parents and not (p.parent / "experiment_manifest.json").exists()]
cfg_path = override[0] if override else PROJECT_DIR / "experiment_config.json"
cfg = ExperimentConfig.from_json(cfg_path) if cfg_path.exists() else ExperimentConfig()
if TRAIN_SEEDS is not None:
    cfg.train_seeds = list(TRAIN_SEEDS)          # selection-only: does not change the config hash
if QUICK_SMOKE_TEST:
    cfg.epochs = 1
print("config:", cfg_path if cfg_path.exists() else "defaults", "| hash", cfg.config_hash())
print(json.dumps(cfg.to_dict(), indent=1))

subset_hits = find("instances_subset.json")
if subset_hits:
    SUBSET_JSON = subset_hits[0]
    IMAGE_DIR = SUBSET_JSON.parent / "images"
else:
    assert ALLOW_COCO_DOWNLOAD, "Attach 'annotalens-coco-subset' or set ALLOW_COCO_DOWNLOAD = True."
    def prep(*a):
        r = subprocess.run([sys.executable, str(PROJECT_DIR / "scripts/prepare_dataset.py"), *a],
                           capture_output=True, text=True, env={**os.environ, "ANNOTALENS_DATA_DIR": str(WORK / "data")})
        print(r.stdout[-1500:], r.stderr[-1500:]); assert r.returncode == 0
    prep("--download-annotations"); prep("--select", str(cfg.n_images), "--categories", *cfg.categories, "--seed", str(cfg.seed))
    prep("--download-images")
    SUBSET_JSON = WORK / "data/processed/coco_subset/instances_subset.json"
    IMAGE_DIR = SUBSET_JSON.parent / "images"
clean = json.loads(SUBSET_JSON.read_text())
CLEAN_SHA256 = hashlib.sha256(SUBSET_JSON.read_bytes()).hexdigest()
manifest_hits = find("coco_subset.manifest.json")
if manifest_hits:
    rec = next((f for f in json.loads(manifest_hits[0].read_text()).get("files", []) if f["path"] == SUBSET_JSON.name), None)
    assert rec is None or rec["sha256"] == CLEAN_SHA256, "Subset annotations differ from the manifest checksum!"
missing = [i["file_name"] for i in clean["images"] if not (IMAGE_DIR / i["file_name"]).exists()]
assert not missing, f"{len(missing)} images missing, e.g. {missing[:3]}"
# /kaggle/input is read-only and on another filesystem: copy the images once into /kaggle/working so
# every variant can hard-link them (no per-variant copies).
SHARED_IMAGES = WORK / "images_shared"
SHARED_IMAGES.mkdir(exist_ok=True)
for i in clean["images"]:
    dst = SHARED_IMAGES / i["file_name"]
    if not dst.exists():
        shutil.copy2(IMAGE_DIR / i["file_name"], dst)
IMAGE_DIR = SHARED_IMAGES
print(f"clean source: {len(clean['images'])} images, {len(clean['annotations'])} annotations, sha256 {CLEAN_SHA256[:12]}…")"""),
("md", "## 3 · Build clean + noisy training-label variants (deterministic, cheap; rebuilt each session)"),
("code", """RESULTS = WORK / ("results_smoke_test" if QUICK_SMOKE_TEST else "results")
VARIANTS = WORK / "variants"
ARTIFACTS = WORK / "artifacts"
RESULTS.mkdir(parents=True, exist_ok=True)

selected = cfg.select(RUN_MODE)
if QUICK_SMOKE_TEST:
    selected = selected[:2]
manifest = build_variants(clean, str(IMAGE_DIR), VARIANTS, cfg, names=selected)
manifest["clean_source_sha256"] = CLEAN_SHA256
manifest["environment"] = ENV
for name in selected:                       # training variants: train + val images only
    link_images(manifest, IMAGE_DIR, VARIANTS / name, mode="hardlink", splits=("train", "val"))
link_images(manifest, IMAGE_DIR, VARIANTS / TEST_DIR_NAME, mode="hardlink", splits=("test",))
(RESULTS / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2))
(RESULTS / "experiment_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
sp = manifest["split"]
print(f"split ({sp['method']}, seed {sp['seed']}), identical for all runs:")
for k in ("train", "val", "test"):
    print(f"  {k:<5} {sp[k]['n_images']:>3} images {sp[k]['n_annotations']:>4} boxes  {sp[k]['class_instances']}")
print("classes missing per split:", sp["classes_missing"])
print("val label sha:", manifest["val_label_sha"], "| test label sha:", manifest["test_label_sha"])
for v in manifest["variants"]:
    if v["name"] in selected:
        print(f"  {v['name']:<18} changes={v['n_changes']:>4}  train_label_sha={v['train_label_sha']}")"""),
("md", "## 4 · Resume: import completed runs from previous sessions, then plan"),
("code", """previous_roots = [p.parent for p in find("experiment_status.json", max_depth=8)]
if previous_roots:
    imp = runner.import_previous_results(previous_roots, RESULTS, cfg, manifest=manifest)
    print("imported from previous sessions:", len(imp["imported"]))
    if imp["rejected_config_mismatch"]:
        print("NOT imported (different config hash):", imp["rejected_config_mismatch"])
    if imp["rejected_data_mismatch"]:
        print("NOT imported (train/val/test labels differ from this session):", imp["rejected_data_mismatch"])
plan = runner.plan_runs(cfg, selected if QUICK_SMOKE_TEST else RUN_MODE, RESULTS, retry_failed=RETRY_FAILED)
print(f"{len(plan)} run(s) to execute:", [f"{v}/s{s}" for v, s in plan])"""),
("md", """## 5 · Training (train + clean val) and final held-out test evaluation (identical for every run)
`train()` only ever receives the variant's `data.yaml` (keys `train`, `val`; no `test`). The held-out
`test_clean/data.yaml` is used exclusively by `evaluate()` after training finished."""),
("code", """# Pretrained weights: downloaded once, hashed, and the same file used for every run.
WEIGHTS = WORK / cfg.model
if not WEIGHTS.exists():
    YOLO(cfg.model)                      # triggers the official download into the CWD
    if Path(cfg.model).exists() and Path(cfg.model).resolve() != WEIGHTS.resolve():
        shutil.move(cfg.model, WEIGHTS)
assert WEIGHTS.exists(), f"pretrained weights {cfg.model} not found after download"
ENV["pretrained_weights_sha256"] = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
print("pretrained weights:", WEIGHTS, ENV["pretrained_weights_sha256"][:16])
ULTRA = WORK / "ultra_runs"

def evaluate(weights_path, test_yaml, name):
    \"\"\"Final evaluation on the held-out clean TEST split (never used during training).\"\"\"
    m = YOLO(str(weights_path)).val(data=str(test_yaml), split="test", imgsz=cfg.imgsz, batch=cfg.batch,
                                    conf=0.001, iou=0.7, plots=False, verbose=False,
                                    project=str(ULTRA), name=name, exist_ok=True)
    return {"precision": float(m.box.mp), "recall": float(m.box.mr),
            "map50": float(m.box.map50), "map50_95": float(m.box.map)}

def train_fn(variant, seed, data_yaml, test_yaml, work_dir):
    assert TEST_DIR_NAME not in str(data_yaml), "test data must never be passed to train()"
    name = f"{variant}_s{seed}"
    run_path = ULTRA / name
    last = run_path / "weights" / "last.pt"
    resumed = False
    t0 = time.perf_counter()
    if last.exists() and not (run_path / "COMPLETE").exists():
        try:                                   # interrupted in this session (e.g. kernel restart)
            YOLO(str(last)).train(resume=True)
            resumed = True
        except Exception as exc:
            print("    resume failed, restarting from scratch:", exc)
    if not resumed:
        shutil.rmtree(run_path, ignore_errors=True)
        YOLO(str(WEIGHTS)).train(data=str(data_yaml), epochs=cfg.epochs, imgsz=cfg.imgsz, batch=cfg.batch,
                                 seed=seed, deterministic=cfg.deterministic, patience=cfg.effective_patience,
                                 workers=cfg.workers, pretrained=True, project=str(ULTRA), name=name,
                                 exist_ok=True, plots=False, verbose=False)
    secs = time.perf_counter() - t0
    (run_path / "COMPLETE").write_text("ok")
    weights = {"last": run_path / "weights" / "last.pt", "best": run_path / "weights" / "best.pt"}
    primary = evaluate(weights[cfg.eval_weights], test_yaml, f"{name}_test_{cfg.eval_weights}")
    other = "best" if cfg.eval_weights == "last" else "last"
    alt = evaluate(weights[other], test_yaml, f"{name}_test_{other}") if weights[other].exists() else None
    return {"metrics": primary, "metrics_alt": alt, "results_csv": run_path / "results.csv",
            "args_yaml": run_path / "args.yaml", "weights": weights if SAVE_WEIGHTS else None,
            "train_seconds": secs, "extra": {"resumed_partial_run": resumed}}"""),
("md", "## 6 · Run (failures are recorded and skipped; completed runs are never repeated)"),
("code", """summary = runner.execute_plan(plan, cfg, VARIANTS, RESULTS, train_fn, artifacts_dir=ARTIFACTS,
                             time_budget_s=TIME_BUDGET_HOURS * 3600, initial_run_estimate_s=600,
                             manifest=manifest, env=ENV)
print(json.dumps({k: len(v) for k, v in summary.items()}, indent=1))
if summary["failed"]:
    print("failed:", summary["failed"], "→ see runs/<variant>/seed_<s>/run_status.json")"""),
("md", "## 7 · Consolidate, compare with the clean baseline, package"),
("code", """from annotalens.experiments.result_comparison import load_results, compare_to_baseline
status = runner.consolidate(RESULTS, cfg)
print(json.dumps(status, indent=1))
cmp_path = RESULTS / "comparison.csv"
if cmp_path.exists():
    cmp = pandas.read_csv(cmp_path)
    print("PRIMARY: held-out TEST set metrics vs clean baseline")
    cols = ["variant", "metrics_split", "n_runs", "map50", "delta_map50", "rel_map50_pct", "direction_map50",
            "map50_95", "delta_map50_95", "rel_map50_95_pct", "direction_map50_95"]
    display(cmp[[c for c in cols if c in cmp]])
    print("SECONDARY (monitoring only): training-time VALIDATION metrics at the final epoch")
    display(cmp[[c for c in ["variant", "val_map50", "val_map50_95", "best_epoch", "final_epoch"] if c in cmp]])
    print("Single runs per variant: small deltas may be training noise; use several TRAIN_SEEDS before concluding.")
else:
    print("No comparison yet (clean baseline not completed).")
zip_path = shutil.make_archive(str(WORK / "annotalens_results"), "zip", RESULTS)
print("Upload to the dashboard (Model Impact → Results):", zip_path, f"{Path(zip_path).stat().st_size/1e6:.2f} MB")
if SAVE_WEIGHTS and ARTIFACTS.exists():
    print("Model weights (separate):", ARTIFACTS)"""),
("md", """## Next session (multi-session execution)
1. **Save Version → Save & Run All (Commit)** so `/kaggle/working` (incl. `results/`) becomes the version's output.
2. In the next session: *Add Input → Your Work → this notebook's output*. Cell 4 imports every completed run
   whose config hash matches and skips it; only unfinished/failed runs are executed.
3. Repeat until `experiment_status.json` shows `"complete": true`, then download `annotalens_results.zip`."""),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            # ASCII-only code so output never depends on the console encoding.
            lines = [ln.replace("→", "->").replace("…", "...").replace("≥", ">=") for ln in lines]
            assert all(ln.isascii() for ln in lines), [ln for ln in lines if not ln.isascii()]
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines})
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle" / "annotalens_noise_experiment.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print(f"Wrote {out}")
