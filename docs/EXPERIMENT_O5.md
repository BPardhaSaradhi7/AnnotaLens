# O5 – Controlled annotation-noise → YOLOv8n model-impact experiment

> **Controlled simulation.** Training labels are corrupted synthetically. The experiment measures how
> *these* corruptions affect a detector; it does not describe real human annotator behaviour.

## Design
| Element | Setting (source: `ExperimentConfig`, `src/annotalens/experiments/experiment_config.py`) |
|---|---|
| Data | COCO val2017 subset: 150 images, 507 boxes, 6 classes (person, bicycle, car, motorcycle, bus, truck); annotations SHA-256 `733ab9d8…` |
| Split | one seeded, class-aware **three-way** image-level split for all 21 runs (`seed=42`): **train 90** img / 306 boxes · **val 22** / 62 · **test 38** / 139 (fractions 0.60 / 0.15 / 0.25); every class present in every split |
| Configurations | clean + {displacement, scale, class_flip, omission, insertion} × {5, 10, 20, 30 %} = **21** |
| Noise | training annotations only; `round(rate × N_train)` changes (e.g. 122 at 30 %); seeded and **nested** (5 % ⊂ 10 % ⊂ 20 % ⊂ 30 %: same objects, same magnitudes) |
| Validation | clean, byte-identical across variants; used by Ultralytics during training only (per-epoch monitoring, best.pt selection). Reported separately as `val_*` (training log) |
| Test | clean, identical for all runs, **held out**: no test image or label exists in any training variant, training configs contain no `test` key (checked before every run); scored once after training |
| Model | YOLOv8n, same pretrained file for every run (SHA-256 recorded), imgsz 640, batch 16, 30 epochs, `patience = epochs` (no early stopping), `deterministic=True` |
| Primary metrics | **held-out test set**, last-epoch weights (fixed budget). Test metrics of `best.pt` (selected on val, not on test) are stored as `test_metrics_best_weights` |
| Eval protocol | Ultralytics `val(data=test_clean/data.yaml, split="test", conf=0.001, iou=0.7)` |
| Metrics | precision, recall, mAP@0.5, mAP@0.5:0.95; training seconds, best epoch (Ultralytics fitness on val), final epoch, status |

**Integrity checks enforced in code:** train, val and test pairwise disjoint and covering all images
(image IDs and file names); noise changes only training annotations (checked against every change log);
val and test label hashes identical across all variants; clean source unchanged after building variants;
`check_training_yaml` refuses to train if a config names a test split or a test image sits in a training
variant; missing/NaN metrics make a run *fail*; previous-session runs are imported only if the config hash
**and** the train/val/test label hashes match. The manifest records, per split, image IDs, annotation and
class counts, annotation-ID hash, clean-annotation hash and YOLO-label hash.

**Why three splits (audit 2026-11-29).** The previous design evaluated on `eval_clean`, which contained
exactly the validation images/labels Ultralytics used during training for monitoring and best.pt
selection, so there was no independent test set. That set is now `val`; a separate `test` set was added.

## Statistical limitations of the held-out test set (read before interpreting results)
- **Size.** 38 images / 139 boxes. mAP is a mean of per-class APs, but the test set holds 107 person boxes
  and only 20 car, 5 bicycle (2 images), 4 truck, 2 bus and **1 motorcycle**. One missed or found rare-class
  object can move that class's AP by a large amount and the 6-class mAP by up to ~1/6 of that. Expect large
  run-to-run swings that have nothing to do with noise.
- **Two kinds of variance, neither estimated by default.** Training variance (seeds) needs ≥3
  `TRAIN_SEEDS`; evaluation-sampling variance (which 38 images happen to be in test) is not captured by
  seeds at all and would need an image-level bootstrap over saved test predictions (not implemented).
- **No significance claims.** The pipeline reports observed differences with direction labels
  ("improvement/degradation/no change", |Δ| < 0.001); it performs no hypothesis test and none should be
  claimed. Small differences, especially at 5–10 % noise, are likely within noise.
- **Smaller training set.** 90 instead of 120 training images lowers absolute mAP for every configuration
  equally; comparisons between configurations remain valid, absolute values are not comparable to COCO
  benchmarks.
- **Most effective remedy:** enlarge the subset (e.g. `prepare_dataset.py --select 600`), re-package, and
  re-run; this changes the data hash, so it is a new experiment, not a continuation.

## Run selection and sessions
| `RUN_MODE` | Runs | Purpose |
|---|---|---|
| `"pilot"` | clean + every type at 30 % = 6 | pipeline check + largest-effect signal; all runs count towards `full` |
| `"full"` | 21 | complete design; skips anything already completed |
| list, e.g. `["clean", "omission_10"]` | as listed | targeted re-runs (must be design variants) |

Resume is automatic: completed runs (status `completed` + `results_summary.json` + matching hashes) are
skipped; failed runs are retried when `RETRY_FAILED=True`. `TIME_BUDGET_HOURS` stops starting new runs
before Kaggle's 12-hour limit; the rest stay pending for the next session.

*Pilot trade-off:* only the highest rate is run, so no dose-response yet; it still checks every noise
type end to end. *Seeds:* a single training seed per variant cannot separate small effects from
training noise (38 test images, see limitations). Use `TRAIN_SEEDS = [42, 43, 44]` before drawing conclusions;
adding seeds later does not invalidate completed runs (seeds are selection-only, not part of the config hash).

## Kaggle procedure
1. Locally: `python scripts/package_for_kaggle.py [--config experiment_config.json]` → `dist/kaggle/`
   `annotalens-code.zip` (~0.1 MB) and `annotalens-coco-subset.zip` (~24.5 MB, verified against the manifest).
2. kaggle.com → *Datasets → New Dataset*: upload each ZIP as its own private dataset
   (suggested names `annotalens-code`, `annotalens-coco-subset`).
3. *Code → New Notebook → File → Import Notebook*: `notebooks/kaggle/annotalens_noise_experiment.ipynb`.
4. Notebook settings: Accelerator **GPU T4 ×1** (or P100), **Internet on** (phone-verified account needed),
   *Add Input* → both datasets.
5. **Pilot:** keep `RUN_MODE = "pilot"`; optionally first `QUICK_SMOKE_TEST = True` (1 epoch, 2 runs,
   separate folder) → *Save Version → Save & Run All*. Download `annotalens_results.zip` from the output and
   upload it on the dashboard → *Model Impact Experiments → Results*.
6. **Full / next sessions:** set `RUN_MODE = "full"`, *Add Input → Your Work →* the previous version of this
   notebook (its output), *Save & Run All*. Repeat until `experiment_status.json` reports `"complete": true`.

## Output (`/kaggle/working`)
```
results/                         ← zip of this = annotalens_results.zip (dashboard import)
  experiment_manifest.json       split, file lists, hashes, all 21 variants, environment
  experiment_config.json
  runs/<variant>/seed_<s>/{run_status.json, results_summary.json, results.csv, args.yaml, noise_log.json}
  runs_index.csv                 every designed run with status (completed / failed / pending)
  comparison.csv                 TEST metrics vs clean baseline: delta_*, rel_*_pct, direction_*; val_* = training-log validation (monitoring)
  experiment_status.json
artifacts/<variant>/seed_<s>/{last.pt, best.pt}   (not in the ZIP)
variants/, images_shared/, ultra_runs/            working data (rebuilt deterministically each session)
```

## Resource estimates (ESTIMATES – not measured; verify with the pilot's `train_seconds`)
| Item | Estimate |
|---|---|
| One run (30 epochs, 120 train imgs, T4) | ~3–6 min incl. two evaluations |
| Pilot (6 runs) | ~20–40 min |
| Full (21 runs, 1 seed) | ~1–2 h → fits one session; 3 seeds (63 runs) ~3–6 h |
| GPU memory | < 4 GB (YOLOv8n, batch 16, 640 px) |
| Disk in `/kaggle/working` | < 1 GB (images hard-linked once; ~13 MB weights/run ×2 copies) |
| Weekly Kaggle GPU quota | full design ≈ a few % of the ~30 h/week quota |

## Known limitations
- Small held-out test set (38 images, 1–5 instances of rare classes): see *Statistical limitations*.
- `deterministic=True` reduces but does not eliminate GPU nondeterminism.
- Pinned `ultralytics==8.3.40`; newer torch requires `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (set in the notebook,
  official weights only). If Kaggle's torch is incompatible, change `ULTRALYTICS_SPEC` deliberately – the
  version is recorded in every run.
- The notebook was dry-run end to end locally with stubbed Ultralytics/torch (two sessions, pilot → full);
  real GPU training has not yet been executed.
