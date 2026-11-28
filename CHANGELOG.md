# Changelog

## 0.2.1 – 2026-11-29 · O5 research-integrity audit: three-way split
- Finding: the evaluation set (`eval_clean`) was identical to the training-time validation set.
- Seeded class-aware iterative-stratification split train/val/test (0.60/0.15/0.25 → 90/22/38 images);
  test held out from training, monitoring and selection; noise on training labels only.
- Assertions: pairwise-disjoint splits covering all images, noise restricted to training annotations,
  identical val/test labels across variants; `check_training_yaml` before every run.
- Manifest: per-split image IDs, counts, class counts, annotation/label hashes, roles, missing classes.
- Results: primary metrics from the test set (`metrics_split="test"`); training-log validation metrics as
  separate `val_*`; comparison never mixes splits; import also checks the test-label hash.
- Notebook, docs (incl. statistical limitations) and Results-page caption/warning updated; 10 new tests (108 total).

## 0.2.0 – 2026-11-29 · O5 GPU experiment preparation
- Methodology fixes: last-epoch weights as primary metrics (best.pt was selected on the evaluation set);
  single shared clean evaluation dataset; asserted train/val disjointness, byte-identical validation labels
  and untouched clean source; nested seeded noise across rates; explicit `patience = epochs`.
- `ExperimentConfig`: strict JSON loading, validation, config hash (selection-only fields excluded),
  pilot/full/explicit run selection, repeated training seeds, `eval_weights`.
- New `experiments/runner.py`: resumable, failure-tolerant execution with time budget, import of previous
  Kaggle sessions (config + label hashes checked), consolidation (`runs_index.csv`, `comparison.csv`,
  `experiment_status.json`).
- `result_comparison`: completed runs only, duration/best/final epoch, improvement/degradation labels.
- Notebook rebuilt (no project pip install, GPU check, dataset discovery, hard-linked images, ASCII output);
  `scripts/package_for_kaggle.py` builds verified Kaggle dataset ZIPs; `docs/EXPERIMENT_O5.md`.
- Dashboard: results re-upload replaces the previous upload; experiment status caption.
- 18 new tests (98 total).

## 0.1.1 – 2026-11-29
- Fix: image-ID → file resolution for every load route; absolute paths; merge keeps resolved paths.
- Image viewer: per-axis box scaling, explicit missing/unreadable-image warning with marked placeholder.
- 11 new tests (lookup, missing images, coordinate scaling); 80 total.

## 0.1.0 – 2026-11-29
- M1: project foundation (venv, pinned dependencies, src layout, docs).
- M2: canonical schemas, IoU, class-agnostic Hungarian matching, object table, localization /
  classification / missing / extra metrics, explainable disagreement decomposition.
- M3: annotator profiles (size-standardised omission), class ambiguity, transparent review priority,
  temporal drift tests (Holm), difficulty-adjusted changes (overlap-aware strata, bootstrap CI), reports.
- M4: COCO loader/validator/merge, manifests, acquisition utilities + opt-in COCO subset script,
  synthetic annotators with controlled drift, noise generator, YOLO variant export.
- M5: Streamlit dashboard with 10 sections connected to the analysis pipeline.
- M6: Kaggle/Colab notebook for clean-vs-noisy YOLO experiments; result comparison; local noise audit.
- 69 automated tests (unit, integration, headless dashboard).
