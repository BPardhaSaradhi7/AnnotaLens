# PROJECT_STATUS

_Last updated: 2026-11-29 (end of initial development session)_

## Milestones
| # | Milestone | Status |
|---|---|---|
| 1 | Foundation (venv, deps, structure, docs) | ✅ done |
| 2 | Core engine (schemas, IoU, Hungarian matching, O2 metrics, disagreement decomposition) | ✅ done, tested |
| 3 | Research diagnostics (profiles, drift, difficulty, ambiguity, priority, reports) | ✅ done, tested |
| 4 | Dataset pipeline (loader, validator, manifests, acquisition, synthetic, noise) | ✅ done; COCO val2017 subset (150 images) downloaded |
| 5 | Streamlit dashboard (10 sections) | ✅ all pages render headlessly; server launch verified (HTTP 200) |
| 6 | Kaggle GPU experiment (O5) | ✅ Kaggle-ready: packaged datasets, resumable notebook, dry-run end to end (2 sessions) with stubbed Ultralytics; **no GPU run yet** |
| 7 | Integration & delivery | 🟡 local integration done; no git commit yet; no deployment |

## Test results
`.venv\Scripts\python -m pytest` → **108 passed** (≈68 s): IoU, matching, agreement, diagnostics,
drift (incl. difficulty-confound case), noise generator/variants/results, ingestion/validation,
end-to-end integration, every dashboard page via Streamlit AppTest, image resolution, and the O5
pipeline (config, variants, split/clean-validation integrity, determinism, nesting, runner/resume/failures,
aggregation, Results-page import, three-way split isolation, label integrity, test-set isolation).

## Verified behaviour on simulated data (seed 42, 120 images)
The pipeline recovers the injected ground truth: annotator_B box expansion (area ratio ≈1.39) with a
significant IoU decline over time; annotator_C's rising class confusion and omissions (significant, persisting
after difficulty adjustment); annotator_A's raw omission rise is shown to be indistinguishable from the
difficulty mix (A processes images easy→hard by design). These are method-validation results on SIMULATED data.

## Fixes
- 2026-11-29: Image viewer showed a blank canvas for downloaded COCO images (e.g. 33109) when data came in via
  the upload tab, the synthetic `--reference` script or a merge: `file_path` was only set if a loader got
  `image_root`. Now `ingestion/image_resolver.py` maps image_id → file_name → file (manifest `image_root`,
  `data/processed/*/images`) on every load; paths are absolute; merges keep the row with a path;
  `visualization.py` scales boxes per axis and shows a marked placeholder + warning for missing files.

- 2026-11-29 (O5 review): primary metrics were from best.pt selected on the evaluation set (biased) →
  now last-epoch weights on one shared clean `eval_clean` set; notebook no longer `pip install -e`s the
  project (would replace Kaggle's numpy/torch stack); resume works across sessions via previous outputs
  (config + label hashes checked); failures recorded, not fatal; noise nested across rates; duration,
  best/final epoch, status, weights SHA recorded; dashboard re-upload replaces rather than merges.

- 2026-11-29 (O5 integrity audit): the evaluation set `eval_clean` was the training-time validation set
  (no independent test set). Now a seeded, class-aware three-way split (90/22/38 images): val = training
  monitoring only, test = held out, primary metrics from test, `val_*` kept separately; isolation enforced
  by assertions and a pre-training config check; manifest records per-split IDs and hashes.

## Known issues / limitations
- Matching threshold 0.5: large displacements turn into missing+extra pairs rather than low-IoU matches (by design; documented).
- Bootstrap CIs resample objects, not images (objects within an image are correlated → CIs somewhat narrow).
- Pairwise mode with >2 annotators uses the alphabetically first annotator as "reference" per pair; no consensus/ensemble reference yet.
- Image complexity (OpenCV edge density) is computed only when image files exist; not yet used as a stratum.
- No literature review yet – do not claim novelty.
- O5: held-out test set is small (38 images; 1 motorcycle, 2 bus instances) – high variance, no significance
  testing, evaluation-sampling variance not estimated; one training seed by default (use ≥3).
- O5: compatibility of pinned ultralytics==8.3.40 with Kaggle's current torch is unverified until the first run.

## Next steps (priority order)
1. Commit the O5 changes. Then `python scripts/package_for_kaggle.py` and upload the two ZIPs in
   `dist/kaggle/` as Kaggle datasets (see `docs/EXPERIMENT_O5.md`).
2. Kaggle: `QUICK_SMOKE_TEST=True` once, then the pilot (`RUN_MODE="pilot"`); upload results to the dashboard.
3. Check the pilot's `train_seconds`, then `RUN_MODE="full"` (resume via previous output), then `TRAIN_SEEDS=[42,43,44]`.
4. Add image-level bootstrap and a consensus reference for pairwise mode; edge density as a difficulty stratum.
5. Deploy to Streamlit Community Cloud.
