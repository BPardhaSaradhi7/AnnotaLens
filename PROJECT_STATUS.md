# PROJECT_STATUS

_Last updated: 2026-11-29 (end of initial development session)_

## Milestones
| # | Milestone | Status |
|---|---|---|
| 1 | Foundation (venv, deps, structure, docs) | ✅ done |
| 2 | Core engine (schemas, IoU, Hungarian matching, O2 metrics, disagreement decomposition) | ✅ done, tested |
| 3 | Research diagnostics (profiles, drift, difficulty, ambiguity, priority, reports) | ✅ done, tested |
| 4 | Dataset pipeline (loader, validator, manifests, acquisition, synthetic, noise) | ✅ code done, tested on fixtures; **COCO subset not yet downloaded** |
| 5 | Streamlit dashboard (10 sections) | ✅ all pages render headlessly; server launch verified (HTTP 200) |
| 6 | Kaggle/Colab notebook | ✅ prepared, syntax-checked; **not executed on GPU** |
| 7 | Integration & delivery | 🟡 local integration done; no git commit yet; no deployment |

## Test results
`.venv\Scripts\python -m pytest` → **69 passed** (≈21 s): IoU, matching, agreement, diagnostics,
drift (incl. difficulty-confound case), noise generator/variants/results, ingestion/validation,
end-to-end integration, and every dashboard page via Streamlit AppTest.

## Verified behaviour on simulated data (seed 42, 120 images)
The pipeline recovers the injected ground truth: annotator_B box expansion (area ratio ≈1.39) with a
significant IoU decline over time; annotator_C's rising class confusion and omissions (significant, persisting
after difficulty adjustment); annotator_A's raw omission rise is shown to be indistinguishable from the
difficulty mix (A processes images easy→hard by design). These are method-validation results on SIMULATED data.

## Known issues / limitations
- Matching threshold 0.5: large displacements turn into missing+extra pairs rather than low-IoU matches (by design; documented).
- Bootstrap CIs resample objects, not images (objects within an image are correlated → CIs somewhat narrow).
- Pairwise mode with >2 annotators uses the alphabetically first annotator as "reference" per pair; no consensus/ensemble reference yet.
- Image complexity (OpenCV edge density) is computed only when image files exist; not yet used as a stratum.
- No literature review yet – do not claim novelty.
- Ultralytics symlink behaviour avoided by copying images per variant in the notebook (≈0.5 GB on Kaggle).

## Next steps (priority order)
1. `git add` + first commit (user to approve); create GitHub remote so the notebook can clone it.
2. Download COCO subset: `python scripts/prepare_dataset.py --download-annotations` (~253 MB), `--select 150`, `--download-images`; load it in the dashboard with "Add simulated annotators".
3. Run the Kaggle notebook with `QUICK_TEST=True`, then full grid; upload results ZIP to the dashboard.
4. Add image-level bootstrap and a consensus reference (e.g. majority/WBF-style) for pairwise mode.
5. Use edge density as an additional difficulty stratum; add Krippendorff-style agreement for comparison with literature.
6. Deploy to Streamlit Community Cloud (requirements.txt already includes `-e .`).
