# Changelog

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
