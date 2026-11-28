# CLAUDE.md – AnnotaLens permanent instructions

AnnotaLens is a research prototype for measuring annotation consistency in object-detection datasets
(COCO-format). Read `ARCHITECTURE.md` for structure and `PROJECT_STATUS.md` for current state.

## Environment
- Windows laptop, CPU only. Python 3.12 venv at `.venv` (`.venv\Scripts\python`).
- Package is installed editable (`pip install -e . --no-deps`); code lives in `src/annotalens`.
- Tests: `.venv\Scripts\python -m pytest`. App: `.venv\Scripts\streamlit run app.py`.
- GPU work (YOLO training) only on Kaggle/Colab via `notebooks/kaggle/`. Never install ultralytics/torch locally.
- When printing non-ASCII from scripts on Windows, set `PYTHONIOENCODING=utf-8`.

## Research-integrity rules (non-negotiable)
- Every record carries a `source_type`: original_reference | human_independent | simulated | corrupted.
- Never present simulated behaviour as genuine human behaviour; UI and reports must label it.
- Never invent timestamps, annotator IDs or history for real datasets.
- Never fabricate model results; result views read only real result files.
- Never modify original dataset files; write derived data elsewhere.
- No claims of novelty without a literature review. Drift findings are "observed changes", not causes.
- Don't label annotators good/bad; profiles are descriptive with sample sizes.

## Coding conventions
- Boxes: COCO `[x, y, w, h]` absolute pixels everywhere; conversions in `metrics/iou.py`.
- All thresholds/weights in `config.AnalysisConfig`; no magic numbers in modules or UI.
- Every metric derives from the single object table (`metrics/agreement.compare_pair`).
- Undefined ratios are NaN (via `utils.safe_div`), never silently 0; scores state what was unmeasurable.
- Business logic stays out of `dashboard/`; pages only call library functions and render.
- `pathlib` + paths from `config.py`; no absolute paths. Fixed seeds for all randomness.
- Invalid records are flagged (`valid=False`, `validation_note`), never silently dropped.
- Add a unit test for every new calculation; keep `tests/test_dashboard.py` passing for every page.
- Update `PROJECT_STATUS.md` and `CHANGELOG.md` at milestone boundaries.
- Do not start large downloads automatically (`scripts/prepare_dataset.py` is opt-in per step).
