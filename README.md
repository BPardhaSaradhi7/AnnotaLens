# AnnotaLens

**Annotation Consistency Measurement for Computer Vision Datasets** – an explainable framework to measure,
diagnose and prioritise inconsistencies in object-detection annotations, and to study how controlled
annotation noise affects detector performance.

## Quick start (Windows, CPU)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest                 # run the test suite
.venv\Scripts\streamlit run app.py             # open http://localhost:8501
```

In the app, open **Dataset Management → Generate simulated data** (or upload COCO JSON files).

## What it does
| Objective | Capability |
|---|---|
| O1 Provenance | COCO import, non-destructive validation, provenance labels, manifests with checksums |
| O2 Consistency | class-agnostic Hungarian matching; IoU, class agreement, missing/extra objects per pair, image, class, annotator |
| O3 Drift | per-period metrics, early-vs-late tests with Holm correction, difficulty-adjusted changes with bootstrap CIs |
| O4 Ambiguity | confusion matrices, confused class pairs, repeated ambiguous images, guideline-review suggestions |
| Profiles / diagnostics | descriptive annotator profiles, typed explained findings, transparent review-priority queue, reports |
| O5 Model impact | controlled noise (displacement, scale, class flip, omission, insertion), YOLO variant export, Kaggle notebook, result comparison |

## Data
* `python scripts/generate_synthetic_data.py --images 60 --seed 42` – reproducible SIMULATED dataset.
* `python scripts/prepare_dataset.py --check` then, explicitly, `--download-annotations`, `--select 150`,
  `--download-images` – small COCO val2017 subset from the official source.

**Provenance labels.** Every annotation is one of: original public reference data, genuine independent
human annotation, simulated annotation, experimentally corrupted annotation. Simulated annotators are
controlled test cases for the methods and say nothing about real human behaviour.

## GPU experiments
`notebooks/kaggle/annotalens_noise_experiment.ipynb` (regenerate with `scripts/build_kaggle_notebook.py`)
runs on Kaggle/Colab GPU. Upload its `annotalens_results.zip` on the **Model Impact Experiments** page.

## Licensing and attribution
COCO annotations © COCO Consortium, CC BY 4.0; images are subject to Flickr terms and their individual
licences listed in the annotation file. Cite: T.-Y. Lin et al., *Microsoft COCO: Common Objects in Context*,
ECCV 2014. Ultralytics YOLO is AGPL-3.0 (used only in the optional GPU notebook).

See `ARCHITECTURE.md` for design and metric definitions, `PROJECT_STATUS.md` for current status.
