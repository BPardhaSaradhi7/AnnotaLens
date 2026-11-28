# AnnotaLens architecture

## Data flow

```
COCO JSON / synthetic generator
        │  ingestion.coco_loader (+ dataset_validator)        data.synthetic (SIMULATED)
        ▼
AnnotationStore  (data.schemas)  ── images, annotations (one row per box, valid flag), annotators, provenance
        │
        ▼  metrics.agreement.compare_all  ← data.matching (class-agnostic Hungarian, IoU ≥ τ_match)
OBJECT TABLE  (one row per matched / missing / extra object, per comparison pair)
        │
        ├─ metrics.localization / classification / agreement.summarize   → O2 tables
        ├─ diagnostics.disagreement        → typed, explained findings (§3.2)
        ├─ diagnostics.annotator_profiles  → descriptive profiles (§3.1)
        ├─ diagnostics.class_ambiguity     → confused pairs + recommendations (O4)
        ├─ diagnostics.review_priority     → ranked review queue (§3.3)
        └─ drift.temporal_analysis + drift.difficulty_analysis → O3
        ▼
pipeline.run_analysis → AnalysisResult ──► reporting (report, Markdown, ZIP) ──► dashboard pages

O5 (separate): experiment_config.build_variants (train/val/test split, held-out test_clean) → runner.execute_plan(train_fn from Kaggle
              notebook, YOLOv8n) → runs/*/results_summary.json → runner.consolidate → dashboard Results
              experiments.noise_audit measures noisy variants with the O2 engine (CPU).
```

## Key definitions
| Concept | Definition (module) |
|---|---|
| Box convention | COCO `[x,y,w,h]`, absolute px (`data/schemas.py`) |
| Match | One-to-one, class-agnostic, maximise ΣIoU over pairs with IoU ≥ τ_match (default 0.5) (`data/matching.py`) |
| Match margin | chosen IoU − best competing IoU in same row/col (1.0 if no competitor ≥ τ) |
| Compared images | images assigned to *both* annotators (`assigned_images` metadata, else images with boxes) |
| missing / extra | reference object unmatched / candidate object unmatched |
| detection_agreement | 2·matched / (n_ref + n_cand) |
| localization finding | matched IoU < τ_loc (default 0.75) |
| Box size tendency | median ln(area_cand / area_ref) |
| Review priority | Σ wₖcₖ / Σ wₖ, six components ∈ [0,1] (`diagnostics/review_priority.py`) |
| Drift tests | first vs last period: Mann-Whitney U (IoU, size), Fisher exact (rates), Spearman trend; Holm-adjusted |
| Difficulty adjustment | direct standardisation over size × crowding strata (fallback size-only / crowding-only if overlap < 50%), seeded bootstrap 95% CI |

## Modules
| Path | Responsibility |
|---|---|
| `config.py` | paths, `AnalysisConfig`, `PriorityWeights` |
| `utils.py` | `safe_div`, NaN helpers |
| `data/schemas.py` | `SourceType`, Pydantic records, `AnnotationStore` |
| `data/matching.py` | Hungarian matching |
| `data/preprocessing.py` | box clip/scale/shift/jitter/random primitives |
| `data/synthetic.py` | synthetic reference + `SimulatedProfile` annotators with stage drift |
| `ingestion/coco_loader.py` | COCO ↔ store, merge stores |
| `ingestion/dataset_validator.py` | non-destructive validation issues |
| `ingestion/dataset_manifest.py` | manifests, checksums, COCO licence note |
| `ingestion/acquisition.py` | resumable downloads, zip/image verification, subset selection |
| `metrics/*` | IoU, agreement summaries, localization, classification |
| `diagnostics/*` | findings, profiles, ambiguity, review priority |
| `drift/*` | periods, early/late tests, difficulty-aware adjustment, OpenCV edge density |
| `experiments/noise_generator.py` | seeded, nested noise; COCO → YOLO labels |
| `experiments/experiment_config.py` | `ExperimentConfig`, three-way stratified split, run selection, variant + held-out `test_clean` materialisation, integrity assertions |
| `experiments/runner.py` | resumable/failure-tolerant run loop (Ultralytics injected), session import, consolidation |
| `experiments/result_comparison.py` | results import contract, baseline comparison with direction labels |
| `experiments/noise_audit.py` | CPU audit of noise via the O2 engine |
| `ingestion/image_resolver.py`, `visualization.py` | image-ID → file resolution; box rendering with per-axis scaling |
| `reporting/*` | structured diagnostic report, Markdown, ZIP export |
| `pipeline.py` | orchestration → `AnalysisResult` |
| `dashboard/components.py`, `dashboard/pages/*` | Streamlit UI only |
| `app.py` | Streamlit entry with `st.navigation` |
| `scripts/` | dataset preparation, synthetic generation, notebook builder, Kaggle packaging |
| `docs/EXPERIMENT_O5.md` | O5 design, Kaggle procedure, outputs, estimates |
