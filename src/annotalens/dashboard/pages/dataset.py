"""Dataset Management: load / generate data, inspect provenance and validation, configure analysis."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from annotalens.config import AnalysisConfig, PriorityWeights, PROCESSED_DIR, SYNTHETIC_DIR
from annotalens.dashboard import components as ui
from annotalens.data.schemas import SourceType
from annotalens.data.synthetic import generate_synthetic_store, simulate_on_store
from annotalens.ingestion.coco_loader import load_coco, merge_stores, store_from_coco, store_to_coco
from annotalens.ingestion.dataset_manifest import build_manifest
from annotalens.ingestion.dataset_validator import issues_to_frame


def _load_sources() -> None:
    tab_syn, tab_up, tab_local = st.tabs(["Generate simulated data", "Upload COCO JSON", "Local data folder"])
    with tab_syn:
        st.caption("Creates a fully **SIMULATED** dataset with a synthetic reference and three controlled "
                   "simulated annotators (accurate / systematic expansion / class confusion + omissions) with "
                   "progressive drift. Use it to validate the methods, not to describe real annotators.")
        c1, c2, c3 = st.columns(3)
        n = c1.number_input("Images", 10, 1000, 80, step=10)
        stages = c2.number_input("Chronological stages", 2, 10, 4)
        seed = c3.number_input("Random seed", 0, 10_000, 42)
        if st.button("Generate", type="primary"):
            ui.set_store(generate_synthetic_store(n_images=int(n), n_stages=int(stages), seed=int(seed)))
            st.rerun()
    with tab_up:
        st.caption("Upload one file per annotator, or a single AnnotaLens multi-annotator file. Plain COCO files "
                   "carry no annotator identity, so assign one per file. Nothing is invented: timestamps are used "
                   "only if present.")
        files = st.file_uploader("COCO JSON files", type="json", accept_multiple_files=True)
        specs = []
        for i, f in enumerate(files or []):
            c1, c2 = st.columns(2)
            aid = c1.text_input(f"Annotator id for {f.name}", value=Path(f.name).stem, key=f"aid_{i}")
            src = c2.selectbox(f"Provenance of {f.name}", [s.value for s in SourceType], key=f"src_{i}",
                               format_func=lambda v: SourceType(v).label)
            specs.append((f, aid, SourceType(src)))
        add_sim = st.checkbox("Add simulated annotators on top of the first file (treated as reference)")
        if files and st.button("Load uploaded files", type="primary"):
            try:
                stores = [store_from_coco(json.load(f), dataset_name=Path(f.name).stem, default_annotator=aid,
                                          default_source_type=src, source=f.name) for f, aid, src in specs]
                store = stores[0] if len(stores) == 1 else merge_stores(stores, "uploaded")
                if add_sim:
                    store = simulate_on_store(store, specs[0][1])
                ui.set_store(store)
                st.rerun()
            except (ValueError, KeyError) as exc:
                st.error(f"Could not load: {exc}")
    with tab_local:
        found = sorted(list(SYNTHETIC_DIR.glob("*.json")) + list(PROCESSED_DIR.rglob("*.json")))
        if not found:
            st.info("No JSON files in data/synthetic or data/processed. Use scripts/generate_synthetic_data.py or "
                    "scripts/prepare_dataset.py.")
        else:
            choice = st.selectbox("File", found, format_func=lambda p: str(p.relative_to(p.parents[2])))
            is_coco_ref = "coco" in choice.name.lower()
            add_sim = st.checkbox("Add simulated annotators (file treated as reference)", value=is_coco_ref)
            if st.button("Load file", type="primary"):
                try:
                    img_root = choice.parent / "images"
                    store = load_coco(choice, default_annotator="coco_reference",
                                      image_root=img_root if img_root.exists() else None)
                    if add_sim:
                        store = simulate_on_store(store, store.annotator_ids[0])
                    ui.set_store(store)
                    st.rerun()
                except (ValueError, KeyError, FileNotFoundError) as exc:
                    st.error(f"Could not load: {exc}")


def _settings() -> None:
    store = ui.get_store()
    cfg: AnalysisConfig = st.session_state["config"]
    with st.expander("Analysis settings", expanded=False):
        c1, c2, c3 = st.columns(3)
        modes = ["reference", "pairwise"]
        mode = c1.radio("Comparison mode", modes, index=modes.index(st.session_state.get("mode") or "pairwise"),
                        help="reference: every annotator vs one reference; pairwise: all annotator pairs.")
        ref = None
        if mode == "reference":
            ids = store.annotator_ids
            cur = st.session_state.get("reference")
            ref = c1.selectbox("Reference annotator", ids, index=ids.index(cur) if cur in ids else 0)
        m_thr = c2.slider("Match IoU threshold", 0.1, 0.9, cfg.match_iou_threshold, 0.05)
        l_thr = c2.slider("Localization disagreement below IoU", m_thr, 0.95,
                          max(cfg.localization_iou_threshold, m_thr), 0.05)
        margin = c2.slider("Ambiguous-match margin", 0.0, 0.5, cfg.ambiguity_margin, 0.05)
        min_obs = c3.number_input("Min observations for statistics", 5, 500, cfg.min_observations)
        alpha = c3.number_input("Significance level α", 0.001, 0.2, cfg.significance_level, format="%.3f")
        periods = c3.number_input("Periods (if no stage labels)", 2, 12, cfg.n_periods)
        if st.button("Apply and re-run analysis"):
            st.session_state["config"] = AnalysisConfig(
                match_iou_threshold=m_thr, localization_iou_threshold=l_thr, ambiguity_margin=margin,
                min_observations=int(min_obs), significance_level=float(alpha), n_periods=int(periods),
                min_confusion_count=cfg.min_confusion_count,
                priority_weights=PriorityWeights(**cfg.priority_weights.model_dump()))
            st.session_state["mode"], st.session_state["reference"] = mode, ref
            ui.analyse()
            st.rerun()


def render() -> None:
    ui.init_page()
    st.title("Dataset Management")
    _load_sources()
    store = ui.get_store()
    if store is None:
        return
    st.divider()
    ui.provenance_banner(store)
    s = store.summary()
    ui.metric_row([("Images", str(s["images"]), None), ("Annotations", str(s["annotations"]), None),
                   ("Invalid (kept, excluded)", str(s["invalid_annotations"]), "Flagged by validation"),
                   ("Annotators", str(s["annotators"]), None), ("Categories", str(s["categories"]), None),
                   ("Timestamps", "yes" if s["has_timestamps"] else "no", None)])
    _settings()
    res = ui.get_result()
    if res is not None:
        st.caption(f"Current analysis: **{res.mode}** mode"
                   + (f", reference = **{res.reference_annotator}**" if res.reference_annotator else "")
                   + f", match IoU ≥ {res.config.match_iou_threshold}.")

    t1, t2, t3, t4 = st.tabs(["Annotators", "Validation findings", "Annotations", "Manifest & export"])
    with t1:
        rows = []
        for a in store.annotator_ids:
            rec = store.annotators.get(a)
            meta = rec.profile_metadata if rec else {}
            rows.append({"annotator": a, "provenance": rec.annotator_type.label if rec else "unknown",
                         "annotations": int((store.annotations.annotator_id == a).sum()),
                         "images_assigned": len(store.image_ids_for(a)),
                         "description": (meta.get("profile") or {}).get("description", meta.get("role", ""))})
        ui.table(__import__("pandas").DataFrame(rows))
    with t2:
        issues = issues_to_frame(store.validation_issues)
        if issues.empty:
            st.success("No validation issues found.")
        else:
            st.caption("Invalid records are retained and marked; they are excluded from matching.")
            ui.table(ui.filter_frame(issues, ["severity", "record_type", "field"], "val"), height=360)
            ui.download_csv(issues, "validation_issues")
    with t3:
        ann = store.annotations
        ui.table(ui.filter_frame(ann, ["annotator_id", "category_name", "valid"], "ann").head(2000), height=380)
        st.caption("Showing up to 2,000 rows.")
    with t4:
        manifest = build_manifest(store)
        st.json(manifest, expanded=False)
        c1, c2 = st.columns(2)
        c1.download_button("Download manifest (JSON)", json.dumps(manifest, indent=2, default=str),
                           file_name=f"{store.info.dataset_id}.manifest.json")
        c2.download_button("Download dataset (AnnotaLens COCO JSON)",
                           json.dumps(store_to_coco(store), default=str), file_name=f"{store.info.dataset_id}.json")
