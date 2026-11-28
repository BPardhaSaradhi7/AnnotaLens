"""Model Impact Experiments (O5): configure, audit noise, and compare real GPU results."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from annotalens.config import EXPERIMENTS_DIR
from annotalens.dashboard import components as ui
from annotalens.experiments.experiment_config import ExperimentConfig
from annotalens.experiments.noise_audit import audit_noise
from annotalens.experiments.noise_generator import NOISE_TYPES, NoiseSpec
from annotalens.experiments.result_comparison import METRICS, compare_to_baseline, load_results


def render() -> None:
    ui.init_page()
    st.title("Model Impact Experiments")
    st.caption("Controlled annotation noise → YOLO training on Kaggle/Colab GPU → comparison with the clean baseline. "
               "No training runs locally and no model results are shown unless real result files are provided.")
    t1, t2, t3 = st.tabs(["1 · Configure", "2 · Noise audit (local)", "3 · Results"])
    with t1:
        c1, c2 = st.columns(2)
        types = c1.multiselect("Noise types", NOISE_TYPES, default=list(NOISE_TYPES))
        rates = c1.multiselect("Noise rates", [0.05, 0.10, 0.20, 0.30, 0.40, 0.50], default=[0.05, 0.10, 0.20, 0.30])
        model = c2.selectbox("Model", ["yolov8n.pt", "yolo11n.pt", "yolov8s.pt"])
        epochs = c2.number_input("Epochs", 1, 300, 30)
        imgsz = c2.select_slider("Image size", [320, 416, 512, 640], 640)
        seed = c2.number_input("Seed", 0, 10_000, 42)
        cfg = ExperimentConfig(model=model, epochs=int(epochs), imgsz=int(imgsz), seed=int(seed),
                               noise_types=types, noise_rates=sorted(rates))
        st.write(f"**{len(cfg.variants())} variants** (clean + {len(types)} types × {len(rates)} rates). "
                 f"Validation labels stay clean for every variant.")
        st.download_button("Download experiment_config.json", json.dumps(cfg.to_dict(), indent=2),
                           file_name="experiment_config.json")
        st.markdown("Run `notebooks/kaggle/annotalens_noise_experiment.ipynb` on a GPU runtime with this file.")
    with t2:
        store = ui.get_store()
        res = ui.get_result()
        if store is None:
            st.info("Load a dataset first.")
        else:
            ref = res.reference_annotator if res and res.reference_annotator else store.annotator_ids[0]
            ref = st.selectbox("Clean source annotations", store.annotator_ids, index=store.annotator_ids.index(ref))
            a_types = st.multiselect("Types", NOISE_TYPES, default=list(NOISE_TYPES), key="aud_t")
            a_rates = st.multiselect("Rates", [0.05, 0.10, 0.20, 0.30], default=[0.05, 0.10, 0.20, 0.30], key="aud_r")
            if st.button("Run noise audit"):
                specs = [NoiseSpec(t, r) for t in a_types for r in sorted(a_rates)]
                st.session_state["audit"] = audit_noise(store, ref, specs, res.config if res else None)
            audit = st.session_state.get("audit")
            if audit is not None and not audit.empty:
                metric = st.radio("Agreement metric", ["detection_agreement", "mean_iou", "class_agreement",
                                                      "missing_rate", "extra_rate"], horizontal=True)
                fig = px.line(audit, x="rate", y=metric, color="noise_type", markers=True)
                fig.update_traces(line_width=2, marker_size=9)
                fig.update_layout(height=360, legend_title=None, xaxis_tickformat=".0%")
                st.plotly_chart(fig, use_container_width=True)
                ui.table(audit)
                st.caption("Each variant is measured against its clean source with the consistency engine – "
                           "this checks the injected noise, it is not a model result.")
    with t3:
        st.markdown("Upload a ZIP of the notebook's `results/` folder (containing `*/results_summary.json` or "
                    "Ultralytics `results.csv`), or place it under `experiments/results/`.")
        up = st.file_uploader("Results ZIP", type="zip")
        root = EXPERIMENTS_DIR / "results"
        if up is not None:
            root = EXPERIMENTS_DIR / "uploaded_results"
            if st.session_state.get("_res_upload_id") != up.file_id:
                # A new upload replaces the previous one – never merge results from different ZIPs.
                shutil.rmtree(root, ignore_errors=True)
                root.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(io.BytesIO(up.getvalue())) as zf:
                    for m in zf.namelist():
                        if m.endswith((".json", ".csv")) and ".." not in m and not m.startswith("/"):
                            (root / m).parent.mkdir(parents=True, exist_ok=True)
                            (root / m).write_bytes(zf.read(m))
                st.session_state["_res_upload_id"] = up.file_id
        status_file = next(iter(sorted(root.rglob("experiment_status.json"))), None) if root.exists() else None
        if status_file:
            stt = json.loads(status_file.read_text(encoding="utf-8"))
            st.caption(f"Experiment status: {stt.get('status_counts')} of {stt.get('design_runs')} designed runs · "
                       f"config {stt.get('config_hash')} · {stt.get('nature', '')}")
        results = load_results(root)
        if results.empty:
            st.info("No experiment results found yet. Results appear here only after real GPU runs.")
            return
        cmp = compare_to_baseline(results)
        if cmp.empty:
            st.warning("Results found but no 'clean' baseline run; cannot compute changes.")
            ui.table(results)
            return
        split = set(cmp["metrics_split"]) if "metrics_split" in cmp else {"unspecified"}
        if split == {"test"}:
            st.caption("Primary metrics: **held-out clean test set** (never used for training or model selection). "
                       "`val_*` columns are training-time validation metrics, shown for monitoring only.")
        else:
            st.warning(f"Primary metrics come from: {', '.join(sorted(map(str, split)))} – not a held-out test set. "
                       "Treat these results as preliminary.")
        metric = st.radio("Metric", METRICS, horizontal=True, index=2)
        noisy = cmp[cmp.variant != "clean"]
        fig = px.line(noisy, x="rate", y=metric, color="noise_type", markers=True)
        base = cmp[cmp.variant == "clean"][metric].iloc[0]
        fig.add_hline(base, line_dash="dot", line_color="#666", annotation_text="clean baseline")
        fig.update_layout(height=380, legend_title=None, xaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
        ui.table(cmp)
        ui.download_csv(cmp, "model_impact_comparison")
