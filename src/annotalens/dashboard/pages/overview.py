"""Overview dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from annotalens.dashboard import components as ui


def render() -> None:
    ui.init_page()
    st.title("AnnotaLens")
    st.caption("Annotation consistency measurement for object-detection datasets")
    store, res = ui.require_result()
    o = res.overall
    ui.metric_row([
        ("Images compared", str(res.objects.image_id.nunique()), None),
        ("Comparison pairs", str(res.by_pair.shape[0]), f"{res.mode} mode"),
        ("Mean matched IoU", ui.fmt(o.get("mean_iou")), "Mean IoU over class-agnostic Hungarian matches"),
        ("Class agreement", ui.fmt(o.get("class_agreement"), pct=True), "Matched pairs with identical labels"),
        ("Missing rate", ui.fmt(o.get("missing_rate"), pct=True), "Missing / reference objects"),
        ("Extra rate", ui.fmt(o.get("extra_rate"), pct=True), "Extra / candidate objects"),
    ])
    for n in res.notes:
        st.caption(f"ℹ {n}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Disagreement findings by type")
        f = res.findings
        if f.empty:
            st.success("No disagreements found.")
        else:
            counts = f.groupby(["pair", "disagreement_type"]).size().reset_index(name="count")
            fig = px.bar(counts, x="pair", y="count", color="disagreement_type",
                         color_discrete_map=ui.TYPE_COLORS, barmode="group")
            fig.update_layout(height=340, xaxis_title=None, legend_title=None)
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Agreement per comparison pair")
        bp = res.by_pair.melt(id_vars="pair", value_vars=["mean_iou", "class_agreement", "detection_agreement"],
                              var_name="metric", value_name="value")
        fig = px.bar(bp, x="pair", y="value", color="metric", barmode="group", range_y=[0, 1])
        fig.update_layout(height=340, xaxis_title=None, legend_title=None)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns([3, 2])
    with c3:
        st.subheader("Top images for human review")
        ui.table(res.review_queue.head(8)[["rank", "image_id", "priority", "reason"]])
    with c4:
        st.subheader("Potentially ambiguous class pairs")
        amb = res.ambiguity
        if amb.empty:
            st.write("No class confusions observed.")
        else:
            ui.table(amb[["class_a", "class_b", "count", "confusion_pct", "ambiguous"]])
    if res.temporal_available and not res.drift_tests.empty:
        sig = res.drift_tests[res.drift_tests.significant]
        st.subheader("Statistically significant temporal changes")
        if sig.empty:
            st.write("None after Holm correction.")
        else:
            for s in sig.statement:
                st.markdown(f"- {s}")
