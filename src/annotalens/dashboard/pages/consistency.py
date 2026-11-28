"""Annotation Consistency: pairwise, image, class and localization agreement."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from annotalens.dashboard import components as ui


def render() -> None:
    ui.init_page()
    st.title("Annotation Consistency")
    store, res = ui.require_result()
    st.caption(f"Objects matched class-agnostically with the Hungarian algorithm at IoU ≥ "
               f"{res.config.match_iou_threshold}; only images both annotators worked on are compared.")
    t1, t2, t3, t4, t5 = st.tabs(["Pairwise", "Per image", "Per class", "Localization", "Image viewer"])
    with t1:
        ui.table(res.by_pair)
        ui.download_csv(res.by_pair, "pairwise_agreement")
        st.markdown("**Per-annotator view** (pooling every comparison the annotator took part in)")
        ui.table(res.by_annotator)
    with t2:
        bi = res.by_image.sort_values("detection_agreement")
        ui.table(bi, height=420)
        ui.download_csv(bi, "image_agreement")
    with t3:
        bc = res.by_category.rename(columns={"ref_category": "category"})
        ui.table(bc)
        fig = px.bar(bc, x="category", y=["mean_iou", "class_agreement", "missing_rate"], barmode="group")
        fig.update_layout(height=340, legend_title=None, xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
    with t4:
        ui.table(res.localization_by_pair)
        m = res.objects[res.objects.status == "matched"]
        colors = ui.annotator_colors(store)
        c1, c2 = st.columns(2)
        fig = px.histogram(m, x="iou", color="cand_annotator", nbins=40, barmode="overlay", opacity=0.6,
                           color_discrete_map=colors, title="IoU of matched pairs")
        fig.add_vline(res.config.localization_iou_threshold, line_dash="dot", line_color="#666",
                      annotation_text="localization threshold")
        fig.update_layout(height=340, legend_title=None)
        c1.plotly_chart(fig, use_container_width=True)
        fig = px.box(m, x="cand_annotator", y="log_area_ratio", color="cand_annotator", color_discrete_map=colors,
                     title="Box size tendency: ln(candidate area / reference area)")
        fig.add_hline(0, line_color="#999")
        fig.update_layout(height=340, showlegend=False, xaxis_title=None)
        c2.plotly_chart(fig, use_container_width=True)
    with t5:
        ids = sorted(res.objects.image_id.unique().tolist())
        image_id = st.selectbox("Image", ids, key="cons_img")
        c1, c2 = st.columns([3, 2])
        with c1:
            ui.image_viewer(store, image_id, "cons")
        with c2:
            rows = res.objects[res.objects.image_id == image_id]
            ui.table(rows[["pair", "status", "ref_category", "cand_category", "iou", "match_margin"]], height=460)
