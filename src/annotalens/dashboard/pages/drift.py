"""Temporal Drift Analysis with difficulty-aware interpretation."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from annotalens.dashboard import components as ui

METRICS = {"mean_iou": "Mean matched IoU", "area_ratio_median": "Median box area ratio",
           "class_disagreement_rate": "Class disagreement rate", "missing_rate": "Missing rate",
           "extra_rate": "Extra rate"}


def render() -> None:
    ui.init_page()
    st.title("Temporal Drift Analysis")
    store, res = ui.require_result()
    if not res.temporal_available:
        st.warning("The dataset contains no timestamps or stage labels, so temporal drift cannot be analysed. "
                   "No temporal metadata is invented for datasets that lack it.")
        return
    st.caption("Periods come from recorded stages, or from equal-count time bins. Changes are *observed changes*; "
               "the difficulty-adjusted view checks whether they can be explained by harder or easier images.")
    pm = res.period_metrics
    colors = ui.annotator_colors(store)
    metric = st.radio("Metric", list(METRICS), format_func=METRICS.get, horizontal=True)
    fig = px.line(pm, x="period", y=metric, color="cand_annotator", markers=True, color_discrete_map=colors,
                  hover_data=["n_ref", "n_matched"])
    fig.update_traces(line_width=2, marker_size=9)
    fig.update_layout(height=360, legend_title=None, yaxis_title=METRICS[metric], xaxis=dict(dtick=1))
    st.plotly_chart(fig, use_container_width=True)

    t1, t2, t3, t4 = st.tabs(["Early vs late tests", "Difficulty-adjusted changes", "By object size", "Period table"])
    with t1:
        dt = res.drift_tests
        if dt.empty:
            st.info(f"Too few observations per period (minimum {res.config.min_observations}).")
        else:
            ui.table(dt.drop(columns=["statement"]))
            for s in dt[dt.significant].statement:
                st.markdown(f"- {s}")
    with t2:
        dc = res.difficulty_changes
        if dc.empty:
            st.info("Not enough data for difficulty adjustment.")
        else:
            st.caption("Direct standardisation over object-size × crowding strata (coarser if periods do not overlap)."
                       " 95% CI from a seeded bootstrap.")
            ui.table(dc.drop(columns=["interpretation"]))
            for r in dc.itertuples(index=False):
                st.markdown(f"- **{r.annotator} · {r.metric}**: {r.interpretation}")
    with t3:
        sp = res.stratum_periods
        if not sp.empty:
            fig = px.line(sp, x="period", y="missing_rate", color="cand_annotator", facet_col="size_bucket",
                          markers=True, color_discrete_map=colors, hover_data=["n"],
                          category_orders={"size_bucket": ["small", "medium", "large"]})
            fig.update_layout(height=340, legend_title=None)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Missing rate within each COCO size bucket – a flat line inside buckets with a rising overall "
                       "rate points to a changing difficulty mix rather than changing behaviour.")
    with t4:
        ui.table(pm)
        ui.download_csv(pm, "period_metrics")
