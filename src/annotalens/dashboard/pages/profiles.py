"""Annotator Profiles: multidimensional, descriptive behaviour profiles."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from annotalens.dashboard import components as ui
from annotalens.diagnostics.annotator_profiles import profile_matrix


def render() -> None:
    ui.init_page()
    st.title("Annotator Profiles")
    store, res = ui.require_result()
    p = res.profiles
    if p.empty:
        st.info("No profiles available.")
        return
    st.caption("Profiles describe measurable tendencies relative to the compared annotations. They are not quality "
               "grades. Omission rates are also shown standardised to the pooled object-size mix.")
    cols = ["annotator", "source_type", "images", "n_matched", "mean_iou", "box_size_ratio",
            "class_disagreement_rate", "missing_rate", "size_adjusted_missing_rate", "extra_rate", "temporal_iou_std"]
    ui.table(p[cols])
    c1, c2 = st.columns([3, 2])
    with c1:
        mat = profile_matrix(p)
        colors = ui.annotator_colors(store)
        fig = go.Figure()
        theta = list(mat.columns) + [mat.columns[0]]
        for a, row in mat.iterrows():
            vals = list(row.values) + [row.values[0]]
            fig.add_trace(go.Scatterpolar(r=vals, theta=theta, name=a, line=dict(color=colors.get(a), width=2),
                                          hovertemplate="%{theta}: %{r:.2f}<extra>" + a + "</extra>"))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False)), height=440,
                          title="Relative disagreement dimensions (scaled to max across annotators)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Evidence")
        for r in p.itertuples(index=False):
            st.markdown(f"**{r.annotator}** – {r.evidence}")
    ui.download_csv(p, "annotator_profiles")
