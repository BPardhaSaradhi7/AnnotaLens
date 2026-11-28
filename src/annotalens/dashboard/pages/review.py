"""Review Prioritization with live-adjustable, transparent weights."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from annotalens.config import PriorityWeights
from annotalens.dashboard import components as ui
from annotalens.diagnostics.review_priority import COMPONENTS, prioritize


def render() -> None:
    ui.init_page()
    st.title("Review Prioritization")
    store, res = ui.require_result()
    st.caption("priority = Σ wₖ·cₖ / Σ wₖ, each component cₖ ∈ [0, 1]. A transparent weighted heuristic, "
               "not a learned model. Adjust the weights to match your review policy.")
    cur = res.config.priority_weights.model_dump()
    cols = st.columns(len(COMPONENTS))
    weights = {k: cols[i].slider(k.replace("_", " "), 0.0, 3.0, float(cur[k]), 0.25, key=f"w_{k}")
               for i, k in enumerate(COMPONENTS)}
    if sum(weights.values()) == 0:
        st.error("At least one weight must be positive.")
        return
    cfg = res.config.model_copy(update={"priority_weights": PriorityWeights(**weights)})
    queue = prioritize(res.objects, cfg)
    with st.expander("Component definitions"):
        st.markdown(f"""
- **localization**: mean of max(0, (τ − IoU)/τ) over matched pairs, τ = {cfg.localization_iou_threshold}
- **class label**: class-disagreeing matched pairs / matched pairs
- **missing**: missing / reference objects · **extra**: extra / candidate objects
- **uncertainty**: matches whose IoU margin to a competing box < {cfg.ambiguity_margin}
- **recurrence**: annotator pairs disagreeing on the image / annotator pairs
""")
    n = st.slider("Show top N", 5, min(100, len(queue)) if len(queue) > 5 else 5, min(20, len(queue)))
    top = queue.head(n)
    long = top.melt(id_vars=["image_id"], value_vars=[f"c_{k}" for k in COMPONENTS], var_name="component",
                    value_name="value")
    w_total = sum(weights.values())
    long["contribution"] = long.apply(lambda r: weights[r.component[2:]] * (0 if r.value != r.value else r.value)
                                      / w_total, axis=1)
    long["component"] = long.component.str[2:]
    fig = px.bar(long, x="image_id", y="contribution", color="component", category_orders={
        "image_id": top.image_id.astype(str).tolist()})
    fig.update_xaxes(type="category")
    fig.update_layout(height=340, legend_title=None, xaxis_title="image (ranked)", yaxis_title="priority contribution")
    st.plotly_chart(fig, use_container_width=True)
    ui.table(top[["rank", "image_id", "priority", "reason"]])
    ui.download_csv(queue, "review_queue", "Download full review queue")
    st.subheader("Inspect")
    image_id = st.selectbox("Image", top.image_id.tolist(), key="rev_img")
    ui.image_viewer(store, image_id, "rev")
