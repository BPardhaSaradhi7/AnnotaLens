"""Class Ambiguity Analysis."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from annotalens.dashboard import components as ui


def render() -> None:
    ui.init_page()
    st.title("Class Ambiguity Analysis")
    store, res = ui.require_result()
    cm = res.confusion
    cm = cm.loc[(cm.sum(axis=1) > 0) | (cm.sum(axis=0) > 0)]
    cm = cm[[c for c in cm.columns if c in cm.index or res.confusion[c].sum() > 0]]
    c1, c2 = st.columns([3, 2])
    with c1:
        norm = st.toggle("Row-normalise (share of each reference class)", value=True)
        z = cm.div(cm.sum(axis=1).replace(0, 1), axis=0) if norm else cm
        fig = px.imshow(z, text_auto=".2f" if norm else True, color_continuous_scale=ui.SEQUENTIAL_BLUE,
                        labels=dict(x="Candidate label", y="Reference label", color="share" if norm else "count"),
                        aspect="auto")
        fig.update_layout(height=460, title="Confusion matrix of matched objects")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Confused class pairs")
        cp = res.confused_pairs
        if cp.empty:
            st.success("No class-label disagreements.")
        else:
            ui.table(cp.assign(images=cp.images.apply(len)).rename(columns={"images": "n_images"}))
    st.subheader("Ambiguity findings and guideline-review suggestions")
    amb = res.ambiguity
    if amb.empty:
        st.write("No confusions to report.")
    else:
        st.caption(f"A pair is flagged when confused at least {res.config.min_confusion_count} times. "
                   "Confusion injected by simulation is labelled as such and is not evidence about guidelines.")
        for r in amb.itertuples(index=False):
            icon = "🔶" if r.ambiguous else "▫️"
            st.markdown(f"{icon} **{r.class_a} ↔ {r.class_b}** · {r.count} confusions · {r.n_images} images · "
                        f"{r.n_annotator_pairs} annotator pair(s) · *{r.evidence_provenance}*  \n{r.recommendation}")
        sel = st.selectbox("Inspect images for pair", [f"{r.class_a} ↔ {r.class_b}" for r in amb.itertuples()])
        a, b = sel.split(" ↔ ")
        imgs = res.confused_pairs[(res.confused_pairs.class_a == a) & (res.confused_pairs.class_b == b)].images.iloc[0]
        repeated = amb[(amb.class_a == a) & (amb.class_b == b)].repeated_images.iloc[0]
        st.caption(f"Images with this confusion: {imgs[:30]}{' …' if len(imgs) > 30 else ''}; "
                   f"confused by ≥2 annotator pairs: {repeated or 'none'}")
        image_id = st.selectbox("Image", imgs, key="amb_img")
        ui.image_viewer(store, image_id, "amb")
    st.subheader("Per-category diagnostics")
    ui.table(res.category_diagnostics)
