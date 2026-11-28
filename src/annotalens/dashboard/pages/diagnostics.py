"""Disagreement Diagnostics: typed, explained findings."""

from __future__ import annotations

import streamlit as st

from annotalens.dashboard import components as ui


def render() -> None:
    ui.init_page()
    st.title("Disagreement Diagnostics")
    store, res = ui.require_result()
    f = res.findings
    if f.empty:
        st.success("No disagreements detected.")
        return
    counts = f.disagreement_type.value_counts()
    imf = res.image_findings
    ui.metric_row([("Localization", str(counts.get("localization", 0)), f"Matched IoU < {res.config.localization_iou_threshold}"),
                   ("Class label", str(counts.get("class_label", 0)), None),
                   ("Missing object", str(counts.get("missing_object", 0)), None),
                   ("Extra annotation", str(counts.get("extra_annotation", 0)), None),
                   ("Images with multiple types", str(int(imf.multiple_types.sum())), None)])
    t1, t2 = st.tabs(["Findings", "Per image"])
    with t1:
        ff = ui.filter_frame(f, ["disagreement_type", "pair", "image_id"], "diag")
        ui.table(ff[["finding_id", "image_id", "disagreement_type", "pair", "ref_annotation_id",
                     "cand_annotation_id", "iou", "explanation", "suggested_action", "provenance"]], height=380)
        ui.download_csv(ff, "disagreement_findings")
    with t2:
        ui.table(imf, height=380)
    st.subheader("Inspect an image")
    image_id = st.selectbox("Image", imf.image_id.tolist(), key="diag_img")
    sub = f[f.image_id == image_id]
    c1, c2 = st.columns([3, 2])
    with c1:
        hl = set(sub.ref_annotation_id.dropna().astype(int)) | set(sub.cand_annotation_id.dropna().astype(int))
        ui.image_viewer(store, image_id, "diag", highlight_ids=hl)
    with c2:
        for r in sub.itertuples(index=False):
            st.markdown(f"**{r.disagreement_type}** ({r.finding_id}) – {r.explanation}  \n*Action:* {r.suggested_action}")
