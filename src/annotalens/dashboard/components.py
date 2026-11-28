"""Shared Streamlit UI helpers. No analytical logic lives here – only state, layout and rendering."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from PIL import Image, ImageDraw

from annotalens.config import AnalysisConfig
from annotalens.data.schemas import AnnotationStore
from annotalens.pipeline import AnalysisResult, run_analysis

# Validated categorical palette (fixed slot order; colour follows the entity, never its rank).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REFERENCE_COLOR = "#5f6368"
SEQUENTIAL_BLUE = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TYPE_COLORS = {"localization": SERIES[0], "class_label": SERIES[1], "missing_object": SERIES[2],
               "extra_annotation": SERIES[6]}

pio.templates["annotalens"] = go.layout.Template(layout=dict(
    colorway=SERIES, font=dict(size=13), margin=dict(l=10, r=10, t=40, b=10),
    hoverlabel=dict(font_size=12), legend=dict(orientation="h", y=-0.2),
    xaxis=dict(showgrid=False), yaxis=dict(gridwidth=1)))
pio.templates.default = "plotly_white+annotalens"

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
div[data-testid="stMetric"] {background: rgba(127,127,127,0.06); border: 1px solid rgba(127,127,127,0.18);
  border-radius: 10px; padding: 10px 14px;}
div[data-testid="stMetricLabel"] p {font-size: 0.82rem; opacity: 0.8;}
.al-banner {border-radius: 8px; padding: 8px 14px; margin-bottom: 12px; font-size: 0.9rem;
  border-left: 4px solid #f2a600; background: rgba(242,166,0,0.10);}
.al-banner.genuine {border-left-color: #008a17; background: rgba(0,138,23,0.08);}
</style>
"""


# ----------------------------------------------------------------------------- state
def init_page() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("config", AnalysisConfig())


def get_store() -> AnnotationStore | None:
    return st.session_state.get("store")


def get_result() -> AnalysisResult | None:
    return st.session_state.get("result")


def set_store(store: AnnotationStore) -> None:
    st.session_state["store"] = store
    st.session_state.pop("result", None)
    st.session_state.pop("mode", None)
    st.session_state.pop("reference", None)
    analyse()


def analyse() -> None:
    store = get_store()
    if store is None:
        return
    mode = st.session_state.get("mode")
    ref = st.session_state.get("reference") if mode == "reference" else None
    try:
        with st.spinner("Running analysis…"):
            st.session_state["result"] = run_analysis(store, st.session_state["config"], mode=mode,
                                                      reference_annotator=ref)
        st.session_state["mode"] = st.session_state["result"].mode
        st.session_state["reference"] = st.session_state["result"].reference_annotator
    except ValueError as exc:
        st.session_state.pop("result", None)
        st.error(f"Analysis not possible: {exc}")


def require_result() -> tuple[AnnotationStore, AnalysisResult]:
    """Stop the page with guidance if no dataset/analysis is loaded."""
    store, res = get_store(), get_result()
    if store is None or res is None:
        st.info("No analysed dataset yet. Open **Dataset Management** to generate a simulated demo dataset "
                "or upload COCO annotation files.")
        if st.button("Generate simulated demo dataset now", type="primary"):
            from annotalens.data.synthetic import generate_synthetic_store

            set_store(generate_synthetic_store(n_images=80, seed=42))
            st.rerun()
        st.stop()
    provenance_banner(store)
    return store, res


def provenance_banner(store: AnnotationStore) -> None:
    types = sorted({r.annotator_type.label for r in store.annotators.values()})
    genuine = all(r.annotator_type.is_genuine for r in store.annotators.values())
    cls = "al-banner genuine" if genuine else "al-banner"
    prefix = "" if genuine else "⚠ Contains SIMULATED / CORRUPTED annotations – findings describe injected settings. "
    st.markdown(f'<div class="{cls}">{prefix}<b>{store.info.dataset_name}</b> · provenance: {", ".join(types)}</div>',
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------- colours
def annotator_colors(store: AnnotationStore) -> dict[str, str]:
    """Stable colour per annotator: reference annotators grey, others by fixed slot order."""
    out, k = {}, 0
    for a in store.annotator_ids:
        if a in ("reference", "coco_reference"):
            out[a] = REFERENCE_COLOR
        else:
            out[a] = SERIES[k % len(SERIES)]
            k += 1
    return out


# ----------------------------------------------------------------------------- widgets
def fmt(v, pct: bool = False, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "n/a"
    return f"{v * 100:.1f}%" if pct else f"{v:.{digits}f}"


def metric_row(items: list[tuple[str, str, str | None]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, help_) in zip(cols, items):
        col.metric(label, value, help=help_)


def table(df: pd.DataFrame, height: int | None = None, **kwargs) -> None:
    num = df.select_dtypes("number").columns
    cfg = {c: st.column_config.NumberColumn(format="%.3f") for c in num
           if df[c].dtype.kind == "f"}
    st.dataframe(df, use_container_width=True, hide_index=True, column_config=cfg, height=height, **kwargs)


def filter_frame(df: pd.DataFrame, columns: list[str], key: str) -> pd.DataFrame:
    """One row of multiselect filters above a table."""
    cols = st.columns(len(columns))
    out = df
    for col, c in zip(cols, columns):
        opts = sorted(df[c].dropna().unique().tolist())
        sel = col.multiselect(c.replace("_", " "), opts, key=f"{key}_{c}")
        if sel:
            out = out[out[c].isin(sel)]
    return out


def download_csv(df: pd.DataFrame, name: str, label: str = "Download CSV") -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=f"{name}.csv", mime="text/csv",
                       key=f"dl_{name}")


# ----------------------------------------------------------------------------- image view
def render_annotations(store: AnnotationStore, image_id: int, annotators: list[str],
                       highlight_ids: set[int] | None = None, max_side: int = 900) -> Image.Image:
    """Draw boxes of the chosen annotators on the image (or a blank canvas when no file exists)."""
    img_row = store.images[store.images.image_id == image_id].iloc[0]
    W, H = int(img_row.width), int(img_row.height)
    path = img_row.file_path
    if isinstance(path, str):
        try:
            canvas = Image.open(path).convert("RGB")
        except OSError:
            canvas = Image.new("RGB", (W, H), (236, 238, 241))
    else:
        canvas = Image.new("RGB", (W, H), (236, 238, 241))
    draw = ImageDraw.Draw(canvas)
    colors = annotator_colors(store)
    ann = store.valid_annotations()
    ann = ann[(ann.image_id == image_id) & ann.annotator_id.isin(annotators)]
    lw = max(2, round(min(W, H) / 250))
    for r in ann.itertuples(index=False):
        c = colors.get(r.annotator_id, "#000000")
        width = lw * 2 if highlight_ids and r.annotation_id in highlight_ids else lw
        draw.rectangle([r.x, r.y, r.x + r.w, r.y + r.h], outline=c, width=width)
        label = f"{r.category_name} ({r.annotator_id})"
        tw = draw.textlength(label)
        draw.rectangle([r.x, max(0, r.y - 13), r.x + tw + 4, max(13, r.y)], fill=c)
        draw.text((r.x + 2, max(0, r.y - 13)), label, fill="white")
    scale = min(1.0, max_side / max(W, H))
    if scale < 1:
        canvas = canvas.resize((int(W * scale), int(H * scale)))
    return canvas


def image_viewer(store: AnnotationStore, image_id: int, key: str, highlight_ids: set[int] | None = None) -> None:
    ids = store.annotator_ids
    chosen = st.multiselect("Annotators shown", ids, default=ids, key=f"{key}_ann")
    colors = annotator_colors(store)
    legend = " ".join(f'<span style="color:{colors[a]}">■</span> {a}' for a in chosen)
    st.markdown(legend, unsafe_allow_html=True)
    no_file = not isinstance(store.images.loc[store.images.image_id == image_id, "file_path"].iloc[0], str)
    st.image(render_annotations(store, image_id, chosen, highlight_ids),
             caption=f"Image {image_id}" + (" (no image file – boxes drawn on blank canvas)" if no_file else ""),
             use_container_width=True)
