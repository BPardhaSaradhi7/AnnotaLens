"""AnnotaLens Streamlit entry point.  Run:  streamlit run app.py"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="AnnotaLens", page_icon="🔍", layout="wide")

from annotalens.dashboard.pages import (ambiguity, consistency, dataset, diagnostics, drift, experiments,  # noqa: E402
                                        overview, profiles, reports, review)

pages = {
    "Analysis": [
        st.Page(overview.render, title="Overview Dashboard", icon="📊", url_path="overview", default=True),
        st.Page(dataset.render, title="Dataset Management", icon="🗂️", url_path="dataset"),
        st.Page(consistency.render, title="Annotation Consistency", icon="🎯", url_path="consistency"),
        st.Page(profiles.render, title="Annotator Profiles", icon="👤", url_path="profiles"),
        st.Page(drift.render, title="Temporal Drift Analysis", icon="⏱️", url_path="drift"),
        st.Page(ambiguity.render, title="Class Ambiguity Analysis", icon="🔀", url_path="ambiguity"),
    ],
    "Action": [
        st.Page(diagnostics.render, title="Disagreement Diagnostics", icon="🩺", url_path="diagnostics"),
        st.Page(review.render, title="Review Prioritization", icon="📋", url_path="review"),
        st.Page(experiments.render, title="Model Impact Experiments", icon="🧪", url_path="experiments"),
        st.Page(reports.render, title="Reports and Export", icon="📄", url_path="reports"),
    ],
}
st.navigation(pages).run()
