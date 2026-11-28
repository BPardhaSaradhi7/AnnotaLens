"""Smoke-test every dashboard page headlessly with Streamlit's AppTest (real analysis, simulated data)."""

import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["overview", "dataset", "consistency", "profiles", "drift", "ambiguity", "diagnostics", "review",
         "experiments", "reports"]

SCRIPT = """
import streamlit as st
from annotalens.config import AnalysisConfig
from annotalens.data.synthetic import generate_synthetic_store
from annotalens.pipeline import run_analysis
if "store" not in st.session_state:
    s = generate_synthetic_store(n_images=40, seed=1)
    st.session_state["store"] = s
    st.session_state["config"] = AnalysisConfig()
    st.session_state["result"] = run_analysis(s)
    st.session_state["mode"] = st.session_state["result"].mode
    st.session_state["reference"] = st.session_state["result"].reference_annotator
from annotalens.dashboard.pages import {page}
{page}.render()
"""


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_string(SCRIPT.format(page=page), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_empty_state_overview():
    at = AppTest.from_string("from annotalens.dashboard.pages import overview\noverview.render()",
                             default_timeout=30)
    at.run()
    assert not at.exception
    assert any("No analysed dataset" in i.value for i in at.info)


def test_noise_audit_button():
    at = AppTest.from_string(SCRIPT.format(page="experiments"), default_timeout=120)
    at.run()
    run_btn = [b for b in at.button if b.label == "Run noise audit"][0]
    run_btn.click().run()
    assert not at.exception, [e.value for e in at.exception]
