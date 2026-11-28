"""Reports and Export."""

from __future__ import annotations

import streamlit as st

from annotalens.dashboard import components as ui
from annotalens.reporting.diagnostic_reports import build_report, report_markdown
from annotalens.reporting.export import export_bundle, result_tables


def render() -> None:
    ui.init_page()
    st.title("Reports and Export")
    store, res = ui.require_result()
    rep = build_report(store, res)
    md = report_markdown(store, res, rep)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download full bundle (ZIP)", export_bundle(store, res),
                       file_name=f"annotalens_{store.info.dataset_id}.zip", type="primary")
    c2.download_button("Download report (Markdown)", md, file_name="annotalens_report.md")
    c3.download_button("Download report (CSV)", rep.to_csv(index=False), file_name="annotalens_report.csv")
    t1, t2, t3 = st.tabs(["Structured report", "Markdown preview", "Individual tables"])
    with t1:
        ui.table(ui.filter_frame(rep, ["section"], "rep"), height=480)
    with t2:
        st.markdown(md)
    with t3:
        tables = result_tables(res)
        name = st.selectbox("Table", list(tables))
        ui.table(tables[name].head(5000), height=420)
        ui.download_csv(tables[name], name)
