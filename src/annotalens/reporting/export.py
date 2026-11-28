"""Export of analysis tables (CSV / JSON / ZIP bundle)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd

from annotalens.data.schemas import AnnotationStore
from annotalens.pipeline import AnalysisResult
from annotalens.reporting.diagnostic_reports import build_report, report_markdown

TABLES = ["objects", "by_pair", "by_image", "by_category", "by_annotator", "localization_by_pair",
          "confused_pairs", "findings", "image_findings", "profiles", "ambiguity", "category_diagnostics",
          "review_queue", "period_metrics", "drift_tests", "difficulty_changes"]


def result_tables(res: AnalysisResult) -> dict[str, pd.DataFrame]:
    out = {name: getattr(res, name) for name in TABLES if isinstance(getattr(res, name), pd.DataFrame)}
    out["confusion_matrix"] = res.confusion.reset_index(names="reference_class")
    return out


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def export_bundle(store: AnnotationStore, res: AnalysisResult) -> bytes:
    """ZIP containing every table as CSV, the Markdown report and run metadata."""
    buf = io.BytesIO()
    report = build_report(store, res)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, df in result_tables(res).items():
            zf.writestr(f"tables/{name}.csv", df.to_csv(index=False))
        zf.writestr("diagnostic_report.csv", report.to_csv(index=False))
        zf.writestr("diagnostic_report.md", report_markdown(store, res, report))
        meta = {"dataset": store.info.model_dump(mode="json"), "summary": store.summary(),
                "mode": res.mode, "reference_annotator": res.reference_annotator,
                "config": res.config.model_dump(), "notes": res.notes,
                "annotators": {k: {"type": v.annotator_type.value} for k, v in store.annotators.items()}}
        zf.writestr("run_metadata.json", json.dumps(meta, indent=2, default=str))
    return buf.getvalue()


def save_bundle(store: AnnotationStore, res: AnalysisResult, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(export_bundle(store, res))
    return p
