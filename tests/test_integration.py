"""End-to-end workflow on reproducible synthetic data: generate → export COCO → load → analyse → report."""

import io
import json
import zipfile

import pytest

from annotalens.data.synthetic import generate_synthetic_store
from annotalens.ingestion.coco_loader import load_coco, store_to_coco
from annotalens.pipeline import run_analysis
from annotalens.reporting.diagnostic_reports import build_report, report_markdown
from annotalens.reporting.export import export_bundle


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    store = generate_synthetic_store(n_images=60, seed=11)
    p = tmp_path_factory.mktemp("d") / "synthetic.json"
    p.write_text(json.dumps(store_to_coco(store), default=str))
    loaded = load_coco(p)
    return loaded, run_analysis(loaded)


def test_roundtrip_preserves_provenance(result):
    store, _ = result
    assert store.info.data_type.value == "simulated"
    assert store.annotations.timestamp.notna().any()
    assert "image_timestamps" in store.annotators["annotator_A"].profile_metadata


def test_injected_behaviour_recovered(result):
    _, res = result
    prof = res.profiles.set_index("annotator")
    assert prof.loc["annotator_B", "box_size_ratio"] > 1.15          # injected expansion
    assert prof.loc["annotator_C", "class_disagreement_rate"] > prof.loc["annotator_A", "class_disagreement_rate"]
    assert prof.loc["annotator_C", "missing_rate"] > prof.loc["annotator_A", "missing_rate"]
    assert res.mode == "reference" and res.temporal_available
    assert any("SIMULATED" in n for n in res.notes)


def test_reports_and_export(result):
    store, res = result
    rep = build_report(store, res)
    assert {"Overall", "Review priority", "Annotator profile"} <= set(rep.section)
    assert "## Review priority" in report_markdown(store, res, rep)
    z = zipfile.ZipFile(io.BytesIO(export_bundle(store, res)))
    assert "tables/objects.csv" in z.namelist() and "diagnostic_report.md" in z.namelist()


def test_review_queue_ranked(result):
    _, res = result
    q = res.review_queue
    assert q.priority.is_monotonic_decreasing and q["rank"].tolist() == list(range(1, len(q) + 1))
    assert q.priority.between(0, 1).all()


def test_pairwise_mode_without_reference():
    store = generate_synthetic_store(n_images=20, seed=5, include_reference=False)
    res = run_analysis(store)
    assert res.mode == "pairwise" and res.by_pair.shape[0] == 3
