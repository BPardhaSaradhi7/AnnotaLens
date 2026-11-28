import numpy as np
import pandas as pd
import pytest

from annotalens.config import AnalysisConfig
from annotalens.data.synthetic import SimulatedProfile, generate_synthetic_store
from annotalens.drift.difficulty_analysis import difficulty_adjusted_changes
from annotalens.drift.temporal_analysis import assign_periods, early_late_tests, holm_adjust, period_metrics
from annotalens.metrics.agreement import compare_all


@pytest.fixture(scope="module")
def drift_objects():
    profiles = [
        SimulatedProfile("stable", "Simulated: no drift", jitter_sd=0.03, omission_rate=0.03, confusion_rate=0.02),
        SimulatedProfile("drifting", "Simulated: progressive expansion", jitter_sd=0.03, scale_bias=1.0,
                         scale_drift=0.08, omission_rate=0.03, confusion_rate=0.02),
    ]
    store = generate_synthetic_store(n_images=100, profiles=profiles, n_stages=4, seed=7)
    return compare_all(store, mode="reference", reference_annotator="reference")


def test_periods_from_stages(drift_objects):
    p = assign_periods(drift_objects)
    assert set(p.period.unique()) == {0, 1, 2, 3}


def test_detects_injected_drift_only(drift_objects):
    t = early_late_tests(drift_objects)
    sig = t[t.significant]
    assert ((sig.annotator == "drifting") & (sig.metric == "log_area_ratio")).any()
    assert not ((t.annotator == "stable") & t.significant & t.metric.isin(["mean_iou", "log_area_ratio"])).any()


def test_period_metrics_trend(drift_objects):
    pm = period_metrics(drift_objects)
    d = pm[pm.cand_annotator == "drifting"].sort_values("period")
    assert d.median_log_area_ratio.is_monotonic_increasing


def test_no_temporal_data_returns_empty(tiny_store):
    from annotalens.metrics.agreement import compare_pair
    obj = compare_pair(tiny_store, "ref", "cand")
    assert early_late_tests(obj).empty and difficulty_adjusted_changes(obj).empty


def test_holm():
    adj = holm_adjust([0.01, 0.04, 0.03, float("nan")])
    assert adj[0] == pytest.approx(0.03) and adj[2] == pytest.approx(0.06) and adj[1] == pytest.approx(0.06)
    assert np.isnan(adj[3])


def test_difficulty_confound_not_called_drift():
    """Annotator with constant behaviour but increasingly hard images: change must not be attributed to drift."""
    prof = SimulatedProfile("ordered", "Simulated: constant behaviour, easy→hard images", omission_rate=0.03,
                            small_object_omission_factor=5.0, image_order="increasing_difficulty",
                            confusion_rate=0.0, extra_rate=0.0)
    store = generate_synthetic_store(n_images=120, profiles=[prof], seed=3)
    obj = compare_all(store, mode="reference", reference_annotator="reference")
    d = difficulty_adjusted_changes(obj, AnalysisConfig())
    row = d[d.metric == "missing_rate"].iloc[0]
    assert "persists" not in row.interpretation
