import math

import pytest

from annotalens.config import AnalysisConfig
from annotalens.metrics.agreement import annotator_summary, compare_all, compare_pair, summarize
from annotalens.metrics.classification import confused_pairs, confusion_matrix, per_category_agreement
from annotalens.metrics.localization import localization_summary


def test_object_table(tiny_store):
    obj = compare_pair(tiny_store, "ref", "cand")
    assert sorted(obj.status.value_counts().items()) == [("extra", 1), ("matched", 2), ("missing", 1)]
    m = obj[obj.status == "matched"].sort_values("ref_annotation_id")
    assert m.iou.tolist() == pytest.approx([1.0, 0.6])
    assert m.class_match.tolist() == [True, False]
    assert obj[obj.status == "missing"].ref_annotation_id.tolist() == [3]
    assert obj[obj.status == "extra"].cand_annotation_id.tolist() == [13]


def test_summary_values(tiny_store):
    s = summarize(compare_pair(tiny_store, "ref", "cand")).iloc[0]
    assert s.n_ref == 3 and s.n_cand == 3 and s.n_matched == 2
    assert s.mean_iou == pytest.approx(0.8)
    assert s.class_agreement == pytest.approx(0.5)
    assert s.missing_rate == pytest.approx(1 / 3)
    assert s.extra_rate == pytest.approx(1 / 3)
    assert s.detection_agreement == pytest.approx(4 / 6)


def test_empty_image_no_nan_crash(tiny_store):
    by_img = summarize(compare_pair(tiny_store, "ref", "cand"), by="image_id")
    assert by_img.image_id.tolist() == [1]  # empty image 2 produces no object rows


def test_threshold_changes_matching(tiny_store):
    obj = compare_pair(tiny_store, "ref", "cand", AnalysisConfig(match_iou_threshold=0.7,
                                                                 localization_iou_threshold=0.8))
    assert (obj.status == "matched").sum() == 1


def test_classification(tiny_store):
    obj = compare_pair(tiny_store, "ref", "cand")
    cm = confusion_matrix(obj)
    assert cm.loc["car", "car"] == 1 and cm.loc["car", "truck"] == 1
    cp = confused_pairs(obj)
    assert cp.iloc[0][["class_a", "class_b", "count"]].tolist() == ["car", "truck", 1]
    pc = per_category_agreement(obj).set_index("category")
    assert pc.loc["person", "missing_rate"] == 1.0
    assert math.isnan(pc.loc["person", "class_agreement"])


def test_localization(tiny_store):
    loc = localization_summary(compare_pair(tiny_store, "ref", "cand")).iloc[0]
    assert loc.frac_below_loc_threshold == pytest.approx(0.5)
    assert loc.median_iou == pytest.approx(0.8)


def test_pairwise_and_annotator_summary(tiny_store):
    obj = compare_all(tiny_store, mode="pairwise")
    summ = annotator_summary(obj).set_index("annotator")
    assert summ.loc["cand", "n_omitted"] == 1 and summ.loc["ref", "n_omitted"] == 1


def test_reference_mode_requires_valid_reference(tiny_store):
    with pytest.raises(ValueError):
        compare_all(tiny_store, mode="reference", reference_annotator="nobody")
