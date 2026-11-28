import numpy as np
import pytest

from annotalens.data.matching import match_boxes


def test_empty_sets():
    r = match_boxes(np.zeros((0, 4)), np.zeros((0, 4)))
    assert r.matches == [] and r.unmatched_ref == [] and r.unmatched_cand == []
    r = match_boxes(np.array([[0, 0, 10, 10]]), np.zeros((0, 4)))
    assert r.unmatched_ref == [0]
    r = match_boxes(np.zeros((0, 4)), np.array([[0, 0, 10, 10]]))
    assert r.unmatched_cand == [0]


def test_order_independent():
    ref = np.array([[0, 0, 10, 10], [50, 50, 10, 10]])
    cand = ref[::-1].copy()
    r = match_boxes(ref, cand)
    assert {(m.ref_index, m.cand_index) for m in r.matches} == {(0, 1), (1, 0)}


def test_one_to_one():
    # two candidates both overlap one reference box: only one may match
    ref = np.array([[0, 0, 10, 10]])
    cand = np.array([[0, 0, 10, 10], [1, 0, 10, 10]])
    r = match_boxes(ref, cand)
    assert r.n_matched == 1 and r.matches[0].cand_index == 0 and r.unmatched_cand == [1]
    assert r.matches[0].margin < 0.2  # competing candidate → uncertain match


def test_threshold_respected():
    ref = np.array([[0, 0, 10, 10]])
    cand = np.array([[5, 0, 10, 10]])  # IoU 0.333
    assert match_boxes(ref, cand, 0.5).n_matched == 0
    assert match_boxes(ref, cand, 0.3).n_matched == 1


def test_global_optimum_over_greedy():
    # Greedy (best IoU first) would pair ref0-cand0 and leave ref1 unmatched.
    ref = np.array([[0, 0, 10, 10], [4, 0, 10, 10]])
    cand = np.array([[2, 0, 10, 10], [-3, 0, 10, 10]])
    r = match_boxes(ref, cand, 0.4)
    assert r.n_matched == 2


def test_invalid_threshold():
    with pytest.raises(ValueError):
        match_boxes(np.zeros((0, 4)), np.zeros((0, 4)), 0)
