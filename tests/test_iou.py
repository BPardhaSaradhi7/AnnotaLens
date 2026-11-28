import numpy as np
import pytest

from annotalens.metrics.iou import (box_iou, iou_matrix, is_valid_box, log_area_ratio, normalized_center_offset,
                                    xywh_to_xyxy, xyxy_to_xywh)


def test_identical_boxes():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)


def test_disjoint_boxes():
    assert box_iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0


def test_touching_edges_zero():
    assert box_iou([0, 0, 10, 10], [10, 0, 10, 10]) == 0.0


def test_half_overlap():
    # intersection 5x10=50, union 150
    assert box_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50 / 150)


def test_contained_box():
    assert box_iou([0, 0, 10, 10], [2, 2, 5, 5]) == pytest.approx(25 / 100)


def test_matrix_shape_and_empty():
    a = np.array([[0, 0, 10, 10], [5, 5, 10, 10]])
    assert iou_matrix(a, a).shape == (2, 2)
    assert iou_matrix(a, np.zeros((0, 4))).shape == (2, 0)
    assert iou_matrix(np.zeros((0, 4)), np.zeros((0, 4))).shape == (0, 0)


def test_degenerate_box_no_nan():
    v = iou_matrix(np.array([[0, 0, 0, 0]]), np.array([[0, 0, 0, 0]]))
    assert np.isfinite(v).all() and v[0, 0] == 0.0


def test_conversion_roundtrip():
    b = np.array([[1.5, 2.0, 3.0, 4.0]])
    np.testing.assert_allclose(xyxy_to_xywh(xywh_to_xyxy(b)), b)


@pytest.mark.parametrize("box,ok", [
    ([0, 0, 10, 10], True), ([0, 0, 0, 10], False), ([-5, 0, 10, 10], False),
    ([95, 0, 10, 10], False), ([0, 0, "a", 1], False), ([0, 0, float("nan"), 1], False),
])
def test_box_validation(box, ok):
    assert is_valid_box(box, 100, 100)[0] is ok


def test_area_ratio_and_offset():
    r = np.array([[0, 0, 10, 10]])
    c = np.array([[0, 0, 20, 10]])
    assert log_area_ratio(r, c)[0] == pytest.approx(np.log(2))
    assert normalized_center_offset(r, c)[0] == pytest.approx(5 / np.hypot(10, 10))
