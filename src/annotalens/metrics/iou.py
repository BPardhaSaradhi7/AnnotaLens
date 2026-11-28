"""Bounding-box geometry and Intersection-over-Union.

All public functions take boxes in COCO ``[x, y, w, h]`` convention unless the name
says ``xyxy``. IoU = area(A ∩ B) / area(A ∪ B); defined as 0 when the union is 0.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.column_stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]])


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.column_stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])


def box_area(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.clip(b[:, 2], 0, None) * np.clip(b[:, 3], 0, None)


def box_centers(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.column_stack([b[:, 0] + b[:, 2] / 2.0, b[:, 1] + b[:, 3] / 2.0])


def is_valid_box(box, image_width: float | None = None, image_height: float | None = None,
                 tolerance: float = 1.0) -> tuple[bool, str | None]:
    """Check a single ``[x, y, w, h]`` box. Returns ``(ok, reason)``.

    ``tolerance`` (pixels) absorbs the rounding commonly found in public datasets.
    """
    try:
        x, y, w, h = (float(c) for c in box)
    except (TypeError, ValueError):
        return False, "bbox is not four numeric values"
    if not all(np.isfinite([x, y, w, h])):
        return False, "bbox contains non-finite values"
    if w <= 0 or h <= 0:
        return False, f"non-positive width/height (w={w:g}, h={h:g})"
    if x < -tolerance or y < -tolerance:
        return False, f"negative coordinates (x={x:g}, y={y:g})"
    if image_width is not None and x + w > image_width + tolerance:
        return False, f"box exceeds image width ({x + w:g} > {image_width:g})"
    if image_height is not None and y + h > image_height + tolerance:
        return False, f"box exceeds image height ({y + h:g} > {image_height:g})"
    return True, None


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between ``N`` and ``M`` boxes → ``(N, M)`` array. Handles empty inputs."""
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    ax = xywh_to_xyxy(a)
    bx = xywh_to_xyxy(b)
    ix1 = np.maximum(ax[:, None, 0], bx[None, :, 0])
    iy1 = np.maximum(ax[:, None, 1], bx[None, :, 1])
    ix2 = np.minimum(ax[:, None, 2], bx[None, :, 2])
    iy2 = np.minimum(ax[:, None, 3], bx[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    out = np.where(union > _EPS, inter / np.maximum(union, _EPS), 0.0)
    return np.clip(out, 0.0, 1.0)


def box_iou(box_a, box_b) -> float:
    """IoU of two single boxes."""
    return float(iou_matrix(np.asarray(box_a), np.asarray(box_b))[0, 0])


def log_area_ratio(ref_boxes: np.ndarray, cand_boxes: np.ndarray) -> np.ndarray:
    """``ln(area_cand / area_ref)`` per matched pair; >0 means the candidate box is larger."""
    ra = box_area(ref_boxes)
    ca = box_area(cand_boxes)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(np.maximum(ca, _EPS) / np.maximum(ra, _EPS))
    return out


def normalized_center_offset(ref_boxes: np.ndarray, cand_boxes: np.ndarray) -> np.ndarray:
    """Euclidean centre displacement divided by the reference box diagonal."""
    r = np.asarray(ref_boxes, dtype=float).reshape(-1, 4)
    d = np.linalg.norm(box_centers(cand_boxes) - box_centers(r), axis=1)
    diag = np.hypot(r[:, 2], r[:, 3])
    return d / np.maximum(diag, _EPS)
