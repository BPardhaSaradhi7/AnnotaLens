"""Class-agnostic one-to-one object matching with the Hungarian algorithm.

Matching ignores category labels on purpose: two annotators who draw the same box
but assign different classes must be *matched* so the class disagreement can be
reported, instead of appearing as one missing and one extra object.

Algorithm
---------
1. Compute the IoU matrix between reference and candidate boxes.
2. Zero all entries below ``iou_threshold`` (they may never be matched).
3. Solve the linear assignment problem maximising total IoU
   (``scipy.optimize.linear_sum_assignment``) – this guarantees one-to-one matches.
4. Discard assigned pairs whose IoU is below the threshold (i.e. zeroed pairs).
5. For each match record the *margin*: the gap between the chosen IoU and the best
   competing IoU in the same row or column. A small margin = uncertain matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from annotalens.metrics.iou import iou_matrix


@dataclass
class Match:
    ref_index: int
    cand_index: int
    iou: float
    margin: float  # IoU gap to the strongest competing pairing (1.0 if none)


@dataclass
class MatchResult:
    matches: list[Match] = field(default_factory=list)
    unmatched_ref: list[int] = field(default_factory=list)
    unmatched_cand: list[int] = field(default_factory=list)
    iou: np.ndarray | None = None

    @property
    def n_matched(self) -> int:
        return len(self.matches)


def match_boxes(ref_boxes: np.ndarray, cand_boxes: np.ndarray, iou_threshold: float = 0.5) -> MatchResult:
    """Match two sets of ``[x, y, w, h]`` boxes one-to-one.

    Args:
        ref_boxes: ``(N, 4)`` reference boxes (may be empty).
        cand_boxes: ``(M, 4)`` candidate boxes (may be empty).
        iou_threshold: minimum IoU for a valid match, in (0, 1].
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    ref = np.asarray(ref_boxes, dtype=float).reshape(-1, 4)
    cand = np.asarray(cand_boxes, dtype=float).reshape(-1, 4)
    n, m = len(ref), len(cand)
    ious = iou_matrix(ref, cand)
    if n == 0 or m == 0:
        return MatchResult([], list(range(n)), list(range(m)), ious)

    eligible = np.where(ious >= iou_threshold, ious, 0.0)
    rows, cols = linear_sum_assignment(eligible, maximize=True)

    matches: list[Match] = []
    matched_r, matched_c = set(), set()
    for r, c in zip(rows, cols):
        if eligible[r, c] <= 0.0:
            continue
        row_others = np.delete(ious[r, :], c)
        col_others = np.delete(ious[:, c], r)
        competitor = max(row_others.max(initial=0.0), col_others.max(initial=0.0))
        margin = float(ious[r, c] - competitor) if competitor >= iou_threshold else 1.0
        matches.append(Match(int(r), int(c), float(ious[r, c]), margin))
        matched_r.add(int(r))
        matched_c.add(int(c))

    return MatchResult(
        matches=matches,
        unmatched_ref=[i for i in range(n) if i not in matched_r],
        unmatched_cand=[j for j in range(m) if j not in matched_c],
        iou=ious,
    )
