"""Box-level transformation primitives shared by the synthetic-annotator and noise generators.

All functions use COCO ``[x, y, w, h]`` boxes and return new arrays (inputs are never mutated).
"""

from __future__ import annotations

import numpy as np

MIN_BOX_SIDE = 1.0


def clip_box(box: np.ndarray, width: float, height: float) -> np.ndarray:
    """Clip a box to the image; guarantees width/height ≥ ``MIN_BOX_SIDE``."""
    x, y, w, h = (float(v) for v in box)
    x1, y1 = np.clip(x, 0, width - MIN_BOX_SIDE), np.clip(y, 0, height - MIN_BOX_SIDE)
    x2, y2 = np.clip(x + w, x1 + MIN_BOX_SIDE, width), np.clip(y + h, y1 + MIN_BOX_SIDE, height)
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=float)


def scale_box(box: np.ndarray, sx: float, sy: float | None = None) -> np.ndarray:
    """Scale a box about its centre (sx > 1 expands, < 1 contracts)."""
    sy = sx if sy is None else sy
    x, y, w, h = (float(v) for v in box)
    cx, cy = x + w / 2, y + h / 2
    nw, nh = max(w * sx, MIN_BOX_SIDE), max(h * sy, MIN_BOX_SIDE)
    return np.array([cx - nw / 2, cy - nh / 2, nw, nh], dtype=float)


def shift_box(box: np.ndarray, dx: float, dy: float) -> np.ndarray:
    x, y, w, h = (float(v) for v in box)
    return np.array([x + dx, y + dy, w, h], dtype=float)


def jitter_box(box: np.ndarray, rng: np.random.Generator, sd_fraction: float) -> np.ndarray:
    """Independent Gaussian noise on each edge, scaled by box size (models hand-drawing imprecision)."""
    x, y, w, h = (float(v) for v in box)
    x1 = x + rng.normal(0, sd_fraction * w)
    y1 = y + rng.normal(0, sd_fraction * h)
    x2 = x + w + rng.normal(0, sd_fraction * w)
    y2 = y + h + rng.normal(0, sd_fraction * h)
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return np.array([x1, y1, max(x2 - x1, MIN_BOX_SIDE), max(y2 - y1, MIN_BOX_SIDE)], dtype=float)


def random_box(rng: np.random.Generator, width: float, height: float,
               min_side: float = 16.0, max_side_fraction: float = 0.5) -> np.ndarray:
    """Random box with log-uniform side lengths, fully inside the image."""
    max_w = max(min_side + 1, width * max_side_fraction)
    max_h = max(min_side + 1, height * max_side_fraction)
    w = float(np.exp(rng.uniform(np.log(min_side), np.log(max_w))))
    h = float(np.clip(w * np.exp(rng.normal(0, 0.35)), min_side, max_h))
    x = float(rng.uniform(0, max(width - w, 1)))
    y = float(rng.uniform(0, max(height - h, 1)))
    return clip_box(np.array([x, y, w, h]), width, height)
