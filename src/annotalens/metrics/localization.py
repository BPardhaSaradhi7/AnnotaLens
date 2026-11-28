"""Localization agreement statistics computed from matched object pairs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from annotalens.config import AnalysisConfig


def localization_summary(objects: pd.DataFrame, by: str | list[str] | None = None,
                         config: AnalysisConfig | None = None) -> pd.DataFrame:
    """IoU distribution and box-size tendency of matched pairs.

    * ``mean_log_area_ratio`` / ``median_log_area_ratio``: ln(cand area / ref area);
      positive → candidate boxes larger (looser), negative → tighter.
    * ``area_ratio_median`` = exp(median log ratio), easier to read (1.10 = 10 % larger).
    * ``frac_below_loc_threshold``: share of matches flagged as localization disagreement.
    """
    cfg = config or AnalysisConfig()
    matched = objects[objects["status"] == "matched"]

    def _one(g: pd.DataFrame) -> pd.Series:
        iou = g["iou"].astype(float)
        lar = g["log_area_ratio"].astype(float)
        n = len(g)
        return pd.Series({
            "n_matched": n,
            "mean_iou": iou.mean() if n else np.nan,
            "median_iou": iou.median() if n else np.nan,
            "std_iou": iou.std(ddof=1) if n > 1 else np.nan,
            "p10_iou": iou.quantile(0.10) if n else np.nan,
            "mean_log_area_ratio": lar.mean() if n else np.nan,
            "median_log_area_ratio": lar.median() if n else np.nan,
            "area_ratio_median": float(np.exp(lar.median())) if n else np.nan,
            "mean_center_offset": g["center_offset"].astype(float).mean() if n else np.nan,
            "frac_below_loc_threshold": float((iou < cfg.localization_iou_threshold).mean()) if n else np.nan,
        })

    if by is None:
        return _one(matched).to_frame().T
    if matched.empty:
        return pd.DataFrame(columns=([by] if isinstance(by, str) else by) + list(_one(matched).index))
    out = matched.groupby(by, dropna=False).apply(_one, include_groups=False).reset_index()
    out["n_matched"] = out["n_matched"].astype(int)
    return out
