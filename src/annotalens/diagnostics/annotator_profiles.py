"""Multidimensional annotator behaviour profiles (§3.1).

Profiles are *descriptive*. Each dimension is computed from the object table, and a
tendency statement is produced only when supported by enough observations. No
annotator is labelled good or bad.

Two difficulty controls are applied:

* comparisons only use images both annotators worked on (see ``compare_pair``);
* ``size_adjusted_missing_rate`` direct-standardises the omission rate to the pooled
  object-size distribution, so an annotator assigned more small (harder) objects is
  not penalised for the assignment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from annotalens.config import AnalysisConfig
from annotalens.utils import safe_div


def _perspective(objects: pd.DataFrame, annotator: str) -> pd.DataFrame:
    """Rows from ``annotator``'s viewpoint: status ∈ matched / omitted / unique."""
    a = objects[objects.cand_annotator == annotator].copy()
    a["view"] = a["status"].map({"matched": "matched", "missing": "omitted", "extra": "unique"})
    a["own_lar"] = a["log_area_ratio"]
    b = objects[objects.ref_annotator == annotator].copy()
    b["view"] = b["status"].map({"matched": "matched", "missing": "unique", "extra": "omitted"})
    b["own_lar"] = -b["log_area_ratio"]  # flip sign: annotator is the reference here
    return pd.concat([a, b], ignore_index=True)


def build_profiles(objects: pd.DataFrame, config: AnalysisConfig | None = None,
                   reference_annotator: str | None = None) -> pd.DataFrame:
    """One row per annotator with measurable behaviour dimensions and evidence statements.

    If ``reference_annotator`` is given, the reference itself is not profiled and only
    comparisons against it are used (cleanest interpretation).
    """
    cfg = config or AnalysisConfig()
    if objects.empty:
        return pd.DataFrame()
    if reference_annotator:
        objects = objects[objects.ref_annotator == reference_annotator]
    annotators = sorted(set(objects.cand_annotator) | (set() if reference_annotator else set(objects.ref_annotator)))
    pooled_sizes = objects[objects.status.isin(["matched", "missing"])]["size_bucket"].value_counts(normalize=True)
    recs = []
    for a in annotators:
        v = _perspective(objects, a)
        m = v[v.view == "matched"]
        n_m, n_om, n_un = len(m), int((v.view == "omitted").sum()), int((v.view == "unique").sum())
        lar = m["own_lar"].astype(float)
        # size-standardised omission rate
        ref_side = v[v.view.isin(["matched", "omitted"])]
        rates = ref_side.groupby("size_bucket")["view"].apply(lambda s: (s == "omitted").mean())
        common = [b for b in pooled_sizes.index if b in rates.index]
        adj = float(sum(rates[b] * pooled_sizes[b] for b in common) / pooled_sizes[common].sum()) if common else np.nan
        # temporal consistency: std of per-stage mean IoU (only where stages known)
        own_m = m[m.cand_annotator == a].dropna(subset=["cand_stage"])
        stage_iou = own_m.groupby("cand_stage")["iou"].mean()
        rec = {
            "annotator": a, "n_matched": n_m, "n_omitted": n_om, "n_unique": n_un,
            "images": int(v.image_id.nunique()),
            "mean_iou": float(m.iou.mean()) if n_m else np.nan,
            "median_log_area_ratio": float(lar.median()) if n_m else np.nan,
            "box_size_ratio": float(np.exp(lar.median())) if n_m else np.nan,
            "class_disagreement_rate": safe_div(int((~m.class_match.astype(bool)).sum()), n_m),
            "missing_rate": safe_div(n_om, n_m + n_om),
            "size_adjusted_missing_rate": adj,
            "extra_rate": safe_div(n_un, n_m + n_un),
            "temporal_iou_std": float(stage_iou.std(ddof=0)) if len(stage_iou) > 1 else np.nan,
            "source_type": _source_type(objects, a),
        }
        rec["evidence"] = _statements(rec, cfg)
        recs.append(rec)
    return pd.DataFrame(recs)


def _source_type(objects: pd.DataFrame, a: str):
    c = objects.loc[objects.cand_annotator == a, "cand_source_type"].dropna()
    if len(c):
        return c.iloc[0]
    r = objects.loc[objects.ref_annotator == a, "ref_source_type"].dropna()
    return r.iloc[0] if len(r) else None


def _statements(r: dict, cfg: AnalysisConfig) -> str:
    out = []
    n = r["n_matched"]
    if n < cfg.min_observations:
        return f"Only {n} matched objects (< {cfg.min_observations}); no tendency statements made."
    lar = r["median_log_area_ratio"]
    if abs(lar) > cfg.expansion_tolerance:
        out.append(f"boxes are typically {abs(r['box_size_ratio'] - 1) * 100:.0f}% "
                   f"{'larger' if lar > 0 else 'smaller'} by area than the compared annotations (n={n})")
    else:
        out.append(f"no systematic box-size tendency (median area ratio {r['box_size_ratio']:.2f}, n={n})")
    out.append(f"mean matched IoU {r['mean_iou']:.2f}")
    out.append(f"class labels differ on {r['class_disagreement_rate'] * 100:.1f}% of matched objects")
    out.append(f"omits {r['missing_rate'] * 100:.1f}% of objects others annotated "
               f"(size-adjusted {r['size_adjusted_missing_rate'] * 100:.1f}%)")
    out.append(f"{r['extra_rate'] * 100:.1f}% of own boxes have no counterpart")
    if r.get("source_type") == "simulated":
        out.append("SIMULATED annotator – behaviour reflects injected settings")
    return "; ".join(out) + "."


def profile_matrix(profiles: pd.DataFrame) -> pd.DataFrame:
    """Dimensions rescaled to [0, 1] across annotators (for radar charts). Higher = more disagreement."""
    dims = {"1 - mean IoU": 1 - profiles["mean_iou"],
            "|box size bias|": profiles["median_log_area_ratio"].abs(),
            "class disagreement": profiles["class_disagreement_rate"],
            "missing rate": profiles["missing_rate"],
            "extra rate": profiles["extra_rate"],
            "temporal IoU variation": profiles["temporal_iou_std"]}
    out = pd.DataFrame(dims)
    out.index = profiles["annotator"]
    mx = out.max().replace(0, np.nan)
    return (out / mx).fillna(0.0)
