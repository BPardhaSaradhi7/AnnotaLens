"""Difficulty-aware analysis: separating annotator change from image-difficulty change.

A drop in agreement over time may simply mean later images were harder. This module

1. defines difficulty strata from measurable properties – COCO object-size bucket and
   image crowding (number of reference objects), plus an optional OpenCV edge-density
   complexity measure for real images;
2. tests whether the stratum mix differs between the early and late period
   (chi-square test of independence);
3. reports a *difficulty-adjusted change* via direct standardisation:
   ``Δ_adj = Σ_s w_s (m_late,s − m_early,s)`` with ``w_s`` the pooled share of stratum s
   among strata observed in both periods.

If ``|Δ_adj|`` is much smaller than the raw change, the change is mostly explained by
difficulty mix. This remains an association analysis, not causal proof.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from annotalens.config import AnalysisConfig
from annotalens.drift.temporal_analysis import assign_periods

CROWD_BINS = [0, 3, 6, np.inf]
CROWD_LABELS = ["1-3 objects", "4-6 objects", "7+ objects"]


def add_strata(objects: pd.DataFrame) -> pd.DataFrame:
    df = objects.copy()
    df["crowding"] = pd.cut(df["image_ref_objects"].astype(float), CROWD_BINS, labels=CROWD_LABELS,
                            include_lowest=True).astype(str)
    df["stratum"] = df["size_bucket"].astype(str) + " | " + df["crowding"]
    return df


_METRICS = {
    # metric -> (row filter, per-row value)
    "missing_rate": (lambda d: d[d.status.isin(["matched", "missing"])], lambda d: (d.status == "missing").astype(float)),
    "mean_iou": (lambda d: d[d.status == "matched"], lambda d: d.iou.astype(float)),
    "class_disagreement_rate": (lambda d: d[d.status == "matched"], lambda d: (~d.class_match.astype(bool)).astype(float)),
}


STRATIFICATIONS = [("size x crowding", "stratum"), ("size only", "size_bucket"), ("crowding only", "crowding")]
MIN_OVERLAP = 0.5  # share of early+late rows that must fall in strata observed in both periods


def _adjust(e: pd.DataFrame, l: pd.DataFrame, val, key: str) -> tuple[float, float, int]:
    """Direct standardisation on column ``key`` → (adjusted change, overlap coverage, strata used)."""
    em = e.assign(v=val(e)).groupby(key)["v"].mean()
    lm = l.assign(v=val(l)).groupby(key)["v"].mean()
    both = em.index.intersection(lm.index)
    pooled = pd.concat([e, l])[key]
    coverage = float(pooled.isin(both).mean()) if len(pooled) else 0.0
    if len(both) == 0:
        return float("nan"), coverage, 0
    w = pooled.value_counts().reindex(both)
    w = w / w.sum()
    return float(((lm[both] - em[both]) * w).sum()), coverage, len(both)


def _bootstrap_ci(e: pd.DataFrame, l: pd.DataFrame, val, key: str, n_boot: int, seed: int = 0) -> tuple[float, float]:
    """Percentile 95% CI of the adjusted change, resampling rows within each period (seeded, vectorised)."""
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(pd.concat([e[key], l[key]]).astype(str))
    k = len(uniques)
    ce, cl = codes[:len(e)], codes[len(e):]
    ve, vl = val(e).to_numpy(float), val(l).to_numpy(float)
    ie = rng.integers(0, len(e), (n_boot, len(e)))
    il = rng.integers(0, len(l), (n_boot, len(l)))
    vals = []
    for b in range(n_boot):
        se, sl = ce[ie[b]], cl[il[b]]
        ne, nl = np.bincount(se, minlength=k), np.bincount(sl, minlength=k)
        both = (ne > 0) & (nl > 0)
        if not both.any():
            continue
        me = np.bincount(se, ve[ie[b]], k)[both] / ne[both]
        ml = np.bincount(sl, vl[il[b]], k)[both] / nl[both]
        w = (ne + nl)[both] / (ne + nl)[both].sum()
        vals.append(float(((ml - me) * w).sum()))
    if len(vals) < 0.8 * n_boot:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def difficulty_adjusted_changes(objects: pd.DataFrame, config: AnalysisConfig | None = None,
                                n_boot: int = 300) -> pd.DataFrame:
    """Raw vs difficulty-adjusted early→late change per annotator and metric.

    The finest stratification whose strata cover ≥ ``MIN_OVERLAP`` of the early+late rows
    is used (size × crowding, then size only, then crowding only). If none does, the
    difficulty distributions of the two periods barely overlap and the adjustment is
    reported as unreliable – the change can then not be separated from difficulty.
    """
    cfg = config or AnalysisConfig()
    df = assign_periods(objects, cfg)
    cols = ["annotator", "metric", "raw_change", "adjusted_change", "share_explained_by_mix",
            "mix_chi2_p", "stratification", "overlap_coverage", "strata_used", "reliable", "adjusted_ci_low",
            "adjusted_ci_high", "interpretation"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = add_strata(df)
    recs = []
    for a, g in df.groupby("cand_annotator"):
        p0, p1 = g.period.min(), g.period.max()
        if p0 == p1:
            continue
        e_all, l_all = g[g.period == p0], g[g.period == p1]
        ref_rows = g[g.status.isin(["matched", "missing"]) & g.period.isin([p0, p1])]
        ct = pd.crosstab(ref_rows.period, ref_rows.stratum)
        mix_p = float(stats.chi2_contingency(ct)[1]) if ct.shape[0] == 2 and ct.shape[1] > 1 else np.nan
        for metric, (filt, val) in _METRICS.items():
            e, l = filt(e_all), filt(l_all)
            if len(e) < cfg.min_observations or len(l) < cfg.min_observations:
                continue
            raw = float(val(l).mean() - val(e).mean())
            chosen = None
            for label, key in STRATIFICATIONS:
                adj, cov, n_s = _adjust(e, l, val, key)
                if chosen is None or cov > chosen[2]:
                    chosen = (label, adj, cov, n_s)
                if cov >= MIN_OVERLAP and n_s >= 2:
                    chosen = (label, adj, cov, n_s)
                    break
            label, adj, cov, n_s = chosen
            reliable = bool(cov >= MIN_OVERLAP and n_s >= 2 and np.isfinite(adj))
            key = dict(STRATIFICATIONS)[label]
            lo, hi = _bootstrap_ci(e, l, val, key, n_boot) if reliable else (np.nan, np.nan)
            explained = 1 - adj / raw if abs(raw) > 1e-9 and np.isfinite(adj) else np.nan
            recs.append({"annotator": a, "metric": metric, "raw_change": raw, "adjusted_change": adj,
                         "share_explained_by_mix": explained, "mix_chi2_p": mix_p, "stratification": label,
                         "overlap_coverage": cov, "strata_used": n_s, "reliable": reliable,
                         "adjusted_ci_low": lo, "adjusted_ci_high": hi,
                         "interpretation": _interpret(metric, raw, adj, (lo, hi), mix_p, reliable, label, cfg)})
    return pd.DataFrame(recs, columns=cols)


def _interpret(metric: str, raw: float, adj: float, ci: tuple[float, float], mix_p: float, reliable: bool,
               label: str, cfg: AnalysisConfig) -> str:
    name = metric.replace("_", " ")
    mix = ("the difficulty mix differs between periods" if (not np.isnan(mix_p) and mix_p < cfg.significance_level)
           else "no significant difference in difficulty mix was detected")
    if abs(raw) < 1e-3:
        return f"No material raw change in {name}."
    if not reliable:
        return (f"Raw {name} change {raw:+.3f}, but early and late images have almost non-overlapping difficulty "
                f"profiles; {mix}. The change cannot be separated from image difficulty.")
    lo, hi = ci
    ci_txt = f"95% CI [{lo:+.3f}, {hi:+.3f}]" if np.isfinite(lo) else "CI unavailable"
    if np.isfinite(lo) and lo <= 0 <= hi:
        return (f"Raw {name} change {raw:+.3f}; after adjustment ({label}) {adj:+.3f}, {ci_txt} includes zero; "
                f"{mix}. The change is not distinguishable from difficulty mix and sampling noise.")
    if abs(adj) < 0.5 * abs(raw):
        return (f"Raw {name} change {raw:+.3f} shrinks to {adj:+.3f} after adjustment ({label}, {ci_txt}); {mix}. "
                f"The change is largely associated with image difficulty, not necessarily annotator behaviour.")
    return (f"Raw {name} change {raw:+.3f} persists after adjustment ({label}: {adj:+.3f}, {ci_txt}); {mix}. "
            f"Consistent with a change in annotation behaviour (observational, not causal).")


def stratum_period_table(objects: pd.DataFrame, config: AnalysisConfig | None = None) -> pd.DataFrame:
    """Missing rate and mean IoU per annotator × period × size bucket (for plots)."""
    df = assign_periods(objects, config)
    if df.empty:
        return pd.DataFrame()
    ref = df[df.status.isin(["matched", "missing"])]
    out = ref.groupby(["cand_annotator", "period", "size_bucket"]).agg(
        n=("status", "size"), missing_rate=("status", lambda s: float((s == "missing").mean()))).reset_index()
    iou = df[df.status == "matched"].groupby(["cand_annotator", "period", "size_bucket"])["iou"].mean()
    return out.merge(iou.rename("mean_iou").reset_index(), how="left")


def edge_density(image_path: str | Path) -> float:
    """Fraction of Canny edge pixels – a simple visual-complexity proxy (OpenCV)."""
    import cv2  # local import keeps core import light

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return float("nan")
    edges = cv2.Canny(img, 100, 200)
    return float((edges > 0).mean())


def image_complexity(images: pd.DataFrame, reference_annotations: pd.DataFrame) -> pd.DataFrame:
    """Per-image complexity metadata: object count, small-object share, edge density (if file exists)."""
    g = reference_annotations.groupby("image_id")
    counts = g.size().rename("n_objects")
    small = g.apply(lambda d: float(((d.w * d.h) < 32**2).mean()), include_groups=False).rename("small_fraction")
    out = images[["image_id", "file_path"]].merge(counts, on="image_id", how="left").merge(
        small, on="image_id", how="left")
    out["n_objects"] = out["n_objects"].fillna(0).astype(int)
    out["edge_density"] = [edge_density(p) if isinstance(p, str) and Path(p).exists() else np.nan
                           for p in out["file_path"]]
    return out.drop(columns="file_path")
