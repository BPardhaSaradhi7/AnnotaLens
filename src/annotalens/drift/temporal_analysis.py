"""Temporal annotation drift analysis (O3).

Rows of the object table are assigned to chronological *periods* of the candidate
annotator: the recorded ``stage`` when present, otherwise equal-count quantile bins
of the annotation timestamp (per annotator). Without timestamps or stages no drift
analysis is possible and an empty result is returned – nothing is invented.

Early-vs-late tests (first vs last period), reported only when both periods have at
least ``min_observations`` relevant rows:

* IoU and log area ratio: two-sided Mann-Whitney U test.
* class disagreement, missing and extra rates: two-sided Fisher exact test.
* monotonic trend of IoU over periods: Spearman rank correlation.

p-values are Holm-adjusted across all tests in one call. A significant result is an
*observed change*; it is not by itself evidence of annotator drift (see
``difficulty_analysis`` for difficulty-mix controls).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from annotalens.config import AnalysisConfig
from annotalens.metrics.agreement import summarize
from annotalens.metrics.localization import localization_summary


def has_temporal_data(objects: pd.DataFrame) -> bool:
    return bool(objects["cand_stage"].notna().any() or objects["cand_timestamp"].notna().any())


def assign_periods(objects: pd.DataFrame, config: AnalysisConfig | None = None) -> pd.DataFrame:
    """Return a copy with an integer ``period`` column (NaN rows dropped)."""
    cfg = config or AnalysisConfig()
    df = objects.copy()
    df["period"] = np.nan
    for a, idx in df.groupby("cand_annotator").groups.items():
        sub = df.loc[idx]
        if sub["cand_stage"].notna().any():
            df.loc[idx, "period"] = sub["cand_stage"].astype(float)
        elif sub["cand_timestamp"].notna().any():
            ts = pd.to_datetime(sub["cand_timestamp"], utc=True)
            # rank images by time so all objects of one image share a period
            img_time = ts.groupby(sub["image_id"]).transform("min")
            ranks = img_time.rank(method="dense")
            n = int(min(cfg.n_periods, ranks.max()))
            df.loc[idx, "period"] = pd.qcut(ranks, q=n, labels=False, duplicates="drop").astype(float)
    df = df.dropna(subset=["period"])
    df["period"] = df["period"].astype(int)
    return df


def period_metrics(objects: pd.DataFrame, config: AnalysisConfig | None = None) -> pd.DataFrame:
    """Agreement and localization metrics per (candidate annotator, period)."""
    df = assign_periods(objects, config)
    if df.empty:
        return pd.DataFrame()
    agr = summarize(df, by=["cand_annotator", "period"])
    loc = localization_summary(df, by=["cand_annotator", "period"], config=config)
    out = agr.merge(loc[["cand_annotator", "period", "median_log_area_ratio", "area_ratio_median",
                         "frac_below_loc_threshold"]], on=["cand_annotator", "period"], how="left")
    out["class_disagreement_rate"] = 1 - out["class_agreement"]
    t = df.groupby(["cand_annotator", "period"])["cand_timestamp"].agg(["min", "max"]).reset_index()
    return out.merge(t.rename(columns={"min": "period_start", "max": "period_end"}),
                     on=["cand_annotator", "period"], how="left")


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm–Bonferroni step-down adjusted p-values (NaN entries are passed through)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    vals = p[ok]
    m = len(vals)
    if m == 0:
        return out.tolist()
    order = np.argsort(vals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * vals[i]))
        adj[i] = running
    out[ok] = adj
    return out.tolist()


def _rate_test(early: pd.Series, late: pd.Series) -> tuple[float, float, float]:
    """Fisher exact test on boolean series → (early_rate, late_rate, p)."""
    e1, e0 = int(early.sum()), int((~early).sum())
    l1, l0 = int(late.sum()), int((~late).sum())
    p = stats.fisher_exact([[e1, e0], [l1, l0]])[1] if (e1 + l1) and (e0 + l0) else 1.0
    return e1 / max(e1 + e0, 1), l1 / max(l1 + l0, 1), float(p)


def early_late_tests(objects: pd.DataFrame, config: AnalysisConfig | None = None) -> pd.DataFrame:
    """Statistical comparison of each annotator's first and last period."""
    cfg = config or AnalysisConfig()
    df = assign_periods(objects, cfg)
    cols = ["annotator", "metric", "early_period", "late_period", "n_early", "n_late", "early_value",
            "late_value", "change", "test", "statistic", "p_value", "p_adjusted", "significant", "statement"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    recs = []
    for a, g in df.groupby("cand_annotator"):
        p0, p1 = int(g.period.min()), int(g.period.max())
        if p0 == p1:
            continue
        e, l = g[g.period == p0], g[g.period == p1]
        em, lm = e[e.status == "matched"], l[l.status == "matched"]

        def add(metric, ne, nl, ev, lv, test, stat, p):
            recs.append({"annotator": a, "metric": metric, "early_period": p0, "late_period": p1, "n_early": ne,
                         "n_late": nl, "early_value": ev, "late_value": lv, "change": lv - ev, "test": test,
                         "statistic": stat, "p_value": p})

        for metric, col in (("mean_iou", "iou"), ("log_area_ratio", "log_area_ratio")):
            x, y = em[col].astype(float), lm[col].astype(float)
            if len(x) >= cfg.min_observations and len(y) >= cfg.min_observations:
                u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
                add(metric, len(x), len(y), x.mean(), y.mean(), "Mann-Whitney U", float(u), float(p))
        if len(em) >= cfg.min_observations and len(lm) >= cfg.min_observations:
            ev, lv, p = _rate_test(~em.class_match.astype(bool), ~lm.class_match.astype(bool))
            add("class_disagreement_rate", len(em), len(lm), ev, lv, "Fisher exact", np.nan, p)
        er, lr = e[e.status.isin(["matched", "missing"])], l[l.status.isin(["matched", "missing"])]
        if len(er) >= cfg.min_observations and len(lr) >= cfg.min_observations:
            ev, lv, p = _rate_test(er.status == "missing", lr.status == "missing")
            add("missing_rate", len(er), len(lr), ev, lv, "Fisher exact", np.nan, p)
        ec, lc = e[e.status.isin(["matched", "extra"])], l[l.status.isin(["matched", "extra"])]
        if len(ec) >= cfg.min_observations and len(lc) >= cfg.min_observations:
            ev, lv, p = _rate_test(ec.status == "extra", lc.status == "extra")
            add("extra_rate", len(ec), len(lc), ev, lv, "Fisher exact", np.nan, p)
        gm = g[g.status == "matched"]
        if len(gm) >= cfg.min_observations and gm.period.nunique() > 2:
            rho, p = stats.spearmanr(gm.period, gm.iou)
            add("iou_trend_spearman", len(gm), len(gm), np.nan, float(rho), "Spearman rho", float(rho), float(p))
    out = pd.DataFrame(recs, columns=[c for c in cols if c not in ("p_adjusted", "significant", "statement")])
    if out.empty:
        return pd.DataFrame(columns=cols)
    out["p_adjusted"] = holm_adjust(out["p_value"].tolist())
    out["significant"] = out["p_adjusted"] < cfg.significance_level
    out["statement"] = out.apply(_statement, axis=1)
    return out[cols]


def _statement(r: pd.Series) -> str:
    if r.metric == "iou_trend_spearman":
        core = f"IoU vs period rank correlation ρ={r.late_value:+.2f}"
    else:
        core = (f"{r.metric.replace('_', ' ')} changed from {r.early_value:.3f} (period {r.early_period}) to "
                f"{r.late_value:.3f} (period {r.late_period})")
    verdict = (f"statistically significant after Holm correction (p_adj={r.p_adjusted:.3g})" if r.significant
               else f"not significant (p_adj={r.p_adjusted:.3g})")
    return f"{r.annotator}: {core}; {verdict}. Observed change only – check difficulty mix before attributing to drift."
