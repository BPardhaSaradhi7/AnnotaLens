"""Comparison of clean vs noisy model results (O5).

Only reads result files produced by real training runs (``results_summary.json``
written by the Kaggle notebook, or Ultralytics ``results.csv``). Nothing is estimated
or filled in: variants without results are simply absent. Runs whose summary carries a
status other than ``completed`` are ignored.

Import contract (used by the dashboard's Model Impact → Results tab): any directory tree
containing ``**/results_summary.json`` files with at least ``variant``, ``noise_type``,
``rate`` and the metrics in :data:`METRICS`. ``variant == "clean"`` is the baseline.
``metrics_split`` says where the primary metrics come from ("test" = held-out test set);
when test-set rows exist, only they are compared. ``val_*`` fields are training-time
validation metrics, carried along separately and never used as the primary result.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["precision", "recall", "map50", "map50_95"]
VAL_METRICS = [f"val_{m}" for m in METRICS]          # training-time validation (monitoring only)
EXTRA = ["train_seconds", "best_epoch", "final_epoch", *VAL_METRICS]
NO_CHANGE_TOL = 1e-3   # |Δ| below this (absolute, metric units) is labelled "no change"
_ULTRA_COLS = {"metrics/precision(B)": "precision", "metrics/recall(B)": "recall",
               "metrics/mAP50(B)": "map50", "metrics/mAP50-95(B)": "map50_95"}


def load_results(results_dir: str | Path) -> pd.DataFrame:
    """One row per completed run, from ``results_summary.json`` (preferred) or ``results.csv``."""
    root = Path(results_dir)
    recs = []
    if not root.exists():
        return pd.DataFrame(columns=["variant", "noise_type", "rate", *METRICS])
    for summary in sorted(root.rglob("results_summary.json")):
        try:
            d = json.loads(summary.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if d.get("status", "completed") != "completed" or "variant" not in d:
            continue
        recs.append({"variant": d["variant"], "noise_type": d.get("noise_type"), "rate": d.get("rate", 0.0),
                     "seed": d.get("seed"), **{m: d.get(m) for m in METRICS}, **{e: d.get(e) for e in EXTRA},
                     "eval_weights": d.get("eval_weights"), "config_hash": d.get("config_hash"),
                     "metrics_split": d.get("metrics_split", "unspecified"),
                     "source": str(summary.relative_to(root))})
    if not recs:
        for csv in sorted(root.rglob("results.csv")):
            df = pd.read_csv(csv)
            df.columns = [c.strip() for c in df.columns]
            if df.empty:
                continue
            last = df.iloc[-1]
            folder = csv.parent
            seed = None
            if folder.name.startswith("seed_"):
                seed = int(folder.name.split("_", 1)[1]) if folder.name.split("_", 1)[1].isdigit() else None
                folder = folder.parent
            variant = folder.name
            try:
                rate = 0.0 if variant == "clean" else int(variant.rsplit("_", 1)[1]) / 100
            except (IndexError, ValueError):
                continue
            recs.append({"variant": variant, "noise_type": None if variant == "clean" else variant.rsplit("_", 1)[0],
                         "rate": rate, "seed": seed,
                         **{v: float(last[k]) for k, v in _ULTRA_COLS.items() if k in last},
                         "final_epoch": int(last["epoch"]) if "epoch" in last else None,
                         "eval_weights": "last epoch", "metrics_split": "validation (training log)",
                         "source": str(csv.relative_to(root))})
    return pd.DataFrame(recs)


def _direction(delta: float) -> str:
    if delta is None or delta != delta:
        return "n/a"
    if abs(delta) < NO_CHANGE_TOL:
        return "no change"
    return "improvement" if delta > 0 else "degradation"   # all four metrics: higher is better


def compare_to_baseline(results: pd.DataFrame) -> pd.DataFrame:
    """Absolute and relative change of each metric versus the clean baseline.

    Repeated runs (different training seeds) of one variant are averaged; ``n_runs`` and
    ``<metric>_std`` report how many runs exist and their spread (std is NaN for one run).
    ``direction_<metric>`` is "improvement" / "degradation" / "no change" (|Δ| < 0.001);
    with a single run per variant, small differences may be training noise.
    """
    if results.empty:
        return pd.DataFrame()
    if "metrics_split" in results and (results["metrics_split"] == "test").any():
        results = results[results["metrics_split"] == "test"]   # never mix test with validation metrics
    if "clean" not in set(results["variant"]):
        return pd.DataFrame()
    present = [m for m in METRICS if m in results]
    extra = [e for e in EXTRA if e in results]
    res = results.copy()
    for c in present + extra:
        res[c] = pd.to_numeric(res[c], errors="coerce")
    g = res.groupby(["variant", "noise_type", "rate"], dropna=False)
    out = g[present + extra].mean().reset_index()
    out["n_runs"] = g.size().values
    if "metrics_split" in res:
        out["metrics_split"] = g["metrics_split"].first().values
    for m in present:
        out[f"{m}_std"] = g[m].std(ddof=1).values
    base = out[out.variant == "clean"].iloc[0]
    for m in present:
        if pd.notna(base.get(m)):
            out[f"delta_{m}"] = out[m] - base[m]
            out[f"rel_{m}_pct"] = 100 * out[f"delta_{m}"] / base[m] if base[m] else np.nan
            out[f"direction_{m}"] = out[f"delta_{m}"].apply(_direction)
    out.loc[out.variant == "clean", [c for c in out.columns if c.startswith("direction_")]] = "baseline"
    return out.sort_values(["noise_type", "rate"], na_position="first").reset_index(drop=True)
