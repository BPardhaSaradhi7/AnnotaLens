"""Comparison of clean vs noisy model results (O5).

Only reads result files produced by real training runs (``results_summary.json``
written by the Kaggle notebook, or Ultralytics ``results.csv``). Nothing is estimated
or filled in: variants without results are simply absent.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

METRICS = ["precision", "recall", "map50", "map50_95"]
_ULTRA_COLS = {"metrics/precision(B)": "precision", "metrics/recall(B)": "recall",
               "metrics/mAP50(B)": "map50", "metrics/mAP50-95(B)": "map50_95"}


def load_results(results_dir: str | Path) -> pd.DataFrame:
    """Collect final metrics per variant from ``<dir>/<variant>/results_summary.json`` or ``results.csv``."""
    root = Path(results_dir)
    recs = []
    if not root.exists():
        return pd.DataFrame(columns=["variant", "noise_type", "rate", *METRICS])
    for summary in sorted(root.rglob("results_summary.json")):
        d = json.loads(summary.read_text(encoding="utf-8"))
        recs.append({"variant": d["variant"], "noise_type": d.get("noise_type"), "rate": d.get("rate", 0.0),
                     "seed": d.get("seed"), **{m: d.get(m) for m in METRICS},
                     "source": str(summary.relative_to(root))})
    if not recs:
        for csv in sorted(root.rglob("results.csv")):
            df = pd.read_csv(csv)
            df.columns = [c.strip() for c in df.columns]
            last = df.iloc[-1]
            variant = csv.parent.name
            recs.append({"variant": variant, "noise_type": None if variant == "clean" else variant.rsplit("_", 1)[0],
                         "rate": 0.0 if variant == "clean" else int(variant.rsplit("_", 1)[1]) / 100,
                         **{v: float(last[k]) for k, v in _ULTRA_COLS.items() if k in last},
                         "source": str(csv.relative_to(root))})
    return pd.DataFrame(recs)


def compare_to_baseline(results: pd.DataFrame) -> pd.DataFrame:
    """Absolute and relative change of each metric versus the clean baseline.

    Repeated runs (different training seeds) of one variant are averaged; ``n_runs`` and
    ``<metric>_std`` report how many runs exist and their spread (std is NaN for one run).
    """
    if results.empty or "clean" not in set(results["variant"]):
        return pd.DataFrame()
    present = [m for m in METRICS if m in results]
    g = results.groupby(["variant", "noise_type", "rate"], dropna=False)
    out = g[present].mean().reset_index()
    out["n_runs"] = g.size().values
    for m in present:
        out[f"{m}_std"] = g[m].std(ddof=1).values
    base = out[out.variant == "clean"].iloc[0]
    for m in METRICS:
        if m in out and pd.notna(base.get(m)):
            out[f"delta_{m}"] = out[m] - base[m]
            out[f"rel_{m}_pct"] = 100 * out[f"delta_{m}"] / base[m] if base[m] else float("nan")
    return out.sort_values(["noise_type", "rate"], na_position="first").reset_index(drop=True)
