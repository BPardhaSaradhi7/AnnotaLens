"""Transparent, rule-based human-review prioritisation (§3.3).

For each image, six components in [0, 1] are computed from the pooled object table
(all comparison pairs that include the image):

==================  ===========================================================
``localization``    mean over matched pairs of max(0, (τ_loc − IoU) / τ_loc)
``class_label``     class-disagreeing matched pairs / matched pairs
``missing``         missing objects / reference objects
``extra``           extra objects / candidate objects
``uncertainty``     matched pairs with margin < ``ambiguity_margin`` / matched pairs
``recurrence``      comparison pairs with ≥1 disagreement / comparison pairs
==================  ===========================================================

``priority = Σ_k w_k · c_k / Σ_k w_k`` (weights from :class:`PriorityWeights`).
A component that is undefined for an image (e.g. no matched pairs) contributes 0 and
this is stated in the explanation. This is a heuristic ranking, not a learned model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from annotalens.config import AnalysisConfig
from annotalens.utils import nan_to, safe_div

COMPONENTS = ["localization", "class_label", "missing", "extra", "uncertainty", "recurrence"]


def _components(g: pd.DataFrame, cfg: AnalysisConfig) -> dict:
    matched = g[g.status == "matched"]
    n_m = len(matched)
    n_miss = int((g.status == "missing").sum())
    n_extra = int((g.status == "extra").sum())
    tau = cfg.localization_iou_threshold
    loc_def = np.clip((tau - matched["iou"].astype(float)) / tau, 0, None) if n_m else pd.Series(dtype=float)
    cls_bad = int((~matched["class_match"].astype(bool)).sum()) if n_m else 0
    unc = int((matched["match_margin"].astype(float) < cfg.ambiguity_margin).sum()) if n_m else 0

    def pair_disagrees(p: pd.DataFrame) -> bool:
        pm = p[p.status == "matched"]
        return bool((p.status != "matched").any() or (pm["iou"] < tau).any()
                    or (~pm["class_match"].astype(bool)).any())

    pairs = g.groupby("pair")
    n_pairs = pairs.ngroups
    n_pairs_dis = int(sum(pair_disagrees(p) for _, p in pairs))
    return {
        "localization": float(loc_def.mean()) if n_m else float("nan"),
        "class_label": safe_div(cls_bad, n_m),
        "missing": safe_div(n_miss, n_m + n_miss),
        "extra": safe_div(n_extra, n_m + n_extra),
        "uncertainty": safe_div(unc, n_m),
        "recurrence": safe_div(n_pairs_dis, n_pairs),
        "_counts": {"matched": n_m, "low_iou": int((matched["iou"] < tau).sum()) if n_m else 0,
                    "class_disagree": cls_bad, "missing": n_miss, "extra": n_extra, "uncertain": unc,
                    "pairs": n_pairs, "pairs_disagreeing": n_pairs_dis},
    }


def _explain(comp: dict, contrib: dict, cfg: AnalysisConfig) -> str:
    c = comp["_counts"]
    text = {
        "localization": f"{c['low_iou']} of {c['matched']} matched boxes below IoU {cfg.localization_iou_threshold:.2f}",
        "class_label": f"{c['class_disagree']} class-label disagreement(s)",
        "missing": f"{c['missing']} missing object(s)",
        "extra": f"{c['extra']} extra annotation(s)",
        "uncertainty": f"{c['uncertain']} ambiguous match(es)",
        "recurrence": f"disagreement in {c['pairs_disagreeing']} of {c['pairs']} annotator pair(s)",
    }
    ranked = [k for k, v in sorted(contrib.items(), key=lambda kv: -kv[1]) if v > 0]
    parts = [f"{text[k]} (+{contrib[k]:.3f})" for k in ranked[:4]]
    undefined = [k for k in COMPONENTS if np.isnan(comp[k])]
    s = "; ".join(parts) if parts else "no disagreement detected"
    if undefined:
        s += f". Not measurable (no matched pairs): {', '.join(undefined)}"
    return s


def prioritize(objects: pd.DataFrame, config: AnalysisConfig | None = None) -> pd.DataFrame:
    """Ranked image review queue with per-component scores and a textual reason."""
    cfg = config or AnalysisConfig()
    w = cfg.priority_weights.model_dump()
    w_total = sum(w.values())
    cols = ["rank", "image_id", "priority", *[f"c_{k}" for k in COMPONENTS], "n_pairs", "reason"]
    if objects.empty:
        return pd.DataFrame(columns=cols)
    recs = []
    for image_id, g in objects.groupby("image_id"):
        comp = _components(g, cfg)
        contrib = {k: w[k] * nan_to(comp[k]) / w_total for k in COMPONENTS}
        recs.append({"image_id": int(image_id), "priority": sum(contrib.values()),
                     **{f"c_{k}": comp[k] for k in COMPONENTS}, "n_pairs": comp["_counts"]["pairs"],
                     "reason": _explain(comp, contrib, cfg)})
    out = pd.DataFrame(recs).sort_values(["priority", "image_id"], ascending=[False, True]).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out[cols]
