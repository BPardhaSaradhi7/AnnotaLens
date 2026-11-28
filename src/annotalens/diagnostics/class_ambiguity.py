"""Class-boundary ambiguity discovery (O4).

A class pair is reported as *potentially ambiguous* when matched objects are
labelled with the two classes at least ``min_confusion_count`` times. For each pair
the module reports how many distinct annotator pairs and images are involved and
whether the evidence comes from genuine or simulated/corrupted annotations, since
injected confusion says nothing about real guideline ambiguity.
"""

from __future__ import annotations

import pandas as pd

from annotalens.config import AnalysisConfig
from annotalens.metrics.classification import confused_pairs, confusion_matrix, per_category_agreement


def ambiguity_report(objects: pd.DataFrame, config: AnalysisConfig | None = None) -> pd.DataFrame:
    """One row per confused class pair with evidence, provenance and a recommendation."""
    cfg = config or AnalysisConfig()
    cp = confused_pairs(objects, symmetric=True)
    cols = ["class_a", "class_b", "count", "confusion_pct", "n_images", "n_annotator_pairs",
            "repeated_images", "evidence_provenance", "ambiguous", "recommendation"]
    if cp.empty:
        return pd.DataFrame(columns=cols)
    matched = objects[objects.status == "matched"]
    dis = matched[~matched["class_match"].astype(bool)].copy()
    dis["key"] = dis.apply(lambda r: tuple(sorted((r.ref_category, r.cand_category))), axis=1)
    recs = []
    for row in cp.itertuples(index=False):
        sub = dis[dis["key"] == (row.class_a, row.class_b)]
        per_img = sub.groupby("image_id")["pair"].nunique()
        repeated = sorted(per_img[per_img >= 2].index.astype(int).tolist())
        srcs = set(sub["ref_source_type"].dropna()) | set(sub["cand_source_type"].dropna())
        if srcs & {"simulated", "corrupted"}:
            prov = "simulated/corrupted (injected confusion – not evidence of guideline ambiguity)"
        else:
            prov = "genuine independent annotations"
        n_pairs = int(sub["pair"].nunique())
        ambiguous = row.count >= cfg.min_confusion_count
        if not ambiguous:
            rec = "Insufficient evidence; monitor."
        elif prov.startswith("genuine"):
            rec = (f"'{row.class_a}' and '{row.class_b}' were confused {row.count} times across {n_pairs} annotator "
                   f"pair(s). Review the guideline definitions and visual examples distinguishing these classes; "
                   f"this indicates disagreement, not that the guideline is wrong.")
        else:
            rec = (f"Confusion between '{row.class_a}' and '{row.class_b}' ({row.count}) is consistent with the "
                   f"injected simulation settings; use it to validate detection of ambiguity, not as a "
                   f"guideline finding.")
        recs.append({"class_a": row.class_a, "class_b": row.class_b, "count": int(row.count),
                     "confusion_pct": row.confusion_pct, "n_images": len(row.images),
                     "n_annotator_pairs": n_pairs, "repeated_images": repeated,
                     "evidence_provenance": prov, "ambiguous": bool(ambiguous), "recommendation": rec})
    return pd.DataFrame(recs, columns=cols)


def category_diagnostics(objects: pd.DataFrame) -> pd.DataFrame:
    """Per-category agreement plus the class each category is most often confused with."""
    pc = per_category_agreement(objects)
    if pc.empty:
        return pc
    cm = confusion_matrix(objects)
    partners = []
    for cat in pc["category"]:
        if cat in cm.index:
            row = cm.loc[cat].drop(cat, errors="ignore")
            col = cm[cat].drop(cat, errors="ignore") if cat in cm.columns else row * 0
            tot = row.add(col, fill_value=0)
            partners.append(tot.idxmax() if len(tot) and tot.max() > 0 else None)
        else:
            partners.append(None)
    pc["most_confused_with"] = partners
    return pc
