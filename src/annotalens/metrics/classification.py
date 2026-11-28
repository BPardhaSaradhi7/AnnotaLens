"""Classification agreement on matched object pairs."""

from __future__ import annotations

import pandas as pd

from annotalens.utils import safe_div


def confusion_matrix(objects: pd.DataFrame, categories: list[str] | None = None) -> pd.DataFrame:
    """Rows: reference class, columns: candidate class, values: matched-pair counts."""
    matched = objects[objects["status"] == "matched"]
    labels = categories or sorted(set(matched["ref_category"].dropna()) | set(matched["cand_category"].dropna()))
    if matched.empty:
        return pd.DataFrame(0, index=labels, columns=labels)
    cm = pd.crosstab(matched["ref_category"], matched["cand_category"])
    return cm.reindex(index=labels, columns=labels, fill_value=0).astype(int)


def class_agreement(objects: pd.DataFrame) -> float:
    matched = objects[objects["status"] == "matched"]
    return safe_div(int(matched["class_match"].astype(bool).sum()), len(matched))


def confused_pairs(objects: pd.DataFrame, symmetric: bool = True) -> pd.DataFrame:
    """Frequency of class-label disagreements among matched pairs.

    With ``symmetric=True`` the pair (Car, Truck) pools Car→Truck and Truck→Car.
    ``confusion_pct`` = confusions of the pair / matched objects whose reference class
    is either member of the pair (how often an object of these classes is disputed).
    """
    matched = objects[objects["status"] == "matched"]
    dis = matched[~matched["class_match"].astype(bool)]
    cols = ["class_a", "class_b", "count", "confusion_pct", "images"]
    if dis.empty:
        return pd.DataFrame(columns=cols)
    recs: dict[tuple[str, str], dict] = {}
    for _, row in dis.iterrows():
        a, b = row["ref_category"], row["cand_category"]
        key = tuple(sorted((a, b))) if symmetric else (a, b)
        rec = recs.setdefault(key, {"count": 0, "images": set()})
        rec["count"] += 1
        rec["images"].add(int(row["image_id"]))
    out = []
    for (a, b), rec in recs.items():
        members = {a, b} if symmetric else {a}
        denom = int(matched["ref_category"].isin(members).sum())
        out.append({"class_a": a, "class_b": b, "count": rec["count"],
                    "confusion_pct": 100 * safe_div(rec["count"], denom), "images": sorted(rec["images"])})
    return pd.DataFrame(out, columns=cols).sort_values("count", ascending=False).reset_index(drop=True)


def per_category_agreement(objects: pd.DataFrame) -> pd.DataFrame:
    """Class agreement, omission and IoU per reference category."""
    rows = []
    cats = sorted(set(objects["ref_category"].dropna()) | set(objects["cand_category"].dropna()))
    for cat in cats:
        ref_rows = objects[objects["ref_category"] == cat]
        matched = ref_rows[ref_rows["status"] == "matched"]
        missing = int((ref_rows["status"] == "missing").sum())
        extra = int(((objects["status"] == "extra") & (objects["cand_category"] == cat)).sum())
        rows.append({
            "category": cat, "n_ref": len(matched) + missing, "n_matched": len(matched),
            "class_agreement": safe_div(int(matched["class_match"].astype(bool).sum()), len(matched)),
            "mean_iou": float(matched["iou"].mean()) if len(matched) else float("nan"),
            "missing_rate": safe_div(missing, len(matched) + missing),
            "n_extra": extra,
        })
    return pd.DataFrame(rows)
