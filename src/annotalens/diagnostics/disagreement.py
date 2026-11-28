"""Explainable disagreement decomposition (§3.2).

Every non-trivial row of the object table becomes a typed *finding*:

=====================  ==========================================================
``localization``       matched pair with IoU < ``localization_iou_threshold``
``class_label``        matched pair with different category labels
``missing_object``     reference object absent from the candidate annotation
``extra_annotation``   candidate object with no reference counterpart
=====================  ==========================================================

A matched pair can yield both a ``localization`` and a ``class_label`` finding.
Images with more than one finding type are summarised by :func:`image_disagreement_summary`
(the "multiple disagreement types" case).
"""

from __future__ import annotations

import math

import pandas as pd

from annotalens.config import AnalysisConfig

FINDING_COLUMNS = [
    "finding_id", "image_id", "disagreement_type", "pair", "ref_annotator", "cand_annotator",
    "ref_annotation_id", "cand_annotation_id", "ref_category", "cand_category", "iou",
    "log_area_ratio", "match_margin", "explanation", "suggested_action", "provenance",
]

_ACTIONS = {
    "localization": "Compare both boxes on the image and confirm which extent follows the box-tightness guideline.",
    "class_label": "Inspect the object and confirm the correct category; check the class definitions involved.",
    "missing_object": "Check whether the object is present and meets the labelling criteria; add it if so.",
    "extra_annotation": "Check whether the box marks a real object that the reference omitted, or a spurious box.",
}


def _provenance(row: pd.Series) -> str:
    src = {row.get("ref_source_type"), row.get("cand_source_type")} - {None}
    if "corrupted" in src:
        return "includes experimentally corrupted annotation"
    if "simulated" in src:
        return "includes simulated annotation"
    return "genuine annotations"


def decompose(objects: pd.DataFrame, config: AnalysisConfig | None = None) -> pd.DataFrame:
    """Convert an object table into a typed, explained finding table."""
    cfg = config or AnalysisConfig()
    recs: list[dict] = []
    for row in objects.itertuples(index=False):
        r = row._asdict()
        base = {k: r.get(k) for k in ("image_id", "pair", "ref_annotator", "cand_annotator", "ref_annotation_id",
                                      "cand_annotation_id", "ref_category", "cand_category", "iou",
                                      "log_area_ratio", "match_margin")}
        base["provenance"] = _provenance(pd.Series(r))
        ra, ca = r["ref_annotator"], r["cand_annotator"]
        if r["status"] == "matched":
            if r["iou"] < cfg.localization_iou_threshold:
                ratio = math.exp(r["log_area_ratio"])
                size = ("larger" if ratio > 1 else "smaller")
                recs.append({**base, "disagreement_type": "localization",
                             "explanation": (f"Boxes from {ra} and {ca} overlap with IoU {r['iou']:.2f} "
                                             f"(< {cfg.localization_iou_threshold:.2f}); {ca}'s box is "
                                             f"{abs(ratio - 1) * 100:.0f}% {size} by area, centre offset "
                                             f"{r['center_offset']:.2f} of the box diagonal."),
                             "suggested_action": _ACTIONS["localization"]})
            if not bool(r["class_match"]):
                recs.append({**base, "disagreement_type": "class_label",
                             "explanation": (f"Same object (IoU {r['iou']:.2f}) labelled '{r['ref_category']}' "
                                             f"by {ra} and '{r['cand_category']}' by {ca}."),
                             "suggested_action": _ACTIONS["class_label"]})
        elif r["status"] == "missing":
            recs.append({**base, "disagreement_type": "missing_object",
                         "explanation": (f"{ra} annotated a '{r['ref_category']}' ({r['size_bucket']}, "
                                         f"{r['object_area']:.0f} px²) with no box from {ca} at IoU ≥ "
                                         f"{cfg.match_iou_threshold:.2f}."),
                         "suggested_action": _ACTIONS["missing_object"]})
        elif r["status"] == "extra":
            recs.append({**base, "disagreement_type": "extra_annotation",
                         "explanation": (f"{ca} drew a '{r['cand_category']}' box ({r['size_bucket']}) that "
                                         f"matches no box from {ra} (best overlap IoU {r['iou']:.2f})."),
                         "suggested_action": _ACTIONS["extra_annotation"]})
    df = pd.DataFrame(recs)
    if df.empty:
        return pd.DataFrame(columns=FINDING_COLUMNS)
    df.insert(0, "finding_id", [f"F{i + 1:05d}" for i in range(len(df))])
    return df[FINDING_COLUMNS]


def image_disagreement_summary(findings: pd.DataFrame) -> pd.DataFrame:
    """Per image: counts of each disagreement type and whether multiple types co-occur."""
    types = ["localization", "class_label", "missing_object", "extra_annotation"]
    if findings.empty:
        return pd.DataFrame(columns=["image_id", *types, "n_types", "multiple_types", "pairs_involved"])
    counts = pd.crosstab(findings["image_id"], findings["disagreement_type"]).reindex(columns=types, fill_value=0)
    counts["n_types"] = (counts[types] > 0).sum(axis=1)
    counts["multiple_types"] = counts["n_types"] > 1
    counts["pairs_involved"] = findings.groupby("image_id")["pair"].nunique()
    return counts.reset_index().sort_values(["n_types", "image_id"], ascending=[False, True]).reset_index(drop=True)
