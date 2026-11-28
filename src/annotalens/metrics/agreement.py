"""Object-level agreement between annotators (O2).

The central artefact is the *object table*: one row per object event produced by
matching a reference annotator against a candidate annotator on every image both
worked on. ``status`` is one of

* ``matched`` – boxes paired by class-agnostic Hungarian matching (IoU ≥ threshold)
* ``missing`` – reference object with no counterpart in the candidate set
* ``extra``   – candidate object with no counterpart in the reference set

Every downstream metric (localization, classification, profiles, drift, priority)
is computed from this table, so all numbers share a single definition.

Comparison modes
----------------
``reference``: each annotator is compared with a designated reference annotator
(e.g. original COCO labels). ``pairwise``: every unordered pair of annotators is
compared; the lexicographically first annotator acts as the reference, so
"missing"/"extra" are relative and symmetric in total.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from annotalens.config import COCO_MEDIUM_MAX_AREA, COCO_SMALL_MAX_AREA, AnalysisConfig
from annotalens.data.matching import match_boxes
from annotalens.data.schemas import AnnotationStore
from annotalens.metrics.iou import box_area, log_area_ratio, normalized_center_offset
from annotalens.utils import safe_div

OBJECT_TABLE_COLUMNS = [
    "pair", "ref_annotator", "cand_annotator", "image_id", "status",
    "ref_annotation_id", "cand_annotation_id",
    "ref_category_id", "ref_category", "cand_category_id", "cand_category",
    "iou", "class_match", "log_area_ratio", "center_offset", "match_margin",
    "object_area", "size_bucket", "image_ref_objects",
    "cand_timestamp", "cand_stage", "ref_source_type", "cand_source_type",
]


def size_bucket(area: float) -> str:
    """COCO size convention: small < 32², medium < 96², large otherwise."""
    if area < COCO_SMALL_MAX_AREA:
        return "small"
    if area < COCO_MEDIUM_MAX_AREA:
        return "medium"
    return "large"


def _boxes(df: pd.DataFrame) -> np.ndarray:
    return df[["x", "y", "w", "h"]].to_numpy(dtype=float) if len(df) else np.zeros((0, 4))


def _image_time(store: AnnotationStore, annotator: str, image_id: int, df: pd.DataFrame):
    """Time/stage at which ``annotator`` worked on ``image_id`` (None if unknown)."""
    rec = store.annotators.get(annotator)
    meta = rec.profile_metadata if rec else {}
    ts = meta.get("image_timestamps", {}).get(str(image_id)) or meta.get("image_timestamps", {}).get(image_id)
    st = meta.get("image_stages", {}).get(str(image_id), meta.get("image_stages", {}).get(image_id))
    if ts is None and len(df) and df["timestamp"].notna().any():
        ts = df["timestamp"].dropna().min()
    if st is None and len(df) and df["stage"].notna().any():
        st = df["stage"].dropna().min()
    return (pd.Timestamp(ts) if ts is not None else None), (int(st) if st is not None else None)


def compare_pair(store: AnnotationStore, ref_annotator: str, cand_annotator: str,
                 config: AnalysisConfig | None = None, image_ids: set[int] | None = None) -> pd.DataFrame:
    """Build the object table for one (reference, candidate) annotator pair.

    Only images worked on by *both* annotators are compared (``image_ids`` can narrow
    this further), so differences in assignment never masquerade as omissions.
    """
    cfg = config or AnalysisConfig()
    ann = store.valid_annotations()
    ref_all = ann[ann["annotator_id"] == ref_annotator]
    cand_all = ann[ann["annotator_id"] == cand_annotator]
    shared = store.image_ids_for(ref_annotator) & store.image_ids_for(cand_annotator)
    if image_ids is not None:
        shared &= set(image_ids)
    ref_src = store.source_type_of(ref_annotator)
    cand_src = store.source_type_of(cand_annotator)
    pair = f"{ref_annotator} vs {cand_annotator}"

    ref_groups = dict(tuple(ref_all.groupby("image_id"))) if len(ref_all) else {}
    cand_groups = dict(tuple(cand_all.groupby("image_id"))) if len(cand_all) else {}
    empty = ann.iloc[0:0]
    rows: list[dict] = []

    for image_id in sorted(shared):
        r = ref_groups.get(image_id, empty)
        c = cand_groups.get(image_id, empty)
        rb, cb = _boxes(r), _boxes(c)
        res = match_boxes(rb, cb, cfg.match_iou_threshold)
        c_time, c_stage = _image_time(store, cand_annotator, image_id, c)
        base = {
            "pair": pair, "ref_annotator": ref_annotator, "cand_annotator": cand_annotator,
            "image_id": int(image_id), "image_ref_objects": int(len(r)),
            "cand_timestamp": c_time, "cand_stage": c_stage,
            "ref_source_type": ref_src.value if ref_src else None,
            "cand_source_type": cand_src.value if cand_src else None,
        }
        if res.matches:
            ri = [m.ref_index for m in res.matches]
            ci = [m.cand_index for m in res.matches]
            lar = log_area_ratio(rb[ri], cb[ci])
            off = normalized_center_offset(rb[ri], cb[ci])
            areas = box_area(rb[ri])
        for k, m in enumerate(res.matches):
            rr, cc = r.iloc[m.ref_index], c.iloc[m.cand_index]
            rows.append({**base, "status": "matched",
                         "ref_annotation_id": int(rr.annotation_id), "cand_annotation_id": int(cc.annotation_id),
                         "ref_category_id": int(rr.category_id), "ref_category": rr.category_name,
                         "cand_category_id": int(cc.category_id), "cand_category": cc.category_name,
                         "iou": m.iou, "class_match": bool(rr.category_id == cc.category_id),
                         "log_area_ratio": float(lar[k]), "center_offset": float(off[k]),
                         "match_margin": m.margin, "object_area": float(areas[k]),
                         "size_bucket": size_bucket(float(areas[k]))})
        for i in res.unmatched_ref:
            rr = r.iloc[i]
            area = float(box_area(rb[i])[0])
            rows.append({**base, "status": "missing", "ref_annotation_id": int(rr.annotation_id),
                         "ref_category_id": int(rr.category_id), "ref_category": rr.category_name,
                         "object_area": area, "size_bucket": size_bucket(area)})
        for j in res.unmatched_cand:
            cc = c.iloc[j]
            area = float(box_area(cb[j])[0])
            best = float(res.iou[:, j].max()) if res.iou is not None and res.iou.shape[0] else 0.0
            rows.append({**base, "status": "extra", "cand_annotation_id": int(cc.annotation_id),
                         "cand_category_id": int(cc.category_id), "cand_category": cc.category_name,
                         "iou": best,  # best overlap with any reference box (< threshold or already taken)
                         "object_area": area, "size_bucket": size_bucket(area)})

    df = pd.DataFrame(rows, columns=OBJECT_TABLE_COLUMNS)
    df["class_match"] = df["class_match"].astype("object")
    return df


def comparison_pairs(store: AnnotationStore, mode: str = "pairwise",
                     reference_annotator: str | None = None) -> list[tuple[str, str]]:
    ids = store.annotator_ids
    if mode == "reference":
        if reference_annotator is None or reference_annotator not in ids:
            raise ValueError(f"reference annotator {reference_annotator!r} not found in {ids}")
        return [(reference_annotator, a) for a in ids if a != reference_annotator]
    if mode == "pairwise":
        return list(combinations(ids, 2))
    raise ValueError("mode must be 'reference' or 'pairwise'")


def compare_all(store: AnnotationStore, config: AnalysisConfig | None = None, mode: str = "pairwise",
                reference_annotator: str | None = None) -> pd.DataFrame:
    """Concatenated object table for every comparison pair."""
    frames = [compare_pair(store, r, c, config) for r, c in comparison_pairs(store, mode, reference_annotator)]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=OBJECT_TABLE_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def summarize(objects: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """Agreement statistics, optionally grouped (e.g. by ``pair``, ``image_id``, ``ref_category``).

    Definitions (undefined ratios are NaN, never 0):

    * ``n_ref`` = matched + missing, ``n_cand`` = matched + extra
    * ``mean_iou`` / ``median_iou`` over matched pairs
    * ``class_agreement`` = matched pairs with equal class / matched pairs
    * ``missing_rate`` = missing / n_ref, ``extra_rate`` = extra / n_cand
    * ``detection_agreement`` = 2·matched / (n_ref + n_cand)  (Dice/F1 of object sets)
    """
    def _one(g: pd.DataFrame) -> pd.Series:
        matched = g[g["status"] == "matched"]
        n_m = len(matched)
        n_miss = int((g["status"] == "missing").sum())
        n_extra = int((g["status"] == "extra").sum())
        n_ref, n_cand = n_m + n_miss, n_m + n_extra
        n_class_ok = int(matched["class_match"].astype(bool).sum()) if n_m else 0
        ious = matched["iou"].astype(float)
        return pd.Series({
            "n_ref": n_ref, "n_cand": n_cand, "n_matched": n_m, "n_missing": n_miss, "n_extra": n_extra,
            "n_class_disagree": n_m - n_class_ok,
            "mean_iou": float(ious.mean()) if n_m else np.nan,
            "median_iou": float(ious.median()) if n_m else np.nan,
            "class_agreement": safe_div(n_class_ok, n_m),
            "missing_rate": safe_div(n_miss, n_ref),
            "extra_rate": safe_div(n_extra, n_cand),
            "detection_agreement": safe_div(2 * n_m, n_ref + n_cand),
        })

    if objects.empty:
        cols = ["n_ref", "n_cand", "n_matched", "n_missing", "n_extra", "n_class_disagree", "mean_iou",
                "median_iou", "class_agreement", "missing_rate", "extra_rate", "detection_agreement"]
        return pd.DataFrame(columns=([by] if isinstance(by, str) else (by or [])) + cols)
    if by is None:
        return _one(objects).to_frame().T
    out = objects.groupby(by, dropna=False).apply(_one, include_groups=False).reset_index()
    for c in ("n_ref", "n_cand", "n_matched", "n_missing", "n_extra", "n_class_disagree"):
        out[c] = out[c].astype(int)
    return out


def annotator_summary(objects: pd.DataFrame) -> pd.DataFrame:
    """Per-annotator agreement, pooling every comparison the annotator took part in.

    In pairwise mode an annotator may be reference or candidate; "missing"/"extra"
    are re-expressed from the annotator's own perspective (an object the annotator
    lacks = ``omitted``; an object only the annotator drew = ``unique``).
    """
    if objects.empty:
        return pd.DataFrame()
    recs = []
    for a in sorted(set(objects["ref_annotator"]) | set(objects["cand_annotator"])):
        as_cand = objects[objects["cand_annotator"] == a]
        as_ref = objects[objects["ref_annotator"] == a]
        matched = pd.concat([as_cand[as_cand.status == "matched"], as_ref[as_ref.status == "matched"]])
        omitted = int((as_cand.status == "missing").sum() + (as_ref.status == "extra").sum())
        unique = int((as_cand.status == "extra").sum() + (as_ref.status == "missing").sum())
        own = len(matched) + unique
        others = len(matched) + omitted
        recs.append({
            "annotator": a, "comparisons": int(len(set(as_cand.pair) | set(as_ref.pair))),
            "images_compared": int(len(set(as_cand.image_id) | set(as_ref.image_id))),
            "n_matched": len(matched), "n_omitted": omitted, "n_unique": unique,
            "mean_iou": float(matched["iou"].mean()) if len(matched) else np.nan,
            "class_agreement": safe_div(int(matched["class_match"].astype(bool).sum()), len(matched)),
            "omission_rate": safe_div(omitted, others),
            "unique_rate": safe_div(unique, own),
        })
    return pd.DataFrame(recs)
