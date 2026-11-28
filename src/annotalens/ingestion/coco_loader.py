"""COCO JSON ingestion into the canonical :class:`AnnotationStore`.

Supported inputs
----------------
* Standard COCO detection JSON. All annotations are attributed to one annotator
  (``default_annotator``) with provenance ``default_source_type``. No annotator
  history or timestamps are invented.
* AnnotaLens multi-annotator COCO: standard COCO plus optional per-annotation fields
  ``annotator_id``, ``timestamp`` (ISO-8601), ``stage``, ``source_type`` and a top-level
  ``annotalens`` block with ``dataset`` and ``annotators`` metadata.

Original files are only read, never written.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from annotalens.data.schemas import AnnotationStore, AnnotatorRecord, DatasetInfo, SourceType
from annotalens.ingestion.dataset_validator import ValidationIssue, validate_coco


def read_json(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    try:
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p.name} is not valid JSON: {exc}") from exc


def store_from_coco(data: dict, *, dataset_name: str = "dataset", default_annotator: str = "reference",
                    default_source_type: SourceType = SourceType.ORIGINAL_REFERENCE, source: str = "unknown",
                    image_root: str | Path | None = None, bbox_tolerance: float = 1.0) -> AnnotationStore:
    """Convert a COCO dictionary into an :class:`AnnotationStore` (validating it first)."""
    issues, invalid_ids = validate_coco(data, bbox_tolerance=bbox_tolerance)
    if any(i.record_type == "dataset" and i.severity == "error" for i in issues):
        raise ValueError("; ".join(i.message for i in issues if i.record_type == "dataset"))

    meta = data.get("annotalens", {}) or {}
    dmeta = meta.get("dataset", {})
    data_type = SourceType(dmeta.get("data_type", default_source_type.value))
    info = DatasetInfo(
        dataset_id=str(dmeta.get("dataset_id", dataset_name)),
        dataset_name=str(dmeta.get("dataset_name", dataset_name)),
        source=str(dmeta.get("source", source)),
        version=str(dmeta.get("version", data.get("info", {}).get("version", "1.0"))),
        data_type=data_type,
        license=dmeta.get("license"),
        description=dmeta.get("description", data.get("info", {}).get("description")),
    )

    seen_img = set()
    img_rows = []
    for img in data["images"]:
        if not isinstance(img, dict) or "id" not in img or img["id"] in seen_img:
            continue
        seen_img.add(img["id"])
        fp = None
        if image_root is not None and img.get("file_name"):
            cand = Path(image_root) / img["file_name"]
            fp = str(cand.resolve()) if cand.is_file() else None
        img_rows.append({"image_id": int(img["id"]), "file_name": img.get("file_name", ""),
                         "width": img.get("width"), "height": img.get("height"), "file_path": fp})
    images = pd.DataFrame(img_rows)

    categories = {int(c["id"]): str(c.get("name", c["id"])) for c in data["categories"]
                  if isinstance(c, dict) and "id" in c}
    notes: dict[int, str] = {}
    for i in issues:
        if i.record_type == "annotation" and i.record_id is not None:
            try:
                key = int(i.record_id)
            except ValueError:
                continue
            notes[key] = (notes.get(key, "") + ("; " if key in notes else "") + i.message)

    rows = []
    for a in data["annotations"]:
        if not isinstance(a, dict) or "id" not in a:
            continue
        aid = a["id"]
        bbox = a.get("bbox") if isinstance(a.get("bbox"), (list, tuple)) and len(a.get("bbox")) == 4 else [None] * 4
        crowd = a.get("iscrowd") == 1
        try:
            x, y, w, h = (float(v) if v is not None else None for v in bbox)
        except (TypeError, ValueError):
            x = y = w = h = None
        rows.append({
            "annotation_id": int(aid) if isinstance(aid, (int, float)) else aid,
            "image_id": a.get("image_id"),
            "annotator_id": str(a.get("annotator_id", default_annotator)),
            "category_id": a.get("category_id"),
            "category_name": categories.get(a.get("category_id"), None),
            "x": x, "y": y, "w": w, "h": h,
            "timestamp": pd.to_datetime(a.get("timestamp"), utc=True, errors="coerce") if a.get("timestamp") else pd.NaT,
            "source_type": str(a.get("source_type", data_type.value)),
            "stage": a.get("stage"),
            "valid": (aid not in invalid_ids) and not crowd,
            "validation_note": notes.get(aid if isinstance(aid, int) else -1),
        })
    annotations = pd.DataFrame(rows)
    if annotations.empty:
        annotations = pd.DataFrame(columns=["annotation_id", "image_id", "annotator_id"])
    else:
        annotations["timestamp"] = pd.to_datetime(annotations["timestamp"], utc=True, errors="coerce")

    annotators: dict[str, AnnotatorRecord] = {}
    for rec in meta.get("annotators", []):
        annotators[str(rec["annotator_id"])] = AnnotatorRecord(
            annotator_id=str(rec["annotator_id"]),
            annotator_type=SourceType(rec.get("annotator_type", data_type.value)),
            profile_metadata=rec.get("profile_metadata", {}),
        )
    for aid in annotations.get("annotator_id", pd.Series(dtype=str)).dropna().unique():
        if aid not in annotators:
            src = annotations.loc[annotations["annotator_id"] == aid, "source_type"].iloc[0]
            annotators[aid] = AnnotatorRecord(annotator_id=aid, annotator_type=SourceType(src))
    # The default (single) annotator of a plain COCO file covers every image.
    has_annotator_field = any(isinstance(a, dict) and "annotator_id" in a for a in data["annotations"])
    if not has_annotator_field:
        if default_annotator not in annotators:
            annotators[default_annotator] = AnnotatorRecord(annotator_id=default_annotator, annotator_type=data_type)
        annotators[default_annotator].profile_metadata.setdefault("assigned_images", sorted(seen_img))

    return AnnotationStore(info=info, images=images, annotations=annotations,
                           categories=categories, annotators=annotators, validation_issues=issues)


def load_coco(path: str | Path, **kwargs) -> AnnotationStore:
    """Load a COCO JSON file. Keyword arguments are forwarded to :func:`store_from_coco`."""
    p = Path(path)
    kwargs.setdefault("dataset_name", p.stem)
    kwargs.setdefault("source", str(p.name))
    return store_from_coco(read_json(p), **kwargs)


def merge_stores(stores: list[AnnotationStore], dataset_name: str = "merged") -> AnnotationStore:
    """Combine several stores (e.g. a reference file plus one file per annotator).

    Images are united by ``image_id`` and must have identical dimensions. Colliding
    annotation IDs are re-numbered; the original ID is kept in ``original_annotation_id``.
    """
    if not stores:
        raise ValueError("No stores to merge")
    # Prefer the row that carries a resolved file path when the same image appears in several files.
    images = pd.concat([s.images for s in stores], ignore_index=True)
    images = (images.assign(_has_path=images["file_path"].notna())
              .sort_values("_has_path", ascending=False, kind="stable")
              .drop_duplicates("image_id", keep="first").drop(columns="_has_path").sort_values("image_id"))
    issues: list = []
    for s in stores:
        issues.extend(s.validation_issues)
    dims = pd.concat([s.images[["image_id", "width", "height"]] for s in stores]).drop_duplicates()
    for iid in dims[dims.duplicated("image_id", keep=False)]["image_id"].unique():
        issues.append(ValidationIssue("warning", "image", str(iid), "width/height",
                                      "Image dimensions differ between merged files"))
    categories: dict[int, str] = {}
    for s in stores:
        for cid, name in s.categories.items():
            if cid in categories and categories[cid] != name:
                issues.append(ValidationIssue("error", "category", str(cid), "name",
                                              f"Category id {cid} named '{categories[cid]}' and '{name}'"))
            categories.setdefault(cid, name)
    frames, used, next_id = [], set(), 1
    for s in stores:
        df = s.annotations.copy()
        df["original_annotation_id"] = df["annotation_id"]
        new_ids = []
        for aid in df["annotation_id"]:
            if aid in used:
                while next_id in used:
                    next_id += 1
                aid = next_id
            used.add(aid)
            new_ids.append(aid)
        df["annotation_id"] = new_ids
        frames.append(df)
    annotators = {}
    for s in stores:
        annotators.update(s.annotators)
    types = {s.info.data_type for s in stores}
    info = DatasetInfo(dataset_id=dataset_name, dataset_name=dataset_name,
                       source=" + ".join(s.info.source for s in stores),
                       data_type=types.pop() if len(types) == 1 else SourceType.SIMULATED
                       if SourceType.SIMULATED in types else stores[0].info.data_type,
                       description="Merged from: " + ", ".join(s.info.dataset_name for s in stores))
    return AnnotationStore(info=info, images=images.reset_index(drop=True),
                           annotations=pd.concat(frames, ignore_index=True), categories=categories,
                           annotators=annotators, validation_issues=issues)


def store_to_coco(store: AnnotationStore, annotator_id: str | None = None, include_invalid: bool = False) -> dict:
    """Export a store (or one annotator) back to COCO JSON, keeping AnnotaLens fields."""
    df = store.annotations if include_invalid else store.valid_annotations()
    if annotator_id is not None:
        df = df[df["annotator_id"] == annotator_id]
    anns = []
    for r in df.itertuples(index=False):
        rec = {"id": int(r.annotation_id), "image_id": int(r.image_id), "category_id": int(r.category_id),
               "bbox": [float(r.x), float(r.y), float(r.w), float(r.h)], "area": float(r.w * r.h), "iscrowd": 0,
               "annotator_id": r.annotator_id, "source_type": r.source_type}
        if pd.notna(r.timestamp):
            rec["timestamp"] = pd.Timestamp(r.timestamp).isoformat()
        if r.stage is not None and pd.notna(r.stage):
            rec["stage"] = int(r.stage)
        anns.append(rec)
    images = [{"id": int(r.image_id), "file_name": r.file_name, "width": float(r.width), "height": float(r.height)}
              for r in store.images.itertuples(index=False)]
    ann_ids = [annotator_id] if annotator_id else list(store.annotators)
    return {
        "info": {"description": store.info.description or store.info.dataset_name, "version": store.info.version},
        "images": images,
        "annotations": anns,
        "categories": [{"id": int(k), "name": v} for k, v in sorted(store.categories.items())],
        "annotalens": {
            "dataset": {**store.info.model_dump(mode="json")},
            "annotators": [store.annotators[a].model_dump(mode="json") for a in ann_ids if a in store.annotators],
        },
    }
