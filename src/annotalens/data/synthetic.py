"""Reproducible synthetic reference data and simulated annotators.

Everything produced here is labelled ``SourceType.SIMULATED`` (except reference boxes
taken from a real dataset, which keep their original provenance). Simulated
behaviour is *controlled ground truth* for validating the analysis methods – it is
never evidence about genuine human annotators.

Each :class:`SimulatedProfile` has stage-dependent parameters so that controlled
temporal drift can be injected: ``value(stage) = base + drift_per_stage * stage``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from annotalens.config import DEFAULT_SEED
from annotalens.data.preprocessing import clip_box, jitter_box, random_box, scale_box
from annotalens.data.schemas import AnnotationStore, AnnotatorRecord, DatasetInfo, SourceType
from annotalens.metrics.iou import iou_matrix

DEFAULT_CATEGORIES = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck", 17: "cat", 18: "dog"}
DEFAULT_CONFUSIONS = {"car": ["truck"], "truck": ["car", "bus"], "bus": ["truck"],
                      "bicycle": ["motorcycle"], "motorcycle": ["bicycle"], "cat": ["dog"], "dog": ["cat"]}


@dataclass
class SimulatedProfile:
    annotator_id: str
    description: str
    jitter_sd: float = 0.03                 # edge noise as a fraction of box size
    scale_bias: float = 1.0                 # multiplicative box-size bias
    scale_drift: float = 0.0                # change of scale_bias per stage
    omission_rate: float = 0.02
    omission_drift: float = 0.0
    small_object_omission_factor: float = 2.0   # small objects are omitted this many times more often
    extra_rate: float = 0.02                # expected extra boxes per reference object
    confusion_rate: float = 0.01
    confusion_drift: float = 0.0
    confusion_map: dict[str, list[str]] = field(default_factory=lambda: dict(DEFAULT_CONFUSIONS))
    coverage: float = 1.0                   # fraction of images assigned to this annotator
    image_order: str = "random"             # "random" | "increasing_difficulty"

    def at_stage(self, stage: int) -> dict:
        clamp = lambda v: float(np.clip(v, 0.0, 0.95))  # noqa: E731
        return {
            "scale": max(0.3, self.scale_bias + self.scale_drift * stage),
            "omission": clamp(self.omission_rate + self.omission_drift * stage),
            "confusion": clamp(self.confusion_rate + self.confusion_drift * stage),
        }


def default_profiles() -> list[SimulatedProfile]:
    """Three controlled annotator behaviours used for demonstrations and tests."""
    return [
        SimulatedProfile("annotator_A", "Simulated: relatively accurate; processes images in increasing "
                         "difficulty order (tests difficulty-aware drift analysis).",
                         jitter_sd=0.025, omission_rate=0.02, extra_rate=0.01, confusion_rate=0.01,
                         small_object_omission_factor=4.0, image_order="increasing_difficulty"),
        SimulatedProfile("annotator_B", "Simulated: systematic box expansion that grows over time.",
                         jitter_sd=0.04, scale_bias=1.10, scale_drift=0.05, omission_rate=0.03,
                         extra_rate=0.06, confusion_rate=0.02),
        SimulatedProfile("annotator_C", "Simulated: controlled class confusion (vehicle and animal pairs) "
                         "and omissions, both increasing over time.",
                         jitter_sd=0.035, omission_rate=0.05, omission_drift=0.04, extra_rate=0.02,
                         confusion_rate=0.10, confusion_drift=0.06),
    ]


def generate_reference(n_images: int = 60, seed: int = DEFAULT_SEED, categories: dict[int, str] | None = None,
                       image_size: tuple[int, int] = (640, 480), max_objects: int = 9) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic reference images and boxes → ``(images_df, boxes_df)``.

    Object counts vary per image (crowding), and sizes span COCO small/medium/large.
    Boxes overlapping an existing box with IoU > 0.3 are rejected for realism.
    """
    rng = np.random.default_rng(seed)
    cats = categories or DEFAULT_CATEGORIES
    cat_ids = list(cats)
    W, H = image_size
    images, boxes = [], []
    ann_id = 1
    for i in range(1, n_images + 1):
        images.append({"image_id": i, "file_name": f"synthetic_{i:05d}.jpg", "width": W, "height": H, "file_path": None})
        n_obj = int(rng.integers(1, max_objects + 1))
        placed: list[np.ndarray] = []
        attempts = 0
        while len(placed) < n_obj and attempts < 50 * n_obj:
            attempts += 1
            b = random_box(rng, W, H, min_side=12, max_side_fraction=0.45)
            if placed and iou_matrix(b, np.array(placed)).max() > 0.3:
                continue
            placed.append(b)
            cid = int(rng.choice(cat_ids))
            boxes.append({"annotation_id": ann_id, "image_id": i, "category_id": cid, "category_name": cats[cid],
                          "x": b[0], "y": b[1], "w": b[2], "h": b[3]})
            ann_id += 1
    return pd.DataFrame(images), pd.DataFrame(boxes)


def _difficulty(ref: pd.DataFrame, image_ids: list[int]) -> dict[int, float]:
    """Simple image difficulty proxy: object count + share of small objects."""
    out = {}
    for iid in image_ids:
        g = ref[ref.image_id == iid]
        small = float(((g.w * g.h) < 32**2).mean()) if len(g) else 0.0
        out[iid] = len(g) + 5 * small
    return out


def simulate_annotators(images: pd.DataFrame, reference: pd.DataFrame, categories: dict[int, str],
                        profiles: list[SimulatedProfile], n_stages: int = 4, seed: int = DEFAULT_SEED,
                        start_time: datetime | None = None, first_annotation_id: int | None = None
                        ) -> tuple[pd.DataFrame, dict[str, AnnotatorRecord]]:
    """Simulate each profile annotating the reference boxes.

    Returns ``(annotations_df, annotator_records)``; every simulated row carries
    ``source_type='simulated'``, a timestamp and a ``stage`` in ``[0, n_stages)``.
    """
    rng = np.random.default_rng(seed)
    name_to_id = {v: k for k, v in categories.items()}
    start = start_time or datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)
    dims = images.set_index("image_id")[["width", "height"]].to_dict("index")
    all_ids = sorted(images["image_id"].astype(int))
    difficulty = _difficulty(reference, all_ids)
    by_image = dict(tuple(reference.groupby("image_id")))
    next_id = first_annotation_id or int(reference["annotation_id"].max() if len(reference) else 0) + 1
    rows, records = [], {}

    for prof in profiles:
        n_assigned = max(1, int(round(prof.coverage * len(all_ids))))
        assigned = sorted(rng.choice(all_ids, size=n_assigned, replace=False).tolist())
        if prof.image_order == "increasing_difficulty":
            order = sorted(assigned, key=lambda i: (difficulty[i], i))
        else:
            order = list(rng.permutation(assigned))
        t = start
        img_ts, img_stage = {}, {}
        injected = {"class_flips": 0, "omissions": 0, "extras": 0}
        for pos, iid in enumerate(order):
            iid = int(iid)
            stage = min(pos * n_stages // len(order), n_stages - 1)
            day_start = start + timedelta(days=7 * stage)
            t = max(t + timedelta(minutes=float(rng.exponential(3.0)) + 0.5), day_start)
            img_ts[str(iid)], img_stage[str(iid)] = t.isoformat(), stage
            p = prof.at_stage(stage)
            W, H = dims[iid]["width"], dims[iid]["height"]
            g = by_image.get(iid, reference.iloc[0:0])
            for r in g.itertuples(index=False):
                small = r.w * r.h < 32**2
                p_omit = min(0.95, p["omission"] * (prof.small_object_omission_factor if small else 1.0))
                if rng.random() < p_omit:
                    injected["omissions"] += 1
                    continue
                box = jitter_box(np.array([r.x, r.y, r.w, r.h]), rng, prof.jitter_sd)
                box = clip_box(scale_box(box, p["scale"]), W, H)
                cname = r.category_name
                targets = [c for c in prof.confusion_map.get(cname, []) if c in name_to_id]
                if targets and rng.random() < p["confusion"]:
                    cname = str(rng.choice(targets))
                    injected["class_flips"] += 1
                rows.append(_row(next_id, iid, prof.annotator_id, name_to_id[cname], cname, box, t, stage))
                next_id += 1
            n_extra = int(rng.poisson(prof.extra_rate * max(len(g), 1)))
            for _ in range(n_extra):
                box = random_box(rng, W, H, min_side=12, max_side_fraction=0.3)
                cid = int(rng.choice(list(categories)))
                rows.append(_row(next_id, iid, prof.annotator_id, cid, categories[cid], box, t, stage))
                injected["extras"] += 1
                next_id += 1
        records[prof.annotator_id] = AnnotatorRecord(
            annotator_id=prof.annotator_id, annotator_type=SourceType.SIMULATED,
            profile_metadata={"simulated": True, "profile": asdict(prof), "seed": seed, "n_stages": n_stages,
                              "assigned_images": assigned, "image_timestamps": img_ts, "image_stages": img_stage,
                              "injected_counts": injected},
        )
    return pd.DataFrame(rows), records


def _row(aid, iid, annotator, cid, cname, box, t, stage) -> dict:
    return {"annotation_id": aid, "image_id": iid, "annotator_id": annotator, "category_id": cid,
            "category_name": cname, "x": float(box[0]), "y": float(box[1]), "w": float(box[2]), "h": float(box[3]),
            "timestamp": pd.Timestamp(t), "source_type": SourceType.SIMULATED.value, "stage": stage,
            "valid": True, "validation_note": None}


def generate_synthetic_store(n_images: int = 60, profiles: list[SimulatedProfile] | None = None, n_stages: int = 4,
                             seed: int = DEFAULT_SEED, include_reference: bool = True) -> AnnotationStore:
    """Fully synthetic multi-annotator dataset (reference + simulated annotators)."""
    images, ref = generate_reference(n_images=n_images, seed=seed)
    sim, records = simulate_annotators(images, ref, DEFAULT_CATEGORIES, profiles or default_profiles(),
                                       n_stages=n_stages, seed=seed + 1)
    frames = [sim]
    if include_reference:
        ref = ref.assign(annotator_id="reference", timestamp=pd.NaT, source_type=SourceType.SIMULATED.value,
                         stage=None, valid=True, validation_note=None)
        frames.insert(0, ref)
        records = {"reference": AnnotatorRecord(
            annotator_id="reference", annotator_type=SourceType.SIMULATED,
            profile_metadata={"simulated": True, "role": "synthetic ground truth",
                              "assigned_images": images["image_id"].astype(int).tolist()}), **records}
    ann = pd.concat(frames, ignore_index=True)
    ann["timestamp"] = pd.to_datetime(ann["timestamp"], utc=True)
    info = DatasetInfo(dataset_id=f"synthetic_seed{seed}", dataset_name=f"Synthetic demo (seed {seed})",
                       source="annotalens.data.synthetic", version="1.0", data_type=SourceType.SIMULATED,
                       description="SIMULATED multi-annotator data with controlled, known error injection.")
    return AnnotationStore(info=info, images=images, annotations=ann, categories=dict(DEFAULT_CATEGORIES),
                           annotators=records)


def simulate_on_store(reference_store: AnnotationStore, reference_annotator: str,
                      profiles: list[SimulatedProfile] | None = None, n_stages: int = 4,
                      seed: int = DEFAULT_SEED) -> AnnotationStore:
    """Add simulated annotators on top of a real reference store (e.g. a COCO subset).

    The reference keeps its original provenance; only the new annotators are simulated.
    """
    ref = reference_store.annotations_for(reference_annotator)
    sim, records = simulate_annotators(reference_store.images, ref, reference_store.categories,
                                       profiles or default_profiles(), n_stages=n_stages, seed=seed,
                                       first_annotation_id=int(reference_store.annotations["annotation_id"].max()) + 1)
    ann = pd.concat([reference_store.annotations, sim], ignore_index=True)
    ann["timestamp"] = pd.to_datetime(ann["timestamp"], utc=True)
    info = reference_store.info.model_copy(update={
        "dataset_id": reference_store.info.dataset_id + "_with_simulated",
        "dataset_name": reference_store.info.dataset_name + " + simulated annotators",
        "description": "Reference annotations (original provenance) plus SIMULATED annotators.",
    })
    return AnnotationStore(info=info, images=reference_store.images.copy(), annotations=ann,
                           categories=dict(reference_store.categories),
                           annotators={**reference_store.annotators, **records},
                           validation_issues=list(reference_store.validation_issues))
