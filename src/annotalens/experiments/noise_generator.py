"""Controlled annotation-noise generation for model-impact experiments (O5).

``apply_noise`` takes a COCO dictionary and returns a *new* dictionary (deep copy)
plus a per-change log. The input is never modified. Noise rates are experimental
settings, not measurements.

Noise types
-----------
``displacement``  shift box by a uniform offset of ±[0.1, max_shift] × box size per axis
``scale``         expand or contract box about its centre by factor 1 ± U[0.15, max_scale]
``class_flip``    replace label with a different category (uniform, or a confusion map)
``omission``      delete the annotation
``insertion``     add ``round(rate × N)`` random boxes with random categories

Rates ``r`` select ``round(r × N)`` annotations without replacement (exact counts).
Selection is *nested*: with the same seed, the changes at a lower rate are an exact subset
(same annotations, same magnitudes) of the changes at a higher rate, so dose-response
comparisons are not confounded by re-drawing which objects are corrupted.
Corrupted annotations are tagged ``source_type='corrupted'`` and carry a ``noise`` record.
This is a controlled simulation of label noise, not a model of real human annotators.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from annotalens.config import DEFAULT_SEED
from annotalens.data.preprocessing import clip_box, random_box, scale_box, shift_box

NOISE_TYPES = ("displacement", "scale", "class_flip", "omission", "insertion")


@dataclass(frozen=True)
class NoiseSpec:
    noise_type: str
    rate: float
    seed: int = DEFAULT_SEED
    max_shift: float = 0.3
    max_scale: float = 0.4

    def __post_init__(self) -> None:
        if self.noise_type not in NOISE_TYPES:
            raise ValueError(f"unknown noise type {self.noise_type!r}; choose from {NOISE_TYPES}")
        if not 0 <= self.rate <= 1:
            raise ValueError("rate must be in [0, 1]")

    @property
    def name(self) -> str:
        return f"{self.noise_type}_{int(round(self.rate * 100)):02d}"


def apply_noise(coco: dict, spec: NoiseSpec, confusion_map: dict[int, list[int]] | None = None) -> tuple[dict, list[dict]]:
    """Return ``(noisy_coco, change_log)`` for one noise specification."""
    rng = np.random.default_rng(spec.seed)
    out = copy.deepcopy(coco)
    anns = [a for a in out["annotations"] if not a.get("iscrowd")]
    dims = {img["id"]: (float(img["width"]), float(img["height"])) for img in out["images"]}
    cat_ids = [c["id"] for c in out["categories"]]
    n = len(anns)
    k = int(round(spec.rate * n))
    log: list[dict] = []
    # Nested design: one seeded permutation, first k entries. For a fixed seed the changes at
    # rate r1 are an exact subset (same annotations, same magnitudes) of those at r2 > r1.
    order = rng.permutation(n) if n else np.array([], dtype=int)
    chosen = order[:min(k, n)] if spec.noise_type != "insertion" else []

    if spec.noise_type == "omission":
        drop_ids = {anns[i]["id"] for i in chosen}
        log = [{"annotation_id": a["id"], "image_id": a["image_id"], "change": "omitted"}
               for a in anns if a["id"] in drop_ids]
        out["annotations"] = [a for a in out["annotations"] if a["id"] not in drop_ids]
    elif spec.noise_type == "insertion":
        next_id = max((a["id"] for a in out["annotations"]), default=0) + 1
        img_ids = list(dims)
        for _ in range(k):
            iid = int(rng.choice(img_ids))
            W, H = dims[iid]
            box = random_box(rng, W, H)
            cid = int(rng.choice(cat_ids))
            rec = {"id": next_id, "image_id": iid, "category_id": cid, "bbox": [float(v) for v in box],
                   "area": float(box[2] * box[3]), "iscrowd": 0, "source_type": "corrupted",
                   "noise": {"type": "insertion"}}
            out["annotations"].append(rec)
            log.append({"annotation_id": next_id, "image_id": iid, "change": "inserted", "category_id": cid})
            next_id += 1
    else:
        for i in chosen:
            a = anns[i]
            W, H = dims[a["image_id"]]
            old = list(a["bbox"])
            box = np.array(old, dtype=float)
            if spec.noise_type == "displacement":
                mags = rng.uniform(0.1, spec.max_shift, size=2) * rng.choice([-1, 1], size=2)
                box = clip_box(shift_box(box, mags[0] * box[2], mags[1] * box[3]), W, H)
                a["bbox"] = [float(v) for v in box]
                rec = {"change": "displaced", "old_bbox": old, "new_bbox": a["bbox"]}
            elif spec.noise_type == "scale":
                f = 1 + rng.choice([-1, 1]) * rng.uniform(0.15, spec.max_scale)
                box = clip_box(scale_box(box, f), W, H)
                a["bbox"] = [float(v) for v in box]
                rec = {"change": "scaled", "factor": float(f), "old_bbox": old, "new_bbox": a["bbox"]}
            else:  # class_flip
                options = (confusion_map or {}).get(a["category_id"]) or [c for c in cat_ids if c != a["category_id"]]
                new_c = int(rng.choice(options))
                rec = {"change": "class_flipped", "old_category_id": a["category_id"], "new_category_id": new_c}
                a["category_id"] = new_c
            a["area"] = float(a["bbox"][2] * a["bbox"][3])
            a["source_type"] = "corrupted"
            a["noise"] = {"type": spec.noise_type}
            log.append({"annotation_id": a["id"], "image_id": a["image_id"], **rec})

    out.setdefault("info", {})
    out["info"] = {**out["info"], "annotalens_noise": {"type": spec.noise_type, "rate": spec.rate,
                                                      "seed": spec.seed, "n_changes": len(log)}}
    return out, log


def coco_to_yolo_labels(coco: dict) -> dict[str, list[str]]:
    """COCO dict → {image file stem: YOLO label lines}. Class indices follow sorted category ids."""
    cat_index = {c["id"]: i for i, c in enumerate(sorted(coco["categories"], key=lambda c: c["id"]))}
    imgs = {img["id"]: img for img in coco["images"]}
    labels: dict[str, list[str]] = {img["file_name"].rsplit(".", 1)[0]: [] for img in coco["images"]}
    for a in coco["annotations"]:
        if a.get("iscrowd"):
            continue
        img = imgs[a["image_id"]]
        W, H = float(img["width"]), float(img["height"])
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        cx, cy = (x + w / 2) / W, (y + h / 2) / H
        line = f"{cat_index[a['category_id']]} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}"
        labels[img["file_name"].rsplit(".", 1)[0]].append(line)
    return labels
