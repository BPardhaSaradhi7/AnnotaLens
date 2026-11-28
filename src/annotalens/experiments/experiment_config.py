"""Reproducible experiment configuration and dataset-variant materialisation (O5).

``build_variants`` writes, for a clean COCO subset, one directory per variant::

    <out>/<variant>/labels/{train,val}/*.txt     YOLO labels (train labels noisy, val always clean)
    <out>/<variant>/annotations_train.json       COCO train annotations of this variant
    <out>/<variant>/noise_log.json               every injected change
    <out>/<variant>/data.yaml                    Ultralytics dataset config

Images are *not* copied; ``data.yaml`` points to a shared image directory. Validation
labels are always clean so that every model is evaluated against the same reference.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from annotalens.config import DEFAULT_SEED
from annotalens.experiments.noise_generator import NOISE_TYPES, NoiseSpec, apply_noise, coco_to_yolo_labels


@dataclass
class ExperimentConfig:
    name: str = "annotalens_noise_impact"
    model: str = "yolov8n.pt"
    epochs: int = 30
    imgsz: int = 640
    batch: int = 16
    seed: int = DEFAULT_SEED
    val_fraction: float = 0.2
    noise_types: list[str] = field(default_factory=lambda: list(NOISE_TYPES))
    noise_rates: list[float] = field(default_factory=lambda: [0.05, 0.10, 0.20, 0.30])
    deterministic: bool = True

    def variants(self) -> list[NoiseSpec | None]:
        """``None`` denotes the clean baseline."""
        return [None] + [NoiseSpec(t, r, seed=self.seed) for t in self.noise_types for r in self.noise_rates]

    def to_dict(self) -> dict:
        return asdict(self)


def split_images(coco: dict, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    ids = sorted(img["id"] for img in coco["images"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ids).tolist()
    n_val = max(1, int(round(val_fraction * len(ids))))
    return sorted(perm[n_val:]), sorted(perm[:n_val])


def _subset(coco: dict, image_ids: list[int]) -> dict:
    keep = set(image_ids)
    return {**coco, "images": [i for i in coco["images"] if i["id"] in keep],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in keep]}


def _write_labels(labels: dict[str, list[str]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for stem, lines in labels.items():
        (folder / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def link_images(manifest: dict, image_dir: str | Path, variant_dir: str | Path, copy: bool = False) -> int:
    """Populate ``<variant>/images/{train,val}`` with symlinks (or copies) of the shared images.

    Symlinks are used on Linux (Kaggle/Colab); ``copy=True`` is the Windows-safe fallback.
    """
    import shutil

    n = 0
    for split, files in (("train", manifest["train_files"]), ("val", manifest["val_files"])):
        dest = Path(variant_dir) / "images" / split
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            src, dst = Path(image_dir) / f, dest / f
            if dst.exists() or not src.exists():
                continue
            if copy:
                shutil.copy2(src, dst)
            else:
                dst.symlink_to(src.resolve())
            n += 1
    return n


def build_variants(clean_coco: dict, image_dir: str, out_dir: str | Path, cfg: ExperimentConfig) -> dict:
    """Materialise clean + noisy variants and return the experiment manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_ids, val_ids = split_images(clean_coco, cfg.val_fraction, cfg.seed)
    train_clean, val_clean = _subset(clean_coco, train_ids), _subset(clean_coco, val_ids)
    names = [c["name"] for c in sorted(clean_coco["categories"], key=lambda c: c["id"])]
    manifest = {"config": cfg.to_dict(), "train_images": len(train_ids), "val_images": len(val_ids),
                "clean_sha": _sha(clean_coco), "variants": []}
    for spec in cfg.variants():
        vname = "clean" if spec is None else spec.name
        vdir = out / vname
        train, log = (train_clean, []) if spec is None else apply_noise(train_clean, spec)
        # Ultralytics resolves labels by replacing 'images' with 'labels' in the image path,
        # so each variant gets its own images/ folder list files pointing to the shared images.
        _write_labels(coco_to_yolo_labels(train), vdir / "labels" / "train")
        _write_labels(coco_to_yolo_labels(val_clean), vdir / "labels" / "val")
        (vdir / "annotations_train.json").write_text(json.dumps(train), encoding="utf-8")
        (vdir / "noise_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        data_yaml = {"path": str(vdir.resolve()).replace("\\", "/"), "train": "images/train", "val": "images/val",
                     "names": dict(enumerate(names)),
                     "annotalens": {"variant": vname, "source_images": image_dir, "n_changes": len(log),
                                    "train_label_sha": _sha(train)}}
        (vdir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
        manifest["variants"].append({"name": vname, "noise_type": spec.noise_type if spec else None,
                                     "rate": spec.rate if spec else 0.0, "n_changes": len(log),
                                     "train_label_sha": data_yaml["annotalens"]["train_label_sha"]})
    manifest["train_files"] = [i["file_name"] for i in train_clean["images"]]
    manifest["val_files"] = [i["file_name"] for i in val_clean["images"]]
    (out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
