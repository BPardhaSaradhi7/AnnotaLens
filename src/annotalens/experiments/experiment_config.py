"""Reproducible experiment configuration and dataset-variant materialisation (O5).

This is a **controlled simulation**: synthetic corruption of training labels, not a model
of real annotator behaviour.

Three-way image-level split, identical for all configurations::

    train  noisy labels (per variant)   used by train()
    val    clean labels (identical)     used by train() for monitoring / best.pt selection only
    test   clean labels (identical)     never seen by train(); final evaluation only

``build_variants`` writes::

    <out>/test_clean/{images,labels}/test/, data.yaml   held-out test set (final evaluation only)
    <out>/<variant>/labels/{train,val}/*.txt            YOLO labels (train noisy, val clean)
    <out>/<variant>/images/{train,val}/                 hard links of the shared images (no test images)
    <out>/<variant>/data.yaml                           training config: train + val keys only, no test
    <out>/<variant>/annotations_train.json, noise_log.json
    <out>/experiment_manifest.json                      split image IDs, hashes, class counts, variants

Integrity guarantees enforced here (assertions, not conventions):

* train, val and test are pairwise disjoint (image IDs and file names) and cover every image;
* noise touches only training annotations (checked against the change log);
* val and test labels are computed once from the clean source and identical for every variant;
* test images/labels are never written into a training variant directory;
* the clean source dictionary is never mutated.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from annotalens.config import DEFAULT_SEED
from annotalens.experiments.noise_generator import NOISE_TYPES, NoiseSpec, apply_noise, coco_to_yolo_labels

TEST_DIR_NAME = "test_clean"
EVAL_DIR_NAME = TEST_DIR_NAME   # backwards-compatible alias
SELECTION_ONLY_FIELDS = ("train_seeds", "pilot_rates")


@dataclass
class ExperimentConfig:
    name: str = "annotalens_noise_impact"
    model: str = "yolov8n.pt"            # same pretrained weights for every run
    epochs: int = 30
    imgsz: int = 640
    batch: int = 16
    seed: int = DEFAULT_SEED             # split + noise seed
    val_fraction: float = 0.15           # clean; training-time monitoring only
    test_fraction: float = 0.25          # clean; held out; source of the primary metrics
    noise_types: list[str] = field(default_factory=lambda: list(NOISE_TYPES))
    noise_rates: list[float] = field(default_factory=lambda: [0.05, 0.10, 0.20, 0.30])
    deterministic: bool = True
    train_seeds: list[int] = field(default_factory=lambda: [DEFAULT_SEED])   # repeated training runs
    pilot_rates: list[float] = field(default_factory=lambda: [0.30])         # pilot = clean + types × these
    eval_weights: str = "last"           # weights scored on test: "last" (fixed budget) | "best" (selected on val)
    patience: int | None = None          # None → epochs (early stopping disabled, identical budgets)
    workers: int = 2
    n_images: int = 150                  # used only when the subset must be downloaded
    categories: list[str] = field(default_factory=lambda: ["person", "bicycle", "car", "motorcycle", "bus", "truck"])

    def __post_init__(self) -> None:
        bad = set(self.noise_types) - set(NOISE_TYPES)
        if bad:
            raise ValueError(f"unknown noise types {sorted(bad)}")
        for r in list(self.noise_rates) + list(self.pilot_rates):
            if not 0 < r <= 1:
                raise ValueError(f"noise rate {r} must be in (0, 1]")
        if not 0 < self.val_fraction < 1 or not 0 < self.test_fraction < 1:
            raise ValueError("val_fraction and test_fraction must be in (0, 1)")
        if self.val_fraction + self.test_fraction > 0.8:
            raise ValueError("val_fraction + test_fraction must leave at least 20 % of images for training")
        if self.eval_weights not in ("last", "best"):
            raise ValueError("eval_weights must be 'last' or 'best'")
        if self.epochs < 1 or not self.train_seeds:
            raise ValueError("epochs must be ≥ 1 and train_seeds non-empty")
        self.noise_rates = sorted(set(float(r) for r in self.noise_rates))
        self.pilot_rates = sorted(set(float(r) for r in self.pilot_rates))
        names = [NoiseSpec(t, r).name for t in self.noise_types for r in self.noise_rates]
        if len(names) != len(set(names)):
            raise ValueError("noise rates collide after rounding to whole percent")

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        """Strict loader: unknown keys are an error (a typo must not silently fall back to a default)."""
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown experiment config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return asdict(self)

    def config_hash(self) -> str:
        """Hash of every setting that affects *how* a run is trained/evaluated.

        ``train_seeds`` and ``pilot_rates`` only decide *which* runs execute, so they are
        excluded: adding a seed in a later session must not invalidate completed runs.
        """
        d = self.to_dict()
        for k in SELECTION_ONLY_FIELDS:
            d.pop(k, None)
        return _sha(d)

    @property
    def effective_patience(self) -> int:
        return self.patience if self.patience is not None else self.epochs

    # ------------------------------------------------------------------ variants
    def variants(self) -> list[NoiseSpec | None]:
        """Full design: ``None`` (clean baseline) + every type × rate."""
        return [None] + [NoiseSpec(t, r, seed=self.seed) for t in self.noise_types for r in self.noise_rates]

    def pilot_variants(self) -> list[NoiseSpec | None]:
        """Clean + every noise type at ``pilot_rates ∩ noise_rates`` (highest design rate if empty).

        The pilot is always a subset of the full design, so pilot runs count towards it.
        """
        rates = [r for r in self.pilot_rates if r in self.noise_rates] or self.noise_rates[-1:]
        return [None] + [NoiseSpec(t, r, seed=self.seed) for t in self.noise_types for r in rates]

    def select(self, mode: str | list[str]) -> list[str]:
        """Variant names for ``"full"``, ``"pilot"`` or an explicit list of names (validated)."""
        full = [variant_name(v) for v in self.variants()]
        if mode == "full":
            return full
        if mode == "pilot":
            return [variant_name(v) for v in self.pilot_variants()]
        if isinstance(mode, (list, tuple)):
            bad = [m for m in mode if m not in full]
            if bad:
                raise ValueError(f"unknown variants {bad}; valid: {full}")
            return list(dict.fromkeys(mode))
        raise ValueError("mode must be 'full', 'pilot' or a list of variant names")


def variant_name(spec: NoiseSpec | None) -> str:
    return "clean" if spec is None else spec.name


SPLITS = ("train", "val", "test")


def split_images(coco: dict, val_fraction: float, test_fraction: float, seed: int
                 ) -> tuple[list[int], list[int], list[int]]:
    """Seeded, class-aware image-level split → ``(train_ids, val_ids, test_ids)``.

    Simplified iterative stratification (after Sechidis et al., 2011): images are assigned
    rarest-class first, each to the open split with the largest remaining demand for that
    class, so rare classes are spread over all splits instead of landing in one by chance.
    Split sizes are exactly ``round(f × N)`` for val and test. Ties are broken by a seeded
    permutation, so the split is fully reproducible.
    """
    rng = np.random.default_rng(seed)
    ids = [int(i) for i in rng.permutation(sorted(int(img["id"]) for img in coco["images"]))]
    n = len(ids)
    sizes = {"test": max(1, int(round(test_fraction * n))), "val": max(1, int(round(val_fraction * n)))}
    sizes["train"] = n - sizes["test"] - sizes["val"]
    if sizes["train"] < 1:
        raise ValueError("split leaves no training images")
    classes: dict[int, set] = {i: set() for i in ids}
    for a in coco["annotations"]:
        if a["image_id"] in classes and not a.get("iscrowd"):
            classes[a["image_id"]].add(a["category_id"])
    per_class: dict = {}
    for i in ids:
        for c in classes[i]:
            per_class[c] = per_class.get(c, 0) + 1
    demand = {s: {c: sizes[s] / n * k for c, k in per_class.items()} for s in sizes}
    capacity = dict(sizes)
    assigned: dict[str, list[int]] = {s: [] for s in sizes}
    remaining = list(ids)
    order = ["test", "val", "train"]   # deterministic final tie-break

    def place(img: int, cls) -> None:
        open_splits = [s for s in order if capacity[s] > 0]
        key = (lambda s: (demand[s][cls], capacity[s] / sizes[s], -order.index(s))) if cls is not None \
            else (lambda s: (capacity[s] / sizes[s], -order.index(s)))
        best = max(open_splits, key=key)
        assigned[best].append(img)
        capacity[best] -= 1
        for c in classes[img]:
            demand[best][c] -= 1
        remaining.remove(img)

    while remaining:
        counts: dict = {}
        for i in remaining:
            for c in classes[i]:
                counts[c] = counts.get(c, 0) + 1
        if not counts:
            for img in list(remaining):
                place(img, None)
            break
        rarest = min(counts, key=lambda c: (counts[c], c))
        for img in [i for i in remaining if rarest in classes[i]]:
            place(img, rarest)
    return sorted(assigned["train"]), sorted(assigned["val"]), sorted(assigned["test"])


def _subset(coco: dict, image_ids: list[int]) -> dict:
    keep = set(image_ids)
    return {**coco, "images": [i for i in coco["images"] if i["id"] in keep],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in keep]}


def _write_labels(labels: dict[str, list[str]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for stem, lines in labels.items():
        (folder / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def labels_sha(labels: dict[str, list[str]]) -> str:
    return _sha({k: labels[k] for k in sorted(labels)})


def _split_meta(sub: dict, labels: dict, cat_by_id: dict) -> dict:
    """Image IDs, counts, per-class counts and hashes of one clean split (for the manifest)."""
    anns = sub["annotations"]
    inst: dict[str, int] = {}
    imgs: dict[str, set] = {}
    for a in anns:
        name = cat_by_id[a["category_id"]]
        inst[name] = inst.get(name, 0) + 1
        imgs.setdefault(name, set()).add(a["image_id"])
    return {
        "image_ids": sorted(int(i["id"]) for i in sub["images"]),
        "n_images": len(sub["images"]), "n_annotations": len(anns),
        "class_instances": dict(sorted(inst.items())),
        "class_images": {k: len(v) for k, v in sorted(imgs.items())},
        "annotation_ids_sha": _sha(sorted(int(a["id"]) for a in anns)),
        "clean_annotations_sha": _sha(sorted(anns, key=lambda a: a["id"])),
        "yolo_label_sha": labels_sha(labels),
    }


def link_images(manifest: dict, image_dir: str | Path, variant_dir: str | Path, copy: bool = False,
                mode: str | None = None, splits: tuple[str, ...] = ("train", "val")) -> int:
    """Populate ``<variant>/images/<split>`` from the shared image directory.

    Training variants get ``("train", "val")`` (default). Only the held-out test directory
    gets ``("test",)``; test images are never linked into a training variant.

    Modes: ``hardlink`` (default on Kaggle: no extra storage, and the path stays inside the
    variant so Ultralytics finds the variant's labels), ``copy`` (portable fallback) and
    ``symlink``. Hard-link failures fall back to copying. Directory symlinks are never used:
    Ultralytics resolves them and would then read the wrong labels.
    """
    mode = mode or ("copy" if copy else "hardlink")
    n = 0
    for split in splits:
        files = manifest[f"{split}_files"]
        dest = Path(variant_dir) / "images" / split
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            src, dst = Path(image_dir) / f, dest / f
            if dst.exists():
                continue
            if not src.exists():
                raise FileNotFoundError(f"missing source image {src}")
            if mode == "hardlink":
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            elif mode == "copy":
                shutil.copy2(src, dst)
            elif mode == "symlink":
                dst.symlink_to(src.resolve())
            else:
                raise ValueError(f"unknown link mode {mode}")
            n += 1
    return n


def build_variants(clean_coco: dict, image_dir: str, out_dir: str | Path, cfg: ExperimentConfig,
                   names: list[str] | None = None) -> dict:
    """Materialise the held-out test set and the selected training variants; return the manifest.

    ``names`` restricts which variants are written (default: the full design). The manifest
    always describes the full design so that sessions running different subsets agree.
    """
    clean_before = _sha(clean_coco)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = dict(zip(SPLITS, split_images(clean_coco, cfg.val_fraction, cfg.test_fraction, cfg.seed)))
    parts = {k: set(v) for k, v in ids.items()}
    assert not (parts["train"] & parts["val"] or parts["train"] & parts["test"] or parts["val"] & parts["test"]), \
        "an image appears in more than one split"
    assert set().union(*parts.values()) == {int(i["id"]) for i in clean_coco["images"]}, "split misses images"
    subs = {k: _subset(clean_coco, ids[k]) for k in SPLITS}
    files = {k: [i["file_name"] for i in subs[k]["images"]] for k in SPLITS}
    assert len(set().union(*map(set, files.values()))) == sum(map(len, files.values())), \
        "a file name appears in more than one split"
    cat_by_id = {c["id"]: c["name"] for c in clean_coco["categories"]}
    cat_names = [c["name"] for c in sorted(clean_coco["categories"], key=lambda c: c["id"])]
    labels = {k: coco_to_yolo_labels(subs[k]) for k in SPLITS}
    val_sha, test_sha = labels_sha(labels["val"]), labels_sha(labels["test"])
    train_ann_ids = {int(a["id"]) for a in subs["train"]["annotations"]}

    def write_yaml(vdir: Path, variant: str, keys: dict, extra: dict) -> None:
        data_yaml = {"path": str(vdir.resolve()).replace("\\", "/"), **keys,
                     "names": dict(enumerate(cat_names)), "annotalens": {"variant": variant, **extra}}
        (vdir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    # Held-out test set. Ultralytics requires train/val keys; all three point at the test images
    # because this config is only ever passed to val(split="test"), never to train().
    tdir = out / TEST_DIR_NAME
    _write_labels(labels["test"], tdir / "labels" / "test")
    write_yaml(tdir, TEST_DIR_NAME, {"train": "images/test", "val": "images/test", "test": "images/test"},
               {"test_label_sha": test_sha, "purpose": "held-out final evaluation only; never passed to train()"})

    meta = {k: _split_meta(subs[k], labels[k], cat_by_id) for k in SPLITS}
    selected = set(names) if names is not None else None
    manifest = {
        "experiment": cfg.name, "nature": "controlled simulation of training-label noise",
        "config": cfg.to_dict(), "config_hash": cfg.config_hash(),
        "clean_source_sha": clean_before, "n_images": len(clean_coco["images"]),
        "n_annotations": len(clean_coco["annotations"]), "categories": cat_names,
        "split": {
            "method": "class-aware iterative stratification (image level)", "seed": cfg.seed,
            "fractions": {"train": round(1 - cfg.val_fraction - cfg.test_fraction, 4),
                          "val": cfg.val_fraction, "test": cfg.test_fraction},
            "pairwise_disjoint": True, "covers_all_images": True,
            "roles": {"train": "noisy labels per variant; used by train()",
                      "val": "clean; training-time monitoring and best.pt selection only",
                      "test": "clean; held out from training, selection and tuning; final evaluation only"},
            "classes_missing": {k: sorted(set(cat_names) - set(meta[k]["class_instances"])) for k in SPLITS},
            **meta,
        },
        "train_images": len(ids["train"]), "val_images": len(ids["val"]), "test_images": len(ids["test"]),
        "train_annotations": meta["train"]["n_annotations"], "val_annotations": meta["val"]["n_annotations"],
        "test_annotations": meta["test"]["n_annotations"],
        "val_label_sha": val_sha, "test_label_sha": test_sha, "test_dataset": TEST_DIR_NAME, "variants": [],
        "train_files": files["train"], "val_files": files["val"], "test_files": files["test"],
    }
    for spec in cfg.variants():
        vname = variant_name(spec)
        train, log = (subs["train"], []) if spec is None else apply_noise(subs["train"], spec)
        for e in log:   # noise may only ever touch training data
            assert e["image_id"] in parts["train"], f"noise touched non-training image {e['image_id']}"
            if e.get("change") != "inserted":
                assert e["annotation_id"] in train_ann_ids, "noise touched a non-training annotation"
        train_labels = coco_to_yolo_labels(train)
        entry = {"name": vname, "noise_type": spec.noise_type if spec else None,
                 "rate": spec.rate if spec else 0.0, "noise_seed": spec.seed if spec else None,
                 "n_changes": len(log), "n_train_annotations": len(train["annotations"]),
                 "train_label_sha": labels_sha(train_labels), "val_label_sha": val_sha, "test_label_sha": test_sha}
        manifest["variants"].append(entry)
        if selected is not None and vname not in selected:
            continue
        vdir = out / vname
        _write_labels(train_labels, vdir / "labels" / "train")
        _write_labels(labels["val"], vdir / "labels" / "val")
        (vdir / "annotations_train.json").write_text(json.dumps(train), encoding="utf-8")
        (vdir / "noise_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        write_yaml(vdir, vname, {"train": "images/train", "val": "images/val"},   # deliberately no test key
                   {k: entry[k] for k in ("noise_type", "rate", "noise_seed", "n_changes",
                                          "train_label_sha", "val_label_sha")})
    assert _sha(clean_coco) == clean_before, "clean source annotations were mutated"
    assert len({(v["val_label_sha"], v["test_label_sha"]) for v in manifest["variants"]}) == 1
    (out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
