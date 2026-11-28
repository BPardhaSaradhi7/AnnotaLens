"""Resolve image IDs to image files on disk.

Mapping is always ``image_id → file_name`` (from the annotation file's ``images`` list)
``→ path``. Image IDs are never treated as file names: COCO IDs (e.g. 33109) and file
names (``000000033109.jpg``) are related only by convention, and other datasets differ.

Search order for each image:

1. an existing ``file_path`` on the image row, if the file exists;
2. ``<dir>/<file_name>`` for every search directory, in order:
   explicit ``search_dirs`` → ``image_root`` entries of manifests in ``data/manifests``
   → every ``data/processed/*/images`` and ``data/raw/*/images`` directory.

Resolved paths are absolute, so they do not depend on the working directory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from annotalens.config import MANIFEST_DIR, PROCESSED_DIR, PROJECT_ROOT, RAW_DIR
from annotalens.data.schemas import AnnotationStore


@dataclass
class ResolutionReport:
    resolved: int = 0
    already_valid: int = 0
    missing: list[str] = field(default_factory=list)   # file names not found
    search_dirs: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.resolved + self.already_valid + len(self.missing)


def _manifest_dirs(manifest_dir: Path) -> list[Path]:
    dirs = []
    if not manifest_dir.exists():
        return dirs
    for m in sorted(manifest_dir.glob("*.json")):
        try:
            root = json.loads(m.read_text(encoding="utf-8")).get("image_root")
        except (OSError, json.JSONDecodeError):
            continue
        if root:
            p = Path(root)
            dirs.append(p if p.is_absolute() else PROJECT_ROOT / p)
    return dirs


def default_search_dirs(manifest_dir: Path = MANIFEST_DIR) -> list[Path]:
    dirs = _manifest_dirs(manifest_dir)
    for base in (PROCESSED_DIR, RAW_DIR):
        if base.exists():
            dirs += sorted(p for p in base.glob("*/images") if p.is_dir())
    return dirs


def _existing(path) -> Path | None:
    if isinstance(path, str) and path:
        p = Path(path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.is_file():
            return p.resolve()
    return None


def resolve_image_paths(store: AnnotationStore, search_dirs: list[str | Path] | None = None,
                        include_defaults: bool = True) -> ResolutionReport:
    """Fill ``store.images['file_path']`` in place with absolute paths of existing files.

    Rows whose file cannot be found get ``file_path = None`` (never a stale or guessed path).
    """
    dirs: list[Path] = [Path(d) for d in (search_dirs or [])]
    if include_defaults:
        dirs += default_search_dirs()
    seen, ordered = set(), []
    for d in dirs:
        key = str(d.resolve()) if d.exists() else str(d)
        if key not in seen and d.is_dir():
            seen.add(key)
            ordered.append(d.resolve())
    report = ResolutionReport(search_dirs=[str(d) for d in ordered])
    paths = []
    for row in store.images.itertuples(index=False):
        hit = _existing(row.file_path)
        if hit is not None:
            report.already_valid += 1
            paths.append(str(hit))
            continue
        name = row.file_name if isinstance(row.file_name, str) else ""
        found = None
        if name:
            for d in ordered:
                cand = d / name
                if cand.is_file():
                    found = cand.resolve()
                    break
        if found is not None:
            report.resolved += 1
            paths.append(str(found))
        else:
            report.missing.append(name or f"<image {row.image_id} has no file_name>")
            paths.append(None)
    store.images["file_path"] = pd.Series(paths, index=store.images.index, dtype=object)
    return report


def image_record(store: AnnotationStore, image_id: int) -> pd.Series:
    """Image row for ``image_id``; raises ``KeyError`` if the ID is unknown."""
    rows = store.images[store.images["image_id"].astype(int) == int(image_id)]
    if rows.empty:
        raise KeyError(f"image_id {image_id} not in dataset")
    return rows.iloc[0]
