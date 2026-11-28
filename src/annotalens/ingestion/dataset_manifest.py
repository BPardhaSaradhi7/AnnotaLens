"""Dataset manifests: provenance, file checksums, counts and licensing for every dataset."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from annotalens.data.schemas import AnnotationStore

COCO_LICENSE_NOTE = (
    "COCO annotations: Creative Commons Attribution 4.0 (CC BY 4.0), (c) COCO Consortium. "
    "Images: Flickr terms of use; each image carries its own license listed in the annotation file. "
    "Cite: Lin et al., 'Microsoft COCO: Common Objects in Context', ECCV 2014."
)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def build_manifest(store: AnnotationStore, files: list[str | Path] | None = None, extra: dict | None = None) -> dict:
    ann = store.annotations
    by_annotator = {
        a: {"type": store.annotators[a].annotator_type.value if a in store.annotators else None,
            "annotations": int((ann.annotator_id == a).sum())}
        for a in store.annotator_ids
    }
    return {
        "manifest_version": 1,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": store.info.model_dump(mode="json"),
        "summary": store.summary(),
        "annotators": by_annotator,
        "source_type_counts": ann["source_type"].value_counts().to_dict(),
        "files": [{"path": Path(f).name, "sha256": sha256_file(f), "bytes": Path(f).stat().st_size}
                  for f in (files or []) if Path(f).exists()],
        "validation": {"issues": len(store.validation_issues),
                       "errors": sum(1 for i in store.validation_issues if i.severity == "error")},
        **(extra or {}),
    }


def write_manifest(manifest: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return p
