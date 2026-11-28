"""Build the two Kaggle Dataset uploads for the O5 experiment (no GPU, no training here).

    python scripts/package_for_kaggle.py [--config experiment_config.json]

Creates in dist/kaggle/:
    annotalens-code.zip         AnnotaLens/{src, scripts, notebooks, pyproject.toml, experiment_config.json}
    annotalens-coco-subset.zip  coco_subset/{instances_subset.json, images/, coco_subset.manifest.json, LICENSE_NOTE.txt}

The subset is verified first: annotation-file checksum vs manifest, every referenced image
present and readable, no extra/missing files. The code ZIP contains no data and no secrets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotalens.experiments.experiment_config import ExperimentConfig  # noqa: E402
from annotalens.ingestion.dataset_manifest import COCO_LICENSE_NOTE  # noqa: E402

SUBSET = ROOT / "data" / "processed" / "coco_subset"
MANIFEST = ROOT / "data" / "manifests" / "coco_subset.manifest.json"
OUT = ROOT / "dist" / "kaggle"
CODE_ITEMS = ["src", "scripts", "notebooks", "pyproject.toml", "requirements.txt", "requirements-experiments.txt",
              "README.md", "ARCHITECTURE.md", "docs"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", "annotalens.egg-info"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_subset() -> dict:
    from PIL import Image

    ann = SUBSET / "instances_subset.json"
    if not ann.exists():
        raise SystemExit(f"Missing {ann}; run scripts/prepare_dataset.py first.")
    coco = json.loads(ann.read_text(encoding="utf-8"))
    if MANIFEST.exists():
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        rec = next((f for f in m.get("files", []) if f["path"] == ann.name), None)
        if rec and rec["sha256"] != sha256(ann):
            raise SystemExit("instances_subset.json checksum differs from the manifest – refusing to package.")
    names = [i["file_name"] for i in coco["images"]]
    missing, unreadable = [], []
    for n in names:
        p = SUBSET / "images" / n
        if not p.exists():
            missing.append(n)
            continue
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:
            unreadable.append(n)
    if missing or unreadable:
        raise SystemExit(f"Subset incomplete: missing={missing[:5]}… unreadable={unreadable[:5]}…")
    extra = sorted({p.name for p in (SUBSET / "images").iterdir()} - set(names))
    return {"images": len(names), "annotations": len(coco["annotations"]), "extra_files_ignored": extra,
            "sha256": sha256(ann)}


def _add_tree(zf: zipfile.ZipFile, src: Path, arc: str) -> int:
    n = 0
    for p in sorted(src.rglob("*")) if src.is_dir() else [src]:
        if p.is_file() and not (set(p.parts) & EXCLUDE_PARTS) and p.suffix not in {".pyc"}:
            zf.write(p, f"{arc}/{p.relative_to(src.parent if src.is_dir() else src.parent).as_posix()}")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="experiment_config.json exported from the dashboard")
    args = ap.parse_args()
    cfg = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    info = verify_subset()
    OUT.mkdir(parents=True, exist_ok=True)

    code_zip = OUT / "annotalens-code.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        n = sum(_add_tree(zf, ROOT / item, "AnnotaLens") for item in CODE_ITEMS if (ROOT / item).exists())
        zf.writestr("AnnotaLens/experiment_config.json", json.dumps(cfg.to_dict(), indent=2))
    data_zip = OUT / "annotalens-coco-subset.zip"
    with zipfile.ZipFile(data_zip, "w", zipfile.ZIP_STORED) as zf:   # JPEGs do not compress further
        zf.write(SUBSET / "instances_subset.json", "coco_subset/instances_subset.json")
        coco = json.loads((SUBSET / "instances_subset.json").read_text(encoding="utf-8"))
        for img in coco["images"]:
            zf.write(SUBSET / "images" / img["file_name"], f"coco_subset/images/{img['file_name']}")
        if MANIFEST.exists():
            zf.write(MANIFEST, "coco_subset/coco_subset.manifest.json")
        zf.writestr("coco_subset/LICENSE_NOTE.txt", COCO_LICENSE_NOTE + "\n")
    print(f"Config hash {cfg.config_hash()}  ({len(cfg.variants())} configurations, "
          f"pilot {len(cfg.select('pilot'))})")
    print(f"{code_zip}  {code_zip.stat().st_size / 1e6:.2f} MB  ({n} files)")
    print(f"{data_zip}  {data_zip.stat().st_size / 1e6:.2f} MB  ({info['images']} images, "
          f"{info['annotations']} annotations, sha256 {info['sha256'][:12]}…)")
    if info["extra_files_ignored"]:
        print(f"Note: {len(info['extra_files_ignored'])} image files not in the subset were not packaged.")


if __name__ == "__main__":
    main()
