"""Prepare a small COCO val2017 subset (explicit, opt-in downloads only).

Steps (each must be requested explicitly):
    python scripts/prepare_dataset.py --check
    python scripts/prepare_dataset.py --download-annotations          # ~253 MB zip, resumable
    python scripts/prepare_dataset.py --select 150 --categories person car truck bus bicycle motorcycle
    python scripts/prepare_dataset.py --download-images                # only the selected images (~25 MB / 150 imgs)

Outputs:
    data/raw/coco/annotations_trainval2017.zip, instances_val2017.json   (original, never modified)
    data/processed/coco_subset/instances_subset.json, images/            (subset)
    data/manifests/coco_subset.manifest.json

License: COCO annotations CC BY 4.0; images under Flickr terms (see manifest).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from annotalens.config import MANIFEST_DIR, PROCESSED_DIR, RAW_DIR  # noqa: E402
from annotalens.ingestion.acquisition import (COCO_ANNOTATIONS_BYTES, COCO_ANNOTATIONS_URL, COCO_IMAGE_URL,  # noqa: E402
                                              AcquisitionError, check_free_space, download_file, extract_member,
                                              select_subset, verify_image, verify_zip)
from annotalens.ingestion.coco_loader import load_coco  # noqa: E402
from annotalens.ingestion.dataset_manifest import COCO_LICENSE_NOTE, build_manifest, write_manifest  # noqa: E402

COCO_RAW = RAW_DIR / "coco"
SUBSET_DIR = PROCESSED_DIR / "coco_subset"
ZIP_PATH = COCO_RAW / "annotations_trainval2017.zip"
VAL_JSON = COCO_RAW / "instances_val2017.json"
SUBSET_JSON = SUBSET_DIR / "instances_subset.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report status and free space; download nothing")
    ap.add_argument("--download-annotations", action="store_true")
    ap.add_argument("--select", type=int, metavar="N", help="select N images from val2017")
    ap.add_argument("--categories", nargs="*", default=["person", "bicycle", "car", "motorcycle", "bus", "truck"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--download-images", action="store_true")
    args = ap.parse_args()
    try:
        if args.check or not any([args.download_annotations, args.select, args.download_images]):
            print(f"Free space: {shutil.disk_usage(Path.cwd()).free / 1e9:.1f} GB")
            for p in (ZIP_PATH, VAL_JSON, SUBSET_JSON):
                print(f"  {'OK ' if p.exists() else '-- '} {p}")
            print("No action requested. See --help.")
            return 0
        if args.download_annotations:
            check_free_space(COCO_RAW, COCO_ANNOTATIONS_BYTES * 3)
            download_file(COCO_ANNOTATIONS_URL, ZIP_PATH, expected_bytes=COCO_ANNOTATIONS_BYTES)
            verify_zip(ZIP_PATH)
            extract_member(ZIP_PATH, "annotations/instances_val2017.json", COCO_RAW)
            print(f"Extracted {VAL_JSON}")
        if args.select:
            if not VAL_JSON.exists():
                raise AcquisitionError("instances_val2017.json missing; run --download-annotations first")
            coco = json.loads(VAL_JSON.read_text(encoding="utf-8"))
            sub = select_subset(coco, args.select, args.categories, seed=args.seed)
            SUBSET_DIR.mkdir(parents=True, exist_ok=True)
            SUBSET_JSON.write_text(json.dumps(sub), encoding="utf-8")
            print(f"Subset: {len(sub['images'])} images, {len(sub['annotations'])} annotations → {SUBSET_JSON}")
        if args.download_images:
            sub = json.loads(SUBSET_JSON.read_text(encoding="utf-8"))
            img_dir = SUBSET_DIR / "images"
            check_free_space(img_dir, 250_000 * len(sub["images"]))
            failed = []
            for k, img in enumerate(sub["images"], 1):
                dest = img_dir / img["file_name"]
                if dest.exists() and verify_image(dest):
                    continue
                try:
                    download_file(COCO_IMAGE_URL.format(split="val2017", file_name=img["file_name"]), dest,
                                  progress=False)
                    if not verify_image(dest):
                        dest.unlink(missing_ok=True)
                        failed.append(img["file_name"])
                except AcquisitionError as exc:
                    failed.append(img["file_name"])
                    print(f"  failed: {exc}")
                print(f"\r  images {k}/{len(sub['images'])}", end="", flush=True)
            print(f"\nImages in {img_dir}; failed: {len(failed)}")
        if SUBSET_JSON.exists():
            store = load_coco(SUBSET_JSON, default_annotator="coco_reference", dataset_name="coco_val2017_subset",
                              source=COCO_ANNOTATIONS_URL, image_root=SUBSET_DIR / "images")
            store.info.license = COCO_LICENSE_NOTE
            m = build_manifest(store, files=[SUBSET_JSON], extra={"license": COCO_LICENSE_NOTE,
                                                                   "image_root": "data/processed/coco_subset/images",
                                                                   "selection_seed": args.seed})
            print(f"Manifest: {write_manifest(m, MANIFEST_DIR / 'coco_subset.manifest.json')}")
        return 0
    except (AcquisitionError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
