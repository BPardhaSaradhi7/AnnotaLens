"""Generate a reproducible synthetic multi-annotator dataset (SIMULATED data).

Usage:
    python scripts/generate_synthetic_data.py --images 60 --seed 42
    python scripts/generate_synthetic_data.py --reference data/processed/coco_subset/instances_subset.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from annotalens.config import MANIFEST_DIR, SYNTHETIC_DIR  # noqa: E402
from annotalens.data.synthetic import generate_synthetic_store, simulate_on_store  # noqa: E402
from annotalens.ingestion.coco_loader import load_coco, store_to_coco  # noqa: E402
from annotalens.ingestion.dataset_manifest import build_manifest, write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=int, default=60, help="number of synthetic images (ignored with --reference)")
    ap.add_argument("--stages", type=int, default=4, help="chronological annotation stages")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reference", type=Path, help="COCO JSON to use as reference instead of synthetic boxes")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.reference:
        ref = load_coco(args.reference, default_annotator="coco_reference")
        store = simulate_on_store(ref, "coco_reference", n_stages=args.stages, seed=args.seed)
        name = f"{args.reference.stem}_simulated_seed{args.seed}"
    else:
        store = generate_synthetic_store(n_images=args.images, n_stages=args.stages, seed=args.seed)
        name = f"synthetic_seed{args.seed}_n{args.images}"
    out = args.out or SYNTHETIC_DIR / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    import json

    out.write_text(json.dumps(store_to_coco(store), indent=1, default=str), encoding="utf-8")
    manifest = build_manifest(store, files=[out], extra={"generator": {"seed": args.seed, "stages": args.stages}})
    mpath = write_manifest(manifest, MANIFEST_DIR / f"{name}.manifest.json")
    print(f"Wrote {out}\nManifest {mpath}\n{store.summary()}")


if __name__ == "__main__":
    main()
