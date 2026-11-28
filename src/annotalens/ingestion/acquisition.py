"""Dataset acquisition utilities: resumable downloads, integrity checks, COCO subset selection.

Nothing here runs automatically; downloads only happen when a caller (e.g.
``scripts/prepare_dataset.py``) is invoked explicitly.
"""

from __future__ import annotations

import shutil
import time
import zipfile
from pathlib import Path

import numpy as np

COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_ANNOTATIONS_BYTES = 252_907_541  # published size of annotations_trainval2017.zip
COCO_IMAGE_URL = "http://images.cocodataset.org/{split}/{file_name}"


class AcquisitionError(RuntimeError):
    pass


def check_free_space(path: str | Path, required_bytes: int, margin: float = 1.5) -> None:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(p).free
    if free < required_bytes * margin:
        raise AcquisitionError(f"Insufficient storage at {p}: {free / 1e9:.2f} GB free, "
                               f"{required_bytes * margin / 1e9:.2f} GB required (incl. margin).")


def download_file(url: str, dest: str | Path, retries: int = 4, timeout: int = 60, chunk: int = 1 << 20,
                  expected_bytes: int | None = None, progress: bool = True) -> Path:
    """Resumable HTTP download with retries. Writes to ``<dest>.part`` then renames."""
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_bytes is None or dest.stat().st_size == expected_bytes):
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, stream=True, timeout=timeout, headers=headers) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                total = int(r.headers.get("Content-Length", 0)) + (have if mode == "ab" else 0)
                done = have if mode == "ab" else 0
                with part.open(mode) as f:
                    for block in r.iter_content(chunk):
                        f.write(block)
                        done += len(block)
                        if progress and total:
                            print(f"\r  {dest.name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB", end="", flush=True)
                if progress:
                    print()
            break
        except Exception as exc:  # network errors → retry with backoff
            if attempt == retries:
                raise AcquisitionError(f"Download failed after {retries} attempts: {url} ({exc})") from exc
            wait = 2**attempt
            print(f"  retry {attempt}/{retries} in {wait}s: {exc}")
            time.sleep(wait)
    if expected_bytes is not None and part.exists() and part.stat().st_size != expected_bytes:
        raise AcquisitionError(f"Size mismatch for {dest.name}: {part.stat().st_size} != {expected_bytes}; "
                               f"re-run to resume.")
    part.replace(dest)
    return dest


def verify_zip(path: str | Path) -> None:
    try:
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()
    except zipfile.BadZipFile as exc:
        raise AcquisitionError(f"Corrupted archive {path}: {exc}. Delete it and download again.") from exc
    if bad:
        raise AcquisitionError(f"Corrupted member {bad} in {path}. Delete it and download again.")


def extract_member(zip_path: str | Path, member: str, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    with zipfile.ZipFile(zip_path) as zf:
        if member not in zf.namelist():
            raise AcquisitionError(f"{member} not in {zip_path}")
        target = out_dir / Path(member).name
        if not target.exists():
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return target


def verify_image(path: str | Path) -> bool:
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def select_subset(coco: dict, n_images: int, categories: list[str] | None = None, seed: int = 42,
                  min_objects: int = 1, max_objects: int = 15) -> dict:
    """Deterministically select a COCO subset.

    Keeps images with ``min_objects..max_objects`` non-crowd annotations of the chosen
    categories and no crowd regions of those categories. Only annotations of the chosen
    categories are retained; original IDs and values are preserved unchanged.
    """
    cats = coco["categories"]
    if categories:
        wanted = {c["id"] for c in cats if c["name"] in set(categories)}
        missing = set(categories) - {c["name"] for c in cats}
        if missing:
            raise ValueError(f"Unknown COCO categories: {sorted(missing)}")
    else:
        wanted = {c["id"] for c in cats}
    per_img: dict[int, list[dict]] = {}
    crowd: set[int] = set()
    for a in coco["annotations"]:
        if a["category_id"] not in wanted:
            continue
        if a.get("iscrowd"):
            crowd.add(a["image_id"])
        else:
            per_img.setdefault(a["image_id"], []).append(a)
    eligible = sorted(i for i, anns in per_img.items() if min_objects <= len(anns) <= max_objects and i not in crowd)
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(eligible, size=min(n_images, len(eligible)), replace=False).tolist())
    return {
        "info": {**coco.get("info", {}), "annotalens_subset": {"n_images": len(chosen), "seed": seed,
                                                               "categories": categories or "all"}},
        "licenses": coco.get("licenses", []),
        "images": [i for i in coco["images"] if i["id"] in chosen],
        "annotations": [a for i in sorted(chosen) for a in per_img[i]],
        "categories": [c for c in cats if c["id"] in wanted],
    }
