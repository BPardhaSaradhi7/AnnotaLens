"""Image-ID → file resolution, missing-image fallback and box coordinate scaling."""

import numpy as np
import pytest
from PIL import Image

from annotalens.data.schemas import SourceType
from annotalens.ingestion.coco_loader import merge_stores, store_from_coco
from annotalens.ingestion.image_resolver import image_record, resolve_image_paths
from annotalens.visualization import render_image_annotations, scale_boxes

RED = "#ff0000"


def _coco(width=200, height=100):
    # IDs deliberately unrelated to file names (and a file name that *looks* like another ID).
    return {
        "images": [{"id": 33109, "file_name": "000000000007.jpg", "width": width, "height": height},
                   {"id": 7, "file_name": "street_scene.jpg", "width": width, "height": height},
                   {"id": 8, "file_name": "not_downloaded.jpg", "width": width, "height": height}],
        "categories": [{"id": 1, "name": "car"}],
        "annotations": [{"id": 1, "image_id": 33109, "category_id": 1, "bbox": [20, 10, 40, 30]},
                        {"id": 2, "image_id": 7, "category_id": 1, "bbox": [0, 0, 10, 10]},
                        {"id": 3, "image_id": 8, "category_id": 1, "bbox": [0, 0, 10, 10]}],
    }


def _write_img(path, size, color=(0, 0, 255)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


@pytest.fixture
def image_dir(tmp_path):
    d = tmp_path / "coco_subset" / "images"
    _write_img(d / "000000000007.jpg", (200, 100), (0, 0, 255))      # belongs to image_id 33109
    _write_img(d / "street_scene.jpg", (200, 100), (0, 255, 0))      # belongs to image_id 7
    return d


# ------------------------------------------------------------------ lookup
def test_lookup_uses_file_name_not_id(image_dir):
    store = store_from_coco(_coco())                    # no image_root, like the upload route
    assert store.images.file_path.isna().all()
    rep = resolve_image_paths(store, [image_dir], include_defaults=False)
    assert rep.resolved == 2 and rep.missing == ["not_downloaded.jpg"]
    assert image_record(store, 33109).file_path.endswith("000000000007.jpg")
    assert image_record(store, 7).file_path.endswith("street_scene.jpg")   # not 000000000007.jpg
    assert image_record(store, 8).file_path is None


def test_resolved_paths_are_absolute_and_existing_kept(image_dir, tmp_path):
    store = store_from_coco(_coco(), image_root=image_dir)
    assert all(p is None or __import__("os").path.isabs(p) for p in store.images.file_path)
    rep = resolve_image_paths(store, [tmp_path / "does_not_exist"], include_defaults=False)
    assert rep.already_valid == 2 and len(rep.missing) == 1


def test_stale_path_is_cleared(image_dir):
    store = store_from_coco(_coco(), image_root=image_dir)
    store.images.loc[store.images.image_id == 7, "file_path"] = str(image_dir / "deleted.jpg")
    resolve_image_paths(store, [image_dir], include_defaults=False)
    assert image_record(store, 7).file_path.endswith("street_scene.jpg")


def test_merge_prefers_row_with_path(image_dir):
    without = store_from_coco(_coco(), default_annotator="a", default_source_type=SourceType.HUMAN_INDEPENDENT)
    with_path = store_from_coco(_coco(), default_annotator="b", image_root=image_dir)
    merged = merge_stores([without, with_path])
    assert image_record(merged, 33109).file_path.endswith("000000000007.jpg")


def test_unknown_image_id_raises(image_dir):
    store = store_from_coco(_coco())
    with pytest.raises(KeyError):
        image_record(store, 999)


# ------------------------------------------------------------------ rendering
def test_render_overlays_on_correct_image(image_dir):
    store = store_from_coco(_coco(), image_root=image_dir)
    res = render_image_annotations(store, 33109, ["reference"], {"reference": RED})
    assert res.status == "ok" and res.message is None
    px = res.image.getpixel((5, 90))                  # outside the box → original image colour (blue)
    assert px[2] > 200 and px[0] < 60
    assert res.image.getpixel((20, 25))[0] > 200      # left edge of the box drawn in red


def test_missing_image_explicit_placeholder(image_dir):
    store = store_from_coco(_coco(), image_root=image_dir)
    res = render_image_annotations(store, 8, ["reference"], {"reference": RED})
    assert res.status == "missing" and "not_downloaded.jpg" in res.message
    assert res.image.size == (200, 100)


def test_unreadable_image(image_dir):
    (image_dir / "street_scene.jpg").write_bytes(b"not a jpeg")
    store = store_from_coco(_coco(), image_root=image_dir)
    res = render_image_annotations(store, 7, ["reference"], {"reference": RED})
    assert res.status == "unreadable"


# ------------------------------------------------------------------ scaling
def test_scale_boxes_independent_axes():
    out = scale_boxes(np.array([[20, 10, 40, 30]]), (200, 100), (100, 25))
    np.testing.assert_allclose(out, [[10, 2.5, 20, 7.5]])


def test_display_downscale(image_dir):
    store = store_from_coco(_coco(), image_root=image_dir)
    res = render_image_annotations(store, 33109, ["reference"], {"reference": RED}, max_side=100)
    assert res.image.size == (100, 50) and res.scale == (0.5, 0.5)
    assert res.image.getpixel((10, 12))[0] > 200      # box left edge moved from x=20 to x=10


def test_file_size_differs_from_recorded(tmp_path):
    d = tmp_path / "images"
    _write_img(d / "000000000007.jpg", (400, 200))    # file is 2x the recorded 200x100
    store = store_from_coco(_coco(), image_root=d)
    res = render_image_annotations(store, 33109, ["reference"], {"reference": RED})
    assert res.source_size == (400, 200) and res.scale == (2.0, 2.0)
    assert "rescaled" in res.message
    assert res.image.getpixel((40, 50))[0] > 200      # x=20 recorded → 40 displayed
