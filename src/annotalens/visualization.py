"""Image + bounding-box rendering (UI-independent, testable).

Coordinate handling
-------------------
Annotation boxes are in the pixel space of the image size recorded in the annotation
file (``width``/``height``). The rendered image may differ (actual file size, display
down-scaling), so boxes are mapped with independent x/y factors:

``sx = display_w / recorded_w``,  ``sy = display_h / recorded_h``.

Boxes are drawn *after* resizing so line widths and labels stay legible.
If the image file is missing or unreadable, a clearly marked placeholder is returned
with ``status != "ok"`` – never a plain canvas that could pass for the real image.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from annotalens.data.schemas import AnnotationStore
from annotalens.ingestion.image_resolver import image_record


@dataclass
class RenderResult:
    image: Image.Image
    status: str                    # "ok" | "missing" | "unreadable"
    message: str | None
    file_path: str | None
    recorded_size: tuple[int, int]  # (w, h) from annotations
    source_size: tuple[int, int] | None  # (w, h) of the file on disk
    scale: tuple[float, float]       # (sx, sy) applied to annotation coordinates


def scale_boxes(boxes: np.ndarray, src_size: tuple[float, float], dst_size: tuple[float, float]) -> np.ndarray:
    """Map ``[x, y, w, h]`` boxes from ``src_size`` (w, h) pixel space to ``dst_size`` (w, h)."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    sx = dst_size[0] / float(src_size[0])
    sy = dst_size[1] / float(src_size[1])
    return b * np.array([sx, sy, sx, sy])


def _placeholder(w: int, h: int, text: str) -> Image.Image:
    img = Image.new("RGB", (w, h), (250, 240, 240))
    d = ImageDraw.Draw(img)
    step = max(12, min(w, h) // 20)
    for k in range(-h, w, step):                         # diagonal hatching = "no image"
        d.line([(k, 0), (k + h, h)], fill=(235, 205, 205), width=1)
    d.rectangle([0, 0, w - 1, h - 1], outline=(200, 60, 60), width=3)
    d.rectangle([8, 8, min(w - 8, 8 + 7 * len(text) + 12), 32], fill=(200, 60, 60))
    d.text((14, 14), text, fill="white")
    return img


def render_image_annotations(store: AnnotationStore, image_id: int, annotators: list[str],
                             colors: dict[str, str], highlight_ids: set[int] | None = None,
                             max_side: int = 900) -> RenderResult:
    row = image_record(store, image_id)
    rec_w, rec_h = int(row.width), int(row.height)
    path = row.file_path if isinstance(row.file_path, str) and row.file_path else None
    status, message, src_size, base = "ok", None, None, None
    if path is None:
        status = "missing"
        message = (f"Image file '{row.file_name}' for image_id {image_id} was not found. Boxes are drawn on a "
                   f"marked placeholder at the recorded size {rec_w}×{rec_h}.")
    else:
        try:
            with Image.open(path) as im:
                base = ImageOps.exif_transpose(im).convert("RGB")
            src_size = base.size
            if src_size != (rec_w, rec_h):
                message = (f"Image file is {src_size[0]}×{src_size[1]} but annotations record {rec_w}×{rec_h}; "
                           f"boxes were rescaled per axis.")
        except OSError as exc:
            status = "unreadable"
            message = f"Image file '{path}' could not be read ({exc}). Showing a marked placeholder."
    if base is None:
        base = _placeholder(rec_w, rec_h, f"IMAGE NOT AVAILABLE: {row.file_name}")
    # display size
    k = min(1.0, max_side / max(base.size))
    disp = base.resize((max(1, round(base.size[0] * k)), max(1, round(base.size[1] * k)))) if k < 1 else base.copy()
    sx, sy = disp.size[0] / rec_w, disp.size[1] / rec_h

    ann = store.valid_annotations()
    ann = ann[(ann.image_id.astype(int) == int(image_id)) & ann.annotator_id.isin(annotators)]
    draw = ImageDraw.Draw(disp)
    lw = max(2, round(min(disp.size) / 250))
    boxes = scale_boxes(ann[["x", "y", "w", "h"]].to_numpy(float), (rec_w, rec_h), disp.size) if len(ann) else []
    for r, (x, y, w, h) in zip(ann.itertuples(index=False), boxes):
        c = colors.get(r.annotator_id, "#000000")
        width = lw * 2 if highlight_ids and r.annotation_id in highlight_ids else lw
        draw.rectangle([x, y, x + w, y + h], outline=c, width=width)
        label = f"{r.category_name} ({r.annotator_id})"
        tw = draw.textlength(label)
        ty = max(0, y - 13)
        draw.rectangle([x, ty, x + tw + 4, ty + 13], fill=c)
        draw.text((x + 2, ty), label, fill="white")
    return RenderResult(disp, status, message, path, (rec_w, rec_h), src_size, (sx, sy))
