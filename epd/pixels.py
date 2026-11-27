"""Whole-slide pixel access: best pyramid level with downsample <= requested, white-composited RGB, INTER_AREA resize
(never upsampled beyond the native box)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


class WSI:
    def __init__(self, path: str):
        try:
            import openslide
            self._s = openslide.open_slide(path)
        except Exception:
            import tiffslide
            self._s = tiffslide.TiffSlide(path)

    @property
    def dimensions(self) -> tuple[int, int]:
        return tuple(int(v) for v in self._s.dimensions)

    def read_region(self, box, out_wh) -> np.ndarray:
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        ds_req = min(bw / out_wh[0], bh / out_wh[1])
        downs = [float(d) for d in self._s.level_downsamples]
        level = max([i for i, d in enumerate(downs) if d <= max(ds_req, 1.0)] or [0])
        d = downs[level]
        size = (max(1, int(np.ceil(bw / d))), max(1, int(np.ceil(bh / d))))
        rgba = np.asarray(self._s.read_region((x0, y0), level, size))
        if rgba.shape[-1] == 3:
            rgb = rgba.astype(np.uint8)
        else:
            a = rgba[..., 3:4].astype(np.float32) / 255.0
            rgb = (rgba[..., :3] * a + 255.0 * (1 - a)).astype(np.uint8)
        if (rgb.shape[1], rgb.shape[0]) != tuple(out_wh):
            rgb = cv2.resize(rgb, tuple(out_wh), interpolation=cv2.INTER_AREA)
        return rgb


def crop(wsi: WSI, box, max_side: int) -> np.ndarray:
    """Level-0 box [x0, y0, x1, y1) -> RGB image with longest side <= max_side."""
    w, h = wsi.dimensions
    x0, y0, x1, y1 = (int(math.floor(box[0])), int(math.floor(box[1])), int(math.ceil(box[2])), int(math.ceil(box[3])))
    x0, y0 = max(0, min(x0, w - 1)), max(0, min(y0, h - 1))
    x1, y1 = max(x0 + 1, min(x1, w)), max(y0 + 1, min(y1, h))
    bw, bh = x1 - x0, y1 - y0
    scale = min(1.0, max_side / max(bw, bh))
    ow, oh = max(1, int(round(bw * scale))), max(1, int(round(bh * scale)))
    img = wsi.read_region((x0, y0, x1, y1), (ow, oh))
    if img.shape[:2] != (oh, ow):
        raise RuntimeError(f"reader returned {img.shape[:2]} != {(oh, ow)}")
    return img


class Pixels:
    """Slide id -> WSI file. slides.json maps every id to [dataset, file name]; roots maps dataset -> image dir."""

    def __init__(self, slides_json: str | Path, roots: dict):
        self.files = json.loads(Path(slides_json).read_text())
        self.roots = {k: Path(v) for k, v in roots.items() if v}
        self._open: dict = {}

    def wsi(self, sid: str) -> WSI:
        if sid not in self._open:
            ds, name = self.files[sid]
            if ds not in self.roots:
                raise FileNotFoundError(f"no image root for dataset {ds} (slide {sid}); pass --{ds}-images")
            self._open[sid] = WSI(str(self.roots[ds] / name))
        return self._open[sid]

    def crop(self, sid: str, box, max_side: int) -> np.ndarray:
        return crop(self.wsi(sid), tuple(int(v) for v in box), max_side)
