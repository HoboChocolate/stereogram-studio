"""Image loading, saving and small conversion helpers.

Everything inside the package works on BGR uint8 numpy arrays (OpenCV's native
layout).  Conversions to and from PIL/Qt happen only at the edges.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # Pillow >= 9.1
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except AttributeError:  # pragma: no cover
    RESAMPLE_LANCZOS = Image.LANCZOS

SUPPORTED_READ = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")


@dataclass
class LoadedImage:
    """A decoded image plus the provenance we need for ordering heuristics."""

    bgr: np.ndarray
    path: Optional[str] = None
    exif: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return os.path.basename(self.path) if self.path else "untitled"

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.bgr.shape[:2]
        return w, h

    def copy(self) -> "LoadedImage":
        return LoadedImage(self.bgr.copy(), self.path, dict(self.exif))


def read_exif(path: str) -> dict:
    """Pull the handful of EXIF fields we actually use. Never raises."""
    out: dict = {}
    try:
        with Image.open(path) as im:
            raw = im.getexif()
            if not raw:
                return out
            from PIL.ExifTags import TAGS

            for tag_id, value in raw.items():
                tag = TAGS.get(tag_id, tag_id)
                if tag in ("DateTimeOriginal", "DateTime", "DateTimeDigitized",
                           "Make", "Model", "FocalLength", "Orientation",
                           "ExposureTime", "FNumber", "ISOSpeedRatings"):
                    out[tag] = value
            # SubIFD often holds the real capture time
            try:
                sub = raw.get_ifd(0x8769)
                from PIL.ExifTags import TAGS as T2

                for tag_id, value in sub.items():
                    tag = T2.get(tag_id, tag_id)
                    if tag in ("DateTimeOriginal", "DateTimeDigitized",
                               "SubsecTimeOriginal", "ExposureTime"):
                        out.setdefault(tag, value)
            except Exception:
                pass
    except Exception:
        pass
    return out


def load(path: str) -> LoadedImage:
    """Load an image, honouring EXIF orientation."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        arr = np.array(im)
    if arr.ndim == 2:
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    else:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return LoadedImage(bgr=np.ascontiguousarray(bgr), path=path, exif=read_exif(path))


def save(bgr: np.ndarray, path: str, quality: int = 95) -> str:
    ext = os.path.splitext(path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if ext in (".jpg", ".jpeg"):
        cv2.imwrite(path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    elif ext == ".webp":
        cv2.imwrite(path, bgr, [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)])
    else:
        cv2.imwrite(path, bgr)
    return path


def to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def from_pil(im: Image.Image) -> np.ndarray:
    if im.mode != "RGB":
        im = im.convert("RGB")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def fit_width(bgr: np.ndarray, width: int) -> np.ndarray:
    """Resize so the image is exactly `width` px wide, preserving aspect."""
    h, w = bgr.shape[:2]
    if w == width:
        return bgr
    height = max(1, int(round(h * width / w)))
    interp = cv2.INTER_AREA if width < w else cv2.INTER_LANCZOS4
    return cv2.resize(bgr, (width, height), interpolation=interp)


def fit_within(bgr: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale >= 1.0:
        return bgr
    return cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)


def match_size(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Force two images to a common size (the smaller of the two)."""
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    if (ha, wa) == (hb, wb):
        return a, b
    w, h = min(wa, wb), min(ha, hb)
    ra = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    rb = cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA)
    return ra, rb
