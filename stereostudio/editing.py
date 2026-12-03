"""Deliberately basic photo editing -- the handful of adjustments a stereo
pair actually needs, and nothing more.

The one that matters most for stereo is `match_colour`: two frames shot
seconds apart often differ in exposure or white balance, and that mismatch
fights binocular fusion far more than people expect.  Everything here is
applied to both eyes identically unless noted.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class Adjustments:
    """A stack of edits, stored as values rather than baked pixels."""

    rotate_quarters: int = 0      # 0..3, multiples of 90 degrees
    straighten_deg: float = 0.0   # fine rotation, -15..15
    flip_h: bool = False
    flip_v: bool = False
    crop: tuple[float, float, float, float] | None = None  # x,y,w,h as 0..1

    brightness: float = 0.0       # -1..1
    contrast: float = 0.0         # -1..1
    saturation: float = 0.0       # -1..1
    warmth: float = 0.0           # -1..1  (blue <-> amber)
    gamma: float = 1.0            # 0.2..3
    sharpen: float = 0.0          # 0..1
    auto_levels: bool = False

    def is_identity(self) -> bool:
        d = asdict(self)
        ref = asdict(Adjustments())
        return d == ref


def apply(bgr: np.ndarray, adj: Adjustments) -> np.ndarray:
    """Run the whole stack. Geometry first, then tone."""
    out = bgr
    if adj.rotate_quarters % 4:
        out = np.rot90(out, -(adj.rotate_quarters % 4)).copy()
    if adj.flip_h:
        out = out[:, ::-1].copy()
    if adj.flip_v:
        out = out[::-1].copy()
    if abs(adj.straighten_deg) > 1e-3:
        out = _straighten(out, adj.straighten_deg)
    if adj.crop:
        out = _crop(out, adj.crop)

    out = tone(out, adj)
    return out


def _crop(bgr: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = bgr.shape[:2]
    x, y, cw, ch = box
    x0 = int(np.clip(x, 0, 1) * w)
    y0 = int(np.clip(y, 0, 1) * h)
    x1 = int(np.clip(x + cw, 0, 1) * w)
    y1 = int(np.clip(y + ch, 0, 1) * h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return bgr
    return bgr[y0:y1, x0:x1].copy()


def _straighten(bgr: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate a little and crop back to the largest clean rectangle."""
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    rot = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LANCZOS4,
                         borderMode=cv2.BORDER_REPLICATE)
    a = abs(np.radians(degrees))
    # Largest axis-aligned rectangle that fits inside a rotated rectangle.
    if w <= 0 or h <= 0:
        return rot
    sin_a, cos_a = abs(np.sin(a)), abs(np.cos(a))
    if min(w, h) <= 2 * sin_a * cos_a * max(w, h) or abs(sin_a - cos_a) < 1e-10:
        x = 0.5 * min(w, h)
        wr, hr = (x / sin_a, x / cos_a) if w >= h else (x / cos_a, x / sin_a)
    else:
        cos_2a = cos_a * cos_a - sin_a * sin_a
        wr = (w * cos_a - h * sin_a) / cos_2a
        hr = (h * cos_a - w * sin_a) / cos_2a
    wr, hr = int(max(8, wr)), int(max(8, hr))
    x0, y0 = (w - wr) // 2, (h - hr) // 2
    return rot[y0:y0 + hr, x0:x0 + wr].copy()


def tone(bgr: np.ndarray, adj: Adjustments) -> np.ndarray:
    out = bgr.astype(np.float32) / 255.0

    if adj.auto_levels:
        out = _auto_levels(out)

    if abs(adj.contrast) > 1e-3:
        c = 1.0 + float(adj.contrast)
        out = (out - 0.5) * c + 0.5
    if abs(adj.brightness) > 1e-3:
        out = out + float(adj.brightness) * 0.5
    out = np.clip(out, 0.0, 1.0)

    if abs(adj.gamma - 1.0) > 1e-3:
        out = np.power(out, 1.0 / max(0.05, float(adj.gamma)))

    if abs(adj.warmth) > 1e-3:
        k = float(adj.warmth) * 0.18
        out[..., 2] = np.clip(out[..., 2] * (1 + k), 0, 1)   # red
        out[..., 0] = np.clip(out[..., 0] * (1 - k), 0, 1)   # blue

    if abs(adj.saturation) > 1e-3:
        grey = out @ np.array([0.114, 0.587, 0.299], np.float32)
        out = np.clip(grey[..., None] + (out - grey[..., None]) * (1 + float(adj.saturation)), 0, 1)

    res = np.clip(out * 255.0, 0, 255).astype(np.uint8)

    if adj.sharpen > 1e-3:
        blur = cv2.GaussianBlur(res, (0, 0), 1.6)
        amount = float(np.clip(adj.sharpen, 0, 1)) * 1.2
        res = cv2.addWeighted(res, 1 + amount, blur, -amount, 0)
    return res


def _auto_levels(x: np.ndarray, clip_pct: float = 0.4) -> np.ndarray:
    out = x.copy()
    for c in range(out.shape[2]):
        lo, hi = np.percentile(out[..., c], [clip_pct, 100 - clip_pct])
        if hi - lo > 1e-4:
            out[..., c] = np.clip((out[..., c] - lo) / (hi - lo), 0, 1)
    return out


# ------------------------------------------------------- stereo-specific

def match_colour(reference: np.ndarray, target: np.ndarray,
                 strength: float = 1.0) -> np.ndarray:
    """Pull `target`'s colour statistics towards `reference`.

    Mean/standard-deviation transfer in LAB.  Subtle, reversible, and enough
    to fix the exposure drift between two hand-held frames.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0:
        return target
    ref = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)

    out = tgt.copy()
    for c in range(3):
        rm, rs = float(ref[..., c].mean()), float(ref[..., c].std())
        tm, ts = float(tgt[..., c].mean()), float(tgt[..., c].std())
        if ts < 1e-4:
            continue
        shifted = (tgt[..., c] - tm) * (rs / ts) + rm
        out[..., c] = tgt[..., c] * (1 - s) + shifted * s

    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def match_exposure_pair(left: np.ndarray, right: np.ndarray,
                        strength: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Meet in the middle, so neither eye is the one that gets altered."""
    s = float(np.clip(strength, 0, 1)) * 0.5
    return (match_colour(right, left, s), match_colour(left, right, s))
