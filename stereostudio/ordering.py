"""Work out which of two photographs is the left eye and which is the right.

Several independent cues vote; the verdict is whichever side wins, with a
confidence the interface can show so the user knows when to double-check.

The cues, strongest first:

1. **Monocular depth agreement.**  A depth model tells us, for image A alone,
   which parts of the scene are near.  In a true left image, near things sit
   further *right* than they do in the right image, so horizontal disparity
   should rise with nearness.  Correlate the two and read off the sign.  This
   needs no assumptions about the scene at all.
2. **Occlusion geometry.**  Which side of a foreground object the hidden
   strips fall on (see `disparity.occlusion_side_vote`).  Also assumption-free,
   but noisier.
3. **Filename and EXIF.**  "_L"/"_R", "left"/"right", and capture order.
4. **Ground-plane prior.**  In most hand-held photographs the bottom of the
   frame is nearer than the top.  Weak, and the last resort.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from . import disparity as _disp
from .align import disparity_matches
from .imaging import LoadedImage

DepthFn = Callable[[np.ndarray], np.ndarray]

_LEFT_TOKENS = ("left", "lft", "_l", "-l", " l", "lh")
_RIGHT_TOKENS = ("right", "rgt", "_r", "-r", " r", "rh")


@dataclass
class Cue:
    name: str
    vote: float          # >0 means "A is the left eye", <0 means "A is the right"
    weight: float
    detail: str = ""

    @property
    def signed(self) -> float:
        return self.vote * self.weight


@dataclass
class OrderVerdict:
    a_is_left: bool
    confidence: float            # 0..1
    cues: list[Cue] = field(default_factory=list)

    @property
    def summary(self) -> str:
        who = "first image is the LEFT eye" if self.a_is_left else "first image is the RIGHT eye"
        return f"{who} ({self.confidence * 100:.0f}% confident)"

    def explain(self) -> str:
        lines = [self.summary]
        for c in sorted(self.cues, key=lambda c: -abs(c.signed)):
            if c.weight == 0:
                continue
            side = "left" if c.vote > 0 else ("right" if c.vote < 0 else "—")
            lines.append(f"  · {c.name}: points {side}  ({c.detail})")
        return "\n".join(lines)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 8:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if denom == 0:
        return 0.0
    return float((rx * ry).sum() / denom)


def _filename_cue(a: Optional[str], b: Optional[str]) -> Cue:
    if not a or not b:
        return Cue("filename", 0.0, 0.0, "no filenames")
    sa = os.path.splitext(os.path.basename(a))[0].lower()
    sb = os.path.splitext(os.path.basename(b))[0].lower()

    def score(stem: str) -> int:
        # Only trust an L/R token at a word boundary, so "flower" is not "left".
        s = 0
        if re.search(r"(^|[^a-z])(l|lt|lft|left)([^a-z]|$)", stem):
            s += 1
        if re.search(r"(^|[^a-z])(r|rt|rgt|right)([^a-z]|$)", stem):
            s -= 1
        return s

    va, vb = score(sa), score(sb)
    if va > 0 and vb < 0:
        return Cue("filename", 1.0, 1.6, f"'{sa}' vs '{sb}'")
    if va < 0 and vb > 0:
        return Cue("filename", -1.0, 1.6, f"'{sa}' vs '{sb}'")

    # Fall back to a trailing number: lower number was usually shot first.
    na = re.findall(r"(\d+)", sa)
    nb = re.findall(r"(\d+)", sb)
    if na and nb and sa[:len(sa) - len(na[-1])] == sb[:len(sb) - len(nb[-1])]:
        if int(na[-1]) != int(nb[-1]):
            # Shooting order alone does not say which eye; very weak prior that
            # people step left-to-right.
            vote = 1.0 if int(na[-1]) < int(nb[-1]) else -1.0
            return Cue("filename", vote, 0.25, f"sequence {na[-1]} vs {nb[-1]}")
    return Cue("filename", 0.0, 0.0, "no L/R marker")


def _exif_cue(a: dict, b: dict) -> Cue:
    ta = a.get("DateTimeOriginal") or a.get("DateTime")
    tb = b.get("DateTimeOriginal") or b.get("DateTime")
    if not ta or not tb or ta == tb:
        return Cue("capture time", 0.0, 0.0, "no usable timestamps")
    # Shot first is, by weak convention, the left of a cha-cha pair.
    vote = 1.0 if str(ta) < str(tb) else -1.0
    return Cue("capture time", vote, 0.25, f"{ta} vs {tb}")


def _depth_cue(a_bgr: np.ndarray, pts_a: np.ndarray, dx: np.ndarray,
               depth_fn: Optional[DepthFn]) -> Cue:
    if depth_fn is None or len(pts_a) < 12:
        return Cue("depth agreement", 0.0, 0.0, "depth model unavailable")
    try:
        d = depth_fn(a_bgr)
    except Exception as exc:  # pragma: no cover
        return Cue("depth agreement", 0.0, 0.0, f"model error: {exc}")
    if d is None:
        return Cue("depth agreement", 0.0, 0.0, "depth model unavailable")

    h, w = d.shape[:2]
    xs = np.clip(pts_a[:, 0].round().astype(int), 0, w - 1)
    ys = np.clip(pts_a[:, 1].round().astype(int), 0, h - 1)
    nearness = d[ys, xs].astype(np.float64)
    # If every match landed at the same depth there is nothing to correlate
    # against, and the "correlation" would be pure noise with a confident sign.
    spread = float(np.percentile(nearness, 90) - np.percentile(nearness, 10))
    if spread < 0.06 or len(np.unique(np.round(nearness, 3))) < 8:
        return Cue("depth agreement", 0.0, 0.0,
                   f"matches all at one depth (spread {spread:.03f})")

    rho = _spearman(nearness, dx.astype(np.float64))
    weight = float(min(1.0, abs(rho) / 0.35)) * 2.2
    vote = 1.0 if rho > 0 else -1.0
    return Cue("depth agreement", vote, weight, f"rank correlation {rho:+.2f}")


def _ground_cue(pts_a: np.ndarray, dx: np.ndarray, height: int) -> Cue:
    if len(pts_a) < 12:
        return Cue("ground plane", 0.0, 0.0, "too few matches")
    ys = pts_a[:, 1].astype(np.float64)
    if ys.max() - ys.min() < height * 0.25:
        return Cue("ground plane", 0.0, 0.0, "matches not spread vertically")
    rho = _spearman(ys, dx.astype(np.float64))
    weight = float(min(1.0, abs(rho) / 0.4)) * 0.7
    vote = 1.0 if rho > 0 else -1.0
    return Cue("ground plane", vote, weight, f"rank correlation {rho:+.2f}")


def _occlusion_cue(a_bgr: np.ndarray, b_bgr: np.ndarray, shift: float) -> Cue:
    try:
        res = _disp.compute(a_bgr, b_bgr, global_shift=shift)
        v = _disp.occlusion_side_vote(res)
    except Exception as exc:  # pragma: no cover
        return Cue("occlusion geometry", 0.0, 0.0, f"failed: {exc}")
    if abs(v) < 0.04:
        return Cue("occlusion geometry", 0.0, 0.0, f"inconclusive ({v:+.2f})")
    weight = float(min(1.0, abs(v) / 0.25)) * 1.0
    return Cue("occlusion geometry", 1.0 if v > 0 else -1.0, weight,
               f"side balance {v:+.2f}")


def detect_order(a: LoadedImage, b: LoadedImage,
                 depth_fn: Optional[DepthFn] = None,
                 use_occlusion: bool = False,
                 matches=None) -> OrderVerdict:
    """Decide whether `a` is the left eye. Never raises.

    `use_occlusion` is off by default: measured against known-good pairs the
    occlusion cue did no better than a coin toss, because the dense disparity
    it rests on is unreliable on ordinary hand-held photographs.
    """
    # Feature matching is by far the most expensive step here, so callers that
    # already have the matches (StereoPair does) pass them straight in.
    m = disparity_matches(a.bgr, b.bgr) if matches is None else matches
    dx = m.dx if len(m) else np.zeros(0, np.float32)
    shift = float(np.median(dx)) if len(m) else 0.0

    cues = [
        _filename_cue(a.path, b.path),
        _exif_cue(a.exif, b.exif),
        _depth_cue(a.bgr, m.pts_a, dx, depth_fn),
        _ground_cue(m.pts_a, dx, a.bgr.shape[0]),
    ]
    if use_occlusion:
        cues.append(_occlusion_cue(a.bgr, b.bgr, shift))

    total = sum(c.signed for c in cues)
    weight_sum = sum(c.weight for c in cues if c.weight > 0) or 1.0
    confidence = min(1.0, abs(total) / max(1.0, weight_sum * 0.75))
    if abs(total) < 1e-6:
        # Nothing to go on: assume the user handed them over in reading order.
        return OrderVerdict(True, 0.0, cues)
    return OrderVerdict(total > 0, confidence, cues)
