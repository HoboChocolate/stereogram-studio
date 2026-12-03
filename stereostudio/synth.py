"""Synthesise new viewpoints from one image plus a depth map.

This is what turns a flat photograph into a stereo pair or a wiggle.  Pixels
are splatted horizontally by an amount proportional to their nearness, nearest
last so foreground wins, and the strips that get uncovered behind foreground
edges are filled in.
"""
from __future__ import annotations

import cv2
import numpy as np


def shift_amount(width: int, strength: float) -> float:
    """Convert a 0..1 'strength' dial into a pixel budget.

    3% of image width is a comfortable maximum parallax for a wiggle; beyond
    about 5% the inpainting starts to show.
    """
    return float(width) * 0.05 * float(np.clip(strength, 0.0, 1.0))


def warp_view(bgr: np.ndarray, nearness: np.ndarray, pixels: float,
              convergence: float = 0.5, supersample: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Shift pixels horizontally by `pixels` scaled by nearness.

    `convergence` (0..1) picks the depth that stays put: 0 keeps the farthest
    plane fixed (everything else comes forward), 1 keeps the nearest fixed.
    Returns (image, hole_mask).
    """
    h, w = bgr.shape[:2]
    if abs(pixels) < 1e-3:
        return bgr.copy(), np.zeros((h, w), bool)

    near = np.clip(nearness.astype(np.float32), 0.0, 1.0)
    if near.shape != (h, w):
        near = cv2.resize(near, (w, h), interpolation=cv2.INTER_LINEAR)

    ss = max(1, int(supersample))
    if ss > 1:
        big = cv2.resize(bgr, (w * ss, h), interpolation=cv2.INTER_CUBIC)
        bignear = cv2.resize(near, (w * ss, h), interpolation=cv2.INTER_LINEAR)
    else:
        big, bignear = bgr, near
    H, W = big.shape[:2]

    dx = (bignear - float(convergence)) * (pixels * ss)
    xs = np.arange(W, dtype=np.float32)[None, :] + dx
    xi = np.rint(xs).astype(np.int64)

    inside = (xi >= 0) & (xi < W)
    ys = np.repeat(np.arange(H, dtype=np.int64)[:, None], W, axis=1)

    # Painter's algorithm: sort far -> near so the nearest write lands last.
    order = np.argsort(bignear, axis=None, kind="stable")
    flat_dst = (ys * W + xi).ravel()[order]
    keep = inside.ravel()[order]
    flat_dst = flat_dst[keep]
    src_flat = big.reshape(-1, big.shape[2])[order][keep]

    out = np.zeros((H * W, big.shape[2]), np.uint8)
    painted = np.zeros(H * W, bool)
    out[flat_dst] = src_flat
    painted[flat_dst] = True

    out = out.reshape(H, W, big.shape[2])
    painted = painted.reshape(H, W)

    if ss > 1:
        # Coverage-weighted downsample.  A plain INTER_AREA here would average
        # the *black* of unpainted sub-pixels into their painted neighbours and
        # leave dark streaks down every depth discontinuity, so divide by the
        # coverage instead of by the full box.
        cov = painted.astype(np.float32)
        num = cv2.resize(out.astype(np.float32) * cov[..., None], (w, h),
                         interpolation=cv2.INTER_AREA)
        den = cv2.resize(cov, (w, h), interpolation=cv2.INTER_AREA)
        painted_small = den > 1e-3
        safe = np.where(painted_small, den, 1.0)[..., None]
        out = np.clip(num / safe, 0, 255).astype(np.uint8)
    else:
        painted_small = painted

    holes = ~painted_small
    if holes.any():
        out = _fill_holes(out, holes, near)
    return out, holes


def _fill_holes(bgr: np.ndarray, holes: np.ndarray, nearness: np.ndarray) -> np.ndarray:
    """Fill uncovered strips, preferring to stretch the *background* into them."""
    h, w = bgr.shape[:2]
    mask = holes.astype(np.uint8)

    # Grow one pixel: the edge pixels either side of a hole are usually dirty.
    mask = cv2.dilate(mask, np.ones((1, 3), np.uint8), iterations=1)

    out = bgr.copy()
    # Horizontal background stretch: for each hole run, copy from whichever
    # side is farther away (smaller nearness), which is what was really behind.
    valid = mask == 0
    idx = np.where(valid, np.arange(w)[None, :], -1)
    left_src = np.maximum.accumulate(idx, axis=1)
    rev = np.where(valid, np.arange(w)[None, :], w)
    right_src = np.minimum.accumulate(rev[:, ::-1], axis=1)[:, ::-1]

    ys, xs = np.nonzero(mask)
    if len(ys):
        ls = left_src[ys, xs]
        rs = right_src[ys, xs]
        ls_ok = ls >= 0
        rs_ok = rs < w
        near_l = np.where(ls_ok, nearness[ys, np.clip(ls, 0, w - 1)], 1e9)
        near_r = np.where(rs_ok, nearness[ys, np.clip(rs, 0, w - 1)], 1e9)
        take_left = (near_l <= near_r) & ls_ok
        src_x = np.where(take_left, np.clip(ls, 0, w - 1), np.clip(rs, 0, w - 1))
        both_bad = ~ls_ok & ~rs_ok
        out[ys, xs] = out[ys, src_x]
        if both_bad.any():
            out[ys[both_bad], xs[both_bad]] = 0

    # Soften the seam so stretched background does not look like smeared bars.
    blur = cv2.GaussianBlur(out, (0, 0), 1.2)
    m3 = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2)[..., None]
    m3 = np.clip(m3, 0, 1) * 0.75
    return (out * (1 - m3) + blur * m3).astype(np.uint8)


def stereo_from_depth(bgr: np.ndarray, nearness: np.ndarray, strength: float = 0.5,
                      convergence: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """One photo + depth -> a left/right pair, split evenly about the centre."""
    total = shift_amount(bgr.shape[1], strength)
    left, _ = warp_view(bgr, nearness, +total / 2.0, convergence)
    right, _ = warp_view(bgr, nearness, -total / 2.0, convergence)
    return left, right


def orbit_frames(bgr: np.ndarray, nearness: np.ndarray, frames: int = 12,
                 strength: float = 0.5, convergence: float = 0.5,
                 path: str = "sine") -> list[np.ndarray]:
    """A smooth back-and-forth sweep of viewpoints, for a wiggle gif."""
    total = shift_amount(bgr.shape[1], strength)
    frames = max(2, int(frames))
    out = []
    for i in range(frames):
        t = i / frames
        if path == "sine":
            k = np.sin(2 * np.pi * t)
        elif path == "triangle":
            k = 4 * abs(t - 0.5) - 1
        else:  # "pingpong" -- hard cut between the two extremes
            k = 1.0 if t < 0.5 else -1.0
        img, _ = warp_view(bgr, nearness, k * total / 2.0, convergence)
        out.append(img)
    return out
