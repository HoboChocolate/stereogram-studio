"""Feature matching and geometric alignment of a stereo pair.

A hand-held stereo pair (the "cha-cha" method: take one shot, shuffle sideways,
take another) almost always has a little rotation, a little scale change and a
vertical offset between the two frames.  Horizontal offset is *signal* -- it is
the depth information -- but vertical offset and rotation are pure eye strain.

`align_pair` removes rotation, scale and vertical offset while leaving
horizontal disparity untouched, then crops both frames to the region that is
still valid in both.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .imaging import gray

_MAX_DIM_FOR_FEATURES = 1400


@dataclass
class Matches:
    """Corresponding points between two images, in *original* pixel coords."""

    pts_a: np.ndarray  # (N, 2) float32
    pts_b: np.ndarray  # (N, 2) float32

    def __len__(self) -> int:
        return len(self.pts_a)

    @property
    def dx(self) -> np.ndarray:
        """Horizontal disparity x_a - x_b for each match."""
        return self.pts_a[:, 0] - self.pts_b[:, 0]

    @property
    def dy(self) -> np.ndarray:
        return self.pts_a[:, 1] - self.pts_b[:, 1]


def _detector():
    """SIFT if the build has it, otherwise ORB with a generous budget."""
    if hasattr(cv2, "SIFT_create"):
        try:
            return cv2.SIFT_create(nfeatures=4000), "sift"
        except cv2.error:  # pragma: no cover
            pass
    return cv2.ORB_create(nfeatures=6000), "orb"


def find_matches(a: np.ndarray, b: np.ndarray, ratio: float = 0.75) -> Matches:
    """Ratio-tested feature correspondences between two BGR images."""
    ga, gb = gray(a), gray(b)
    # Work at a bounded resolution for speed, then scale the points back up.
    sa = min(1.0, _MAX_DIM_FOR_FEATURES / max(ga.shape))
    sb = min(1.0, _MAX_DIM_FOR_FEATURES / max(gb.shape))
    wa = cv2.resize(ga, None, fx=sa, fy=sa, interpolation=cv2.INTER_AREA) if sa < 1 else ga
    wb = cv2.resize(gb, None, fx=sb, fy=sb, interpolation=cv2.INTER_AREA) if sb < 1 else gb

    det, kind = _detector()
    ka, da = det.detectAndCompute(wa, None)
    kb, db = det.detectAndCompute(wb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return Matches(np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32))

    if kind != "sift":
        # Ratio testing wants a metric space; promote the binary descriptors.
        da, db = np.float32(da), np.float32(db)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    knn = matcher.knnMatch(da, db, k=2)
    pa, pb = [], []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            pa.append(ka[m.queryIdx].pt)
            pb.append(kb[m.trainIdx].pt)
    if not pa:
        return Matches(np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32))

    pa = np.asarray(pa, np.float32) / sa
    pb = np.asarray(pb, np.float32) / sb
    return Matches(pa, pb)


def robust_matches(a: np.ndarray, b: np.ndarray) -> Matches:
    """Matches filtered by a RANSAC affine model -- drops gross outliers."""
    m = find_matches(a, b)
    if len(m) < 8:
        return m
    model, inliers = cv2.estimateAffinePartial2D(
        m.pts_b.reshape(-1, 1, 2), m.pts_a.reshape(-1, 1, 2),
        method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=4000,
    )
    if inliers is None:
        return m
    keep = inliers.ravel().astype(bool)
    if keep.sum() < 8:
        return m
    return Matches(m.pts_a[keep], m.pts_b[keep])


def disparity_matches(a: np.ndarray, b: np.ndarray, max_dy: float = 3.0) -> Matches:
    """Matches kept for *measuring depth*, as opposed to for alignment.

    `robust_matches` fits one global affine transform and throws away whatever
    disagrees with it -- which is precisely the foreground, because foreground
    is what moves differently from the background.  That is correct for
    alignment and disastrous for disparity analysis.

    Here we only enforce *vertical* consistency (a genuine stereo pair has
    near-zero vertical disparity everywhere) and leave horizontal disparity
    completely free, so depth variation survives.
    """
    m = find_matches(a, b)
    if len(m) < 8:
        return m

    dy = m.dy
    med = float(np.median(dy))
    mad = float(np.median(np.abs(dy - med)))
    tol = max(max_dy, 3.0 * 1.4826 * mad)
    keep = np.abs(dy - med) <= tol
    if keep.sum() < 8:
        return m

    # Throw out only wild horizontal outliers, which are plain bad matches.
    dx = m.dx[keep]
    lo, hi = np.percentile(dx, [1.0, 99.0])
    span = max(float(hi - lo), 1.0)
    keep &= (m.dx >= lo - span) & (m.dx <= hi + span)
    if keep.sum() < 8:
        return m
    return Matches(m.pts_a[keep], m.pts_b[keep])


@dataclass
class AlignReport:
    rotation_deg: float = 0.0
    scale: float = 1.0
    vertical_px: float = 0.0
    horizontal_px: float = 0.0
    matches: int = 0
    applied: bool = False
    note: str = ""


def _similarity(theta_deg: float, scale: float, cx: float, cy: float,
                ty: float) -> np.ndarray:
    """2x3 matrix: rotate+scale about (cx, cy) then translate vertically."""
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(theta_deg), float(scale))
    M[1, 2] += ty
    return M


def align_pair(left: np.ndarray, right: np.ndarray,
               enabled: bool = True) -> tuple[np.ndarray, np.ndarray, AlignReport]:
    """Remove rotation / scale / vertical offset between the two frames.

    The correction is split half-and-half between the two images so neither
    takes the full resampling hit.  Horizontal offset is measured and reported
    but deliberately *not* removed -- that is the convergence control's job.
    """
    rep = AlignReport()
    if left.shape[:2] != right.shape[:2]:
        h = min(left.shape[0], right.shape[0])
        w = min(left.shape[1], right.shape[1])
        left = cv2.resize(left, (w, h), interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, (w, h), interpolation=cv2.INTER_AREA)

    if not enabled:
        rep.note = "alignment disabled"
        return left, right, rep

    m = robust_matches(left, right)
    rep.matches = len(m)
    if len(m) < 12:
        rep.note = "too few reliable matches; left unaligned"
        return left, right, rep

    model, inliers = cv2.estimateAffinePartial2D(
        m.pts_b.reshape(-1, 1, 2), m.pts_a.reshape(-1, 1, 2),
        method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=5000,
    )
    if model is None:
        rep.note = "no stable transform; left unaligned"
        return left, right, rep

    a, b = model[0, 0], model[1, 0]
    scale = float(np.hypot(a, b))
    theta = float(np.degrees(np.arctan2(b, a)))
    ty = float(np.median(m.dy))
    tx = float(np.median(m.dx))

    rep.rotation_deg, rep.scale, rep.vertical_px, rep.horizontal_px = theta, scale, ty, tx

    # Nothing worth correcting? Leave the pixels alone.
    if abs(theta) < 0.05 and abs(ty) < 0.75 and abs(scale - 1.0) < 0.002:
        rep.note = "already aligned"
        return left, right, rep

    h, w = left.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    half_scale = float(np.sqrt(scale)) if scale > 0 else 1.0

    # Left gets half the correction one way, right gets half the other way.
    ML = _similarity(-theta / 2.0, 1.0 / half_scale, cx, cy, +ty / 2.0)
    MR = _similarity(+theta / 2.0, half_scale, cx, cy, -ty / 2.0)

    flags = cv2.INTER_LANCZOS4
    border = cv2.BORDER_CONSTANT
    la = cv2.warpAffine(left, ML, (w, h), flags=flags, borderMode=border, borderValue=(0, 0, 0))
    ra = cv2.warpAffine(right, MR, (w, h), flags=flags, borderMode=border, borderValue=(0, 0, 0))

    # Mask-based common crop so no black wedges survive into the output.
    ones = np.full((h, w), 255, np.uint8)
    mL = cv2.warpAffine(ones, ML, (w, h), flags=cv2.INTER_NEAREST, borderMode=border, borderValue=0)
    mR = cv2.warpAffine(ones, MR, (w, h), flags=cv2.INTER_NEAREST, borderMode=border, borderValue=0)
    both = (mL > 128) & (mR > 128)
    box = _largest_inner_box(both)
    if box is not None:
        x0, y0, x1, y1 = box
        if (x1 - x0) > w * 0.5 and (y1 - y0) > h * 0.5:
            la, ra = la[y0:y1, x0:x1], ra[y0:y1, x0:x1]

    rep.applied = True
    rep.note = (f"rotation {theta:+.2f}°, vertical {ty:+.1f}px, "
                f"scale {scale:.4f} corrected")
    return la, ra, rep


def _largest_inner_box(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Biggest axis-aligned all-true rectangle inside `mask`.

    The search is a histogram sweep, which is O(h*w) in Python and therefore
    far too slow at full resolution.  We run it on a thumbnail and scale the
    answer back, shrinking by one thumbnail-pixel on each side so rounding can
    never re-introduce a black edge.
    """
    H, W = mask.shape
    step = max(1, int(np.ceil(max(H, W) / 240.0)))
    small = mask[::step, ::step]
    box = _largest_inner_box_exact(small)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    x0, y0 = (x0 + 1) * step, (y0 + 1) * step
    x1, y1 = max(x0 + 1, (x1 - 1) * step), max(y0 + 1, (y1 - 1) * step)
    return int(x0), int(y0), int(min(x1, W)), int(min(y1, H))


def _largest_inner_box_exact(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    h, w = mask.shape
    heights = np.zeros(w, np.int32)
    best = (0, 0, 0, 0, 0)  # area, x0, y0, x1, y1
    for y in range(h):
        row = mask[y]
        heights = np.where(row, heights + 1, 0)
        # largest rectangle in histogram
        stack: list[int] = []
        i = 0
        ext = np.concatenate([heights, [0]])
        while i < len(ext):
            if not stack or ext[stack[-1]] <= ext[i]:
                stack.append(i)
                i += 1
            else:
                top = stack.pop()
                left_idx = stack[-1] + 1 if stack else 0
                width = i - left_idx
                area = int(ext[top]) * width
                if area > best[0]:
                    best = (area, left_idx, y - int(ext[top]) + 1, i, y + 1)
    if best[0] == 0:
        return None
    _, x0, y0, x1, y1 = best
    return x0, y0, x1, y1


def vertical_disparity(left: np.ndarray, right: np.ndarray) -> float:
    """Median vertical offset in px -- a quick quality read-out."""
    m = robust_matches(left, right)
    if len(m) < 6:
        return float("nan")
    return float(np.median(m.dy))
