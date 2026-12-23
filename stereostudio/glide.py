"""Depth measured from a real stereo pair, good enough to look around in.

`wiggle` flicks between two photographs.  With a depth map for each of them, a
viewer can rebuild the views the camera passed through on the way from one to
the other, so the scene glides instead.  HoboPress has that viewer; this makes
what it needs.

1. **rectify** -- line the two frames up with small camera rotations rather
   than one flat turn-and-slide, because a hand-held step nearly always turns
   the camera a little too.
2. **depth_maps** -- measure how far every pixel moved, from both sides, and
   keep only what the two sides agree on.  The rest is filled from whichever
   neighbour looks most alike.
3. **order_vote** -- tell which photograph is the left eye, from what is seen
   peeping out behind things.

Disparity here is always x_left - x_right: larger is nearer.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .align import disparity_matches, _largest_inner_box
from .imaging import fit_width, match_size

WORK_WIDTH = 1400


# --------------------------------------------------------------- rectify

def _rot(rx: float, ry: float, rz: float) -> np.ndarray:
    f = lambda v: cv2.Rodrigues(np.array(v, np.float64))[0]
    return f([0.0, 0.0, rz]) @ f([rx, 0.0, 0.0]) @ f([0.0, ry, 0.0])


def _homography(rx, ry, rz, zoom, f, cx, cy) -> np.ndarray:
    k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    k2 = np.array([[f * (1 + zoom), 0, cx], [0, f * (1 + zoom), cy], [0, 0, 1.0]])
    return k @ _rot(rx, ry, rz) @ np.linalg.inv(k2)


def _apply(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.c_[p, np.ones(len(p))] @ m.T
    return q[:, :2] / q[:, 2:]


def rectify(left: np.ndarray, right: np.ndarray):
    """Line two frames up so matching points sit on the same row.

    Returns (left, right, disparities of the matched points, leftover
    vertical error in px), or None when there is too little to go on.
    """
    left, right = match_size(left, right)
    h, w = left.shape[:2]
    m = disparity_matches(left, right, max_dy=h * 0.02)
    if len(m) < 25:
        return None
    p, q = m.pts_a.astype(np.float64), m.pts_b.astype(np.float64)
    _, keep = cv2.findFundamentalMat(p, q, cv2.FM_RANSAC, 1.5, 0.999)
    if keep is not None and keep.sum() >= 25:
        k = keep.ravel().astype(bool)
        p, q = p[k], q[k]

    f, cx, cy = 1.15 * w, w / 2.0, h / 2.0
    # Turning both cameras together, or zooming, is barely visible in the
    # matches of a flat scene; these gentle springs stop it running away.
    spring = np.array([30.0, 5.0, 5.0, 30.0, 5.0, 200.0]) * np.sqrt(len(p) / 400.0)

    def homs(v):
        return (_homography(0, v[0], v[1], 0, f, cx, cy),
                _homography(v[2], v[3], v[4], v[5], f, cx, cy))

    def dy(v):
        a, b = homs(v)
        return _apply(a, p)[:, 1] - _apply(b, q)[:, 1]

    v = np.zeros(6)
    for _ in range(25):
        r = dy(v)
        wt = 1.0 / np.sqrt(1.0 + r ** 2)          # bad matches count for less
        eps = 1e-5
        jac = np.stack([(dy(v + eps * e) - r) / eps for e in np.eye(6)], 1)
        a = (jac * wt[:, None]).T @ jac + np.diag(spring ** 2 + 1e-6)
        step = np.linalg.solve(a, -(jac * wt[:, None]).T @ r - spring ** 2 * v)
        v = v + step
        if np.abs(step).max() < 1e-7:
            break
    err = float(np.median(np.abs(dy(v))))
    ha, hb = homs(v)

    # Send the farthest things to zero shift, then crop to what both can see.
    pa, pb = _apply(ha, p), _apply(hb, q)
    dx = pa[:, 0] - pb[:, 0]
    far = float(np.percentile(dx, 2))
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    shift = np.array([[1, 0, far], [0, 1, 0], [0, 0, 1.0]])
    allc = np.r_[_apply(ha, corners), _apply(shift @ hb, corners)]
    x0, y0 = np.floor(allc.min(0))
    x1, y1 = np.ceil(allc.max(0))
    if x1 - x0 > 2.5 * w or y1 - y0 > 2.5 * h:
        return None
    size = (int(x1 - x0), int(y1 - y0))
    t = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    out, ok = [], None
    for img, mat in ((left, t @ ha), (right, t @ shift @ hb)):
        out.append(cv2.warpPerspective(img, mat, size, flags=cv2.INTER_LANCZOS4))
        seen = cv2.warpPerspective(np.full((h, w), 255, np.uint8), mat, size) > 254
        ok = seen if ok is None else ok & seen
    box = _largest_inner_box(ok)
    if box is None:
        return None
    bx0, by0, bx1, by1 = box
    if (bx1 - bx0) < w * 0.45 or (by1 - by0) < h * 0.45:
        return None
    crop = slice(by0, by1), slice(bx0, bx1)
    return out[0][crop], out[1][crop], dx - far, err


# ------------------------------------------------------------- depth maps

def _nearest_valid(d: np.ndarray, ok: np.ndarray):
    """For every pixel, the first trusted pixel left, right, above and below."""
    h, w = d.shape
    ys, xs = np.mgrid[:h, :w]
    ix = np.where(ok, xs, -1)
    left = np.maximum.accumulate(ix, 1)
    right = w - 1 - np.maximum.accumulate(np.where(ok, w - 1 - xs, -1)[:, ::-1], 1)[:, ::-1]
    iy = np.where(ok, ys, -1)
    up = np.maximum.accumulate(iy, 0)
    down = h - 1 - np.maximum.accumulate(np.where(ok, h - 1 - ys, -1)[::-1], 0)[::-1]
    return [(ys, left, left >= 0), (ys, right, right < w),
            (up, xs, up >= 0), (down, xs, down < h)]


def _fill(d: np.ndarray, ok: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Fill untrusted pixels from the neighbour that looks most like them.

    Ties go to the farther one: what is hidden from one eye is nearly always
    background peeping out from behind something.
    """
    h, w = d.shape
    if not ok.any():
        return np.zeros_like(d)
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
    ys, xs = np.mgrid[:h, :w]
    best, out = np.full((h, w), np.inf, np.float32), d.copy()
    for yy, xx, there in _nearest_valid(d, ok):
        yc, xc = np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)
        # Look a little past the edge, where colours are not mixed.
        colour = np.abs(lab - lab[yc, xc]).sum(2)
        dist = np.abs(ys - yy) + np.abs(xs - xx)
        cost = colour + 0.35 * dist + 0.25 * d[yc, xc]
        cost = np.where(there, cost, np.inf).astype(np.float32)
        take = (~ok) & (cost < best)
        out[take] = d[yc, xc][take]
        best[take] = cost[take]
    return out


def _measure(left: np.ndarray, right: np.ndarray, lo: float, hi: float, careful: bool):
    """Raw disparity from each side, and which pixels both sides agree on."""
    h, w = left.shape[:2]
    dmin = int(np.floor(lo)) - 6
    # Few matches land on the very nearest things, so look somewhat past them.
    n = int(np.ceil((hi + 10 + 0.25 * (hi - lo) - dmin) / 16.0) * 16)
    pad = n + abs(dmin) + 8
    gl = cv2.copyMakeBorder(left, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
    gr = cv2.copyMakeBorder(right, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
    mode = cv2.STEREO_SGBM_MODE_HH if careful else cv2.STEREO_SGBM_MODE_SGBM_3WAY

    def run(a, b):
        bs = 5
        s = cv2.StereoSGBM_create(
            minDisparity=dmin, numDisparities=n, blockSize=bs,
            P1=8 * bs * bs, P2=32 * 3 * bs * bs // 2, disp12MaxDiff=2,
            preFilterCap=31, uniquenessRatio=4, speckleWindowSize=60, speckleRange=2,
            mode=mode)
        return s.compute(a, b).astype(np.float32) / 16.0

    dl = run(gl, gr)[:, pad:pad + w].copy()
    dr = run(gr[:, ::-1].copy(), gl[:, ::-1].copy())[:, ::-1][:, pad:pad + w].copy()
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    oks = []
    for d, e, sign in ((dl, dr, 1), (dr, dl, -1)):
        other = cv2.remap(e, xs - sign * d, ys, cv2.INTER_NEAREST, borderValue=-999)
        oks.append((d > dmin - 0.5) & (np.abs(other - d) < 1.6))
    return dl, dr, oks[0], oks[1]


def depth_maps(left: np.ndarray, right: np.ndarray, lo: float, hi: float):
    """(disparity seen from the left, from the right, share both agree on)."""
    dl, dr, okl, okr = _measure(left, right, lo, hi, careful=True)
    out, share = [], []
    for d, ok, img in ((dl, okl, left), (dr, okr, right)):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ok.astype(np.uint8), connectivity=4)
        ok = ok & (stats[:, cv2.CC_STAT_AREA][labels] >= 60)
        # Smooth areas (sky, walls) give the matcher nothing to hold.
        share.append(float(ok.mean()))
        d = _fill(d, ok, img)
        # Pull the edges of things in the depth map onto their edges in the
        # photo: forget a thin band round each jump, then fill it by colour.
        k = np.ones((7, 7), np.uint8)
        jump = cv2.dilate(d, k) - cv2.erode(d, k) > max(2.0, 0.03 * (hi - lo))
        d = _fill(d, ~jump, img)
        out.append(cv2.medianBlur(d.astype(np.float32), 5))
    return out[0], out[1], min(share)


# ------------------------------------------------------- which eye is which

def order_vote(a: np.ndarray, b: np.ndarray, dx: np.ndarray) -> tuple[float, int]:
    """Is `a` the left eye?  Takes a rectified pair.

    Beside every near object is a strip only one eye can see.  Swap the two
    photographs and the arithmetic still works, but near and far trade places,
    so the strip *seems* to belong to the object in front.  It never does: it
    is background, and it looks like background.  So compare the strip with
    what is on either side of it, a few hundred times over.

    Returns (vote in -1..+1, how many strips were judged).
    """
    k = min(1.0, 900.0 / a.shape[1])
    if k < 1:
        dx = dx * k
        a, b = fit_width(a, 900), fit_width(b, 900)
    h, w = a.shape[:2]
    lo, hi = np.percentile(dx, [0.5, 99.5])
    dl, dr, okl, okr = _measure(a, b, float(lo), float(hi), careful=False)
    votes = []
    for d, ok, sign, img in ((dl, okl, 1, a), (dr, okr, -1, b)):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        for y in range(0, h, 2):
            good = np.flatnonzero(ok[y])
            if len(good) < 40:
                continue
            gaps = np.diff(good)
            for i in np.flatnonzero((gaps > 5) & (gaps < 200)):
                x0, x1 = good[i], good[i + 1]
                jump = float(d[y, x1] - d[y, x0])
                # A strip is about as wide as the jump in depth beside it.
                if sign * jump < 5 or not 0.5 < (x1 - x0 - 1) / abs(jump) < 2:
                    continue
                if x0 < 8 or x1 > w - 9:
                    continue
                strip = np.median(lab[y, x0 + 2:x1 - 1], 0)
                l = np.abs(strip - np.median(lab[y, x0 - 7:x0 + 1], 0)).sum()
                r = np.abs(strip - np.median(lab[y, x1:x1 + 8], 0)).sum()
                far, near = (l, r) if jump > 0 else (r, l)
                if abs(far - near) > 12:
                    votes.append(1.0 if far < near else -1.0)
    return (float(np.mean(votes)) if votes else 0.0), len(votes)


# ---------------------------------------------------------------- together

@dataclass
class DepthPair:
    left: np.ndarray
    right: np.ndarray
    dl: np.ndarray       # disparity of every pixel in `left`
    dr: np.ndarray       # and in `right`
    lo: float            # farthest and nearest disparity worth keeping
    hi: float
    pivot: float         # middle of the scene: holds still as you look around
    share: float         # how much of the picture was measured, 0..1
    error: float         # leftover vertical error, px
    swapped: bool        # the photographs were given right eye first
    sure: bool           # the strips settled which eye is which

    def depth_images(self) -> tuple[np.ndarray, np.ndarray]:
        """Both maps as 8-bit pictures: 0 is `lo`, 255 is `hi`."""
        k = 255.0 / max(self.hi - self.lo, 1e-3)
        return tuple(np.clip((d - self.lo) * k + 0.5, 0, 255).astype(np.uint8)
                     for d in (self.dl, self.dr))


def build(a: np.ndarray, b: np.ndarray, a_is_left: bool = True,
          keep_order: bool = False, width: int = WORK_WIDTH, step=lambda s: None):
    """Measure a pair of photographs of the same scene.

    `a_is_left` is the best guess so far; the strips overrule it when they are
    clear, unless `keep_order` is set.  None if the two don't match up.
    """
    a, b = match_size(a, b)
    big = int(width * 1.35)
    if a.shape[1] > big:
        a, b = fit_width(a, big), fit_width(b, big)
    step("Lining the photos up")
    left, right = (a, b) if a_is_left else (b, a)
    res = rectify(left, right)
    if res is None:
        return None
    sure = keep_order
    if not keep_order:
        step("Working out which eye is which")
        vote, count = order_vote(res[0], res[1], res[2])
        sure = count >= 40 and abs(vote) >= 0.15
        if sure and vote < 0:
            a_is_left = not a_is_left
            res = rectify(right, left)
            if res is None:
                return None
    l, r, dx, err = res
    if l.shape[1] > width:
        k = width / l.shape[1]
        l, r, dx = fit_width(l, width), fit_width(r, width), dx * k
    # Even out brightness: two shots seconds apart often differ.
    gain = (l.reshape(-1, 3).mean(0) + 1) / (r.reshape(-1, 3).mean(0) + 1)
    r = np.clip(r * np.clip(gain, 0.8, 1.25), 0, 255).astype(np.uint8)
    lo, hi = (float(v) for v in np.percentile(dx, [0.5, 99.5]))
    if hi - lo > 0.3 * l.shape[1]:
        return None
    step("Measuring the depth")
    dl, dr, share = depth_maps(l, r, lo, hi)
    lo, hi = float(np.percentile(dl, 0.5)), float(np.percentile(dl, 99.7))
    return DepthPair(l, r, dl, dr, lo, max(hi, lo + 1), float(np.median(dl)),
                     share, err, not a_is_left, sure)
