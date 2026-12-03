"""Dense disparity estimation and the occlusion bookkeeping built on it."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .imaging import gray

_WORK_WIDTH = 640


@dataclass
class DisparityResult:
    disp: np.ndarray        # float32, NaN where unmatched, in *working* px
    valid: np.ndarray       # bool mask
    occluded: np.ndarray    # bool mask: matched one way but not the other
    scale: float            # working width / original width
    offset: float           # global shift removed before matching (orig px)

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())


def _sgbm(num_disp: int, block: int = 5) -> "cv2.StereoSGBM":
    num_disp = int(np.ceil(num_disp / 16.0) * 16)
    num_disp = max(16, num_disp)
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block,
        P1=8 * 3 * block * block,
        P2=32 * 3 * block * block,
        disp12MaxDiff=1,
        uniquenessRatio=8,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def compute(left: np.ndarray, right: np.ndarray, global_shift: float = 0.0,
            max_disp_frac: float = 0.08) -> DisparityResult:
    """Dense disparity for an aligned pair.

    `global_shift` is a horizontal offset (in original px, x_left - x_right)
    that is removed before matching so the search window can stay small and
    symmetric around zero.  Positive disparity in the result means "nearer
    than the convergence plane".
    """
    if left.shape[:2] != right.shape[:2]:
        right = cv2.resize(right, (left.shape[1], left.shape[0]),
                           interpolation=cv2.INTER_AREA)
    h0, w0 = left.shape[:2]
    scale = min(1.0, _WORK_WIDTH / float(w0))
    if scale < 1.0:
        lw = cv2.resize(left, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rw = cv2.resize(right, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        lw, rw = left, right

    hw, ww = lw.shape[:2]
    shift = int(round(global_shift * scale))
    rng = max(16, int(ww * max_disp_frac))

    # Pad so the search can run symmetrically about the convergence plane.
    pad = rng + abs(shift) + 8
    gl = cv2.copyMakeBorder(gray(lw), 0, 0, pad, pad, cv2.BORDER_REPLICATE)
    gr = cv2.copyMakeBorder(gray(rw), 0, 0, pad, pad, cv2.BORDER_REPLICATE)
    # Push the right image so the *expected* disparity sits mid-range.
    #
    # A scene point at x_L in the left image sits at x_R = x_L - d_true in the
    # right.  Sliding the right image by t puts it at x_L - d_true + t, and
    # SGBM reports raw = d_true - t.  We want raw = rng/2 when d_true equals
    # the median disparity `shift`, so t = shift - rng/2.
    M = np.float32([[1, 0, shift - rng // 2], [0, 1, 0]])
    gr = cv2.warpAffine(gr, M, (gr.shape[1], gr.shape[0]), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)

    matcher = _sgbm(rng)
    raw = matcher.compute(gl, gr).astype(np.float32) / 16.0

    # Reverse direction, for the left/right consistency check.
    matcher_r = _sgbm(rng)
    rawr = matcher_r.compute(gr[:, ::-1].copy(), gl[:, ::-1].copy()).astype(np.float32) / 16.0
    rawr = rawr[:, ::-1]

    raw = raw[:, pad:pad + ww]
    rawr = rawr[:, pad:pad + ww]

    # SGBM marks "no match" as (minDisparity - 1); zero is a real disparity.
    valid = raw > -0.5
    disp = np.where(valid, raw - rng // 2, np.nan).astype(np.float32)

    # Consistency: map each left pixel into the right image and compare.
    occl = np.zeros_like(valid)
    ys, xs = np.nonzero(valid)
    if len(xs):
        tgt = np.clip((xs - raw[ys, xs]).round().astype(int), 0, ww - 1)
        other = rawr[ys, tgt]
        bad = (other <= 0) | (np.abs(other - raw[ys, xs]) > 2.0)
        occl[ys[bad], xs[bad]] = True
        valid[ys[bad], xs[bad]] = False
        disp[ys[bad], xs[bad]] = np.nan

    return DisparityResult(disp=disp, valid=valid, occluded=occl,
                           scale=scale, offset=global_shift)


def occlusion_side_vote(res: DisparityResult) -> float:
    """Which side of near objects do the occlusions fall on?

    Geometry: going from the left view to the right view the camera moves
    right, so foreground objects slide left and uncover background on their
    left-hand side *in the left image*.  So if the pair really is (left,
    right), occluded strips sit immediately to the LEFT of nearer surfaces.

    Returns a vote in roughly [-1, +1]; positive means the reference image
    behaves like a genuine left view.
    """
    disp, valid, occl = res.disp, res.valid, res.occluded
    h, w = disp.shape
    if occl.sum() < 50:
        return 0.0

    filled = np.where(valid, disp, np.nan)
    votes = []
    ys, xs = np.nonzero(occl)
    # Sub-sample: a few thousand occluded pixels is plenty.
    if len(ys) > 4000:
        sel = np.random.default_rng(0).choice(len(ys), 4000, replace=False)
        ys, xs = ys[sel], xs[sel]

    span = max(4, w // 60)
    for y, x in zip(ys, xs):
        row = filled[y]
        lo = row[max(0, x - span):x]
        hi = row[x + 1:min(w, x + 1 + span)]
        lo = lo[~np.isnan(lo)]
        hi = hi[~np.isnan(hi)]
        if len(lo) < 2 or len(hi) < 2:
            continue
        # Nearer surface on the right of this occluded strip => strip is to the
        # LEFT of a near object => consistent with a true left view.
        votes.append(1.0 if hi.mean() > lo.mean() else -1.0)

    if len(votes) < 30:
        return 0.0
    return float(np.mean(votes))
