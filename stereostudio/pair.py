"""The working object the interface drives: a stereo pair and its settings.

Everything is stored as *settings*, not as baked pixels, so any control can be
changed at any time and the result recomputed.  `processed()` caches, so
dragging a slider does not redo the alignment every frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import cv2
import numpy as np

from . import align as _align
from . import editing as _edit
from . import ordering as _ordering
from . import render as _render
from .imaging import LoadedImage, match_size


@dataclass
class PairSettings:
    swapped: bool = False              # user's override of the detected order
    auto_align: bool = True
    match_exposure: float = 0.0        # 0..1
    convergence_px: float = 0.0        # applied after alignment
    adjust: _edit.Adjustments = field(default_factory=_edit.Adjustments)


class StereoPair:
    """Two photographs plus everything we have worked out about them."""

    def __init__(self, a: LoadedImage, b: LoadedImage,
                 settings: Optional[PairSettings] = None):
        self.a = a
        self.b = b
        self.settings = settings or PairSettings()
        self.verdict: Optional[_ordering.OrderVerdict] = None
        self.align_report: Optional[_align.AlignReport] = None
        self._cache: dict = {}
        self._matches: Optional[_align.Matches] = None

    # ------------------------------------------------------------ ordering

    def match(self) -> _align.Matches:
        """Feature correspondences between a and b, computed at most once.

        Matching costs a second or two on a full-size photograph, so it must
        never run on an interface thread and never run twice for the same
        pair.  Everything that needs disparity goes through here.
        """
        if self._matches is None:
            self._matches = _align.disparity_matches(self.a.bgr, self.b.bgr)
        return self._matches

    def dx(self) -> np.ndarray:
        """Disparities in the current (left, right) order.

        Swapping the eyes just negates them, so there is no second match.
        """
        m = self.match()
        if not len(m):
            return np.zeros(0, np.float32)
        a_left = self.detected_a_is_left
        if self.settings.swapped:
            a_left = not a_left
        return m.dx if a_left else -m.dx

    def detect(self, depth_fn=None) -> _ordering.OrderVerdict:
        self.verdict = _ordering.detect_order(self.a, self.b, depth_fn=depth_fn,
                                              matches=self.match())
        self._cache.clear()
        return self.verdict

    @property
    def detected_a_is_left(self) -> bool:
        return True if self.verdict is None else self.verdict.a_is_left

    def eyes(self) -> tuple[LoadedImage, LoadedImage]:
        """The two images in (left, right) order, honouring any manual swap."""
        a_left = self.detected_a_is_left
        if self.settings.swapped:
            a_left = not a_left
        return (self.a, self.b) if a_left else (self.b, self.a)

    def swap(self) -> None:
        self.settings.swapped = not self.settings.swapped
        self._cache.clear()

    def update(self, **kw) -> None:
        self.settings = replace(self.settings, **kw)
        self._cache.clear()

    # ----------------------------------------------------------- processing

    def _key(self) -> tuple:
        s = self.settings
        return (s.swapped, s.auto_align, round(s.match_exposure, 3),
                round(s.convergence_px, 2), tuple(sorted(vars(s.adjust).items())))

    def processed(self) -> tuple[np.ndarray, np.ndarray]:
        """Aligned, adjusted, converged (left, right)."""
        key = self._key()
        if self._cache.get("key") == key:
            return self._cache["left"], self._cache["right"]

        le, re = self.eyes()
        L, R = le.bgr, re.bgr

        # Alignment runs on the raw frames, and its result is cached separately
        # because it is the expensive step and does not depend on tone.
        akey = (self.settings.swapped, self.settings.auto_align, id(self.a), id(self.b))
        if self._cache.get("akey") == akey:
            L, R = self._cache["aL"], self._cache["aR"]
        else:
            L, R, rep = _align.align_pair(L, R, enabled=self.settings.auto_align)
            self.align_report = rep
            self._cache.update(akey=akey, aL=L, aR=R)

        if self.settings.match_exposure > 0:
            L, R = _edit.match_exposure_pair(L, R, self.settings.match_exposure)

        adj = self.settings.adjust
        if not adj.is_identity():
            L, R = _edit.apply(L, adj), _edit.apply(R, adj)

        L, R = _render.apply_convergence(L, R, self.settings.convergence_px)
        L, R = match_size(L, R)

        self._cache.update(key=key, left=L, right=R)
        return L, R

    # --------------------------------------------------------- convergence

    def suggest_convergence(self, place: str = "nearest") -> float:
        """Where to set the stereo window, in pixels.

        "nearest"  -- nothing pokes out in front of the window (most restful,
                      and the right choice for a framed card)
        "median"   -- the bulk of the scene sits at the window
        "farthest" -- the whole scene floats forward (dramatic, tiring)
        """
        dx = self.dx()
        if len(dx) < 8:
            return 0.0
        if place == "nearest":
            return float(np.percentile(dx, 97))
        if place == "farthest":
            return float(np.percentile(dx, 3))
        return float(np.median(dx))

    def disparity_range(self) -> tuple[float, float, float]:
        dx = self.dx()
        if len(dx) < 8:
            return (0.0, 0.0, 0.0)
        return (float(np.percentile(dx, 3)), float(np.median(dx)),
                float(np.percentile(dx, 97)))

    def comfort_note(self) -> str:
        """Plain-language warning when the pair will be hard to look at.

        Deliberately cheap: it is called on every preview refresh, so it must
        not trigger alignment or anything else heavyweight.
        """
        lo, _mid, hi = self.disparity_range()
        width = max(1, self.a.bgr.shape[1])
        span = (hi - lo) / width * 100.0
        bits = []
        if span > 4.0:
            bits.append(f"depth range is wide ({span:.1f}% of frame width) — "
                        "try moving the convergence or cropping in")
        if self.align_report and not self.align_report.applied and self.settings.auto_align:
            if self.align_report.matches < 12:
                bits.append("couldn't find enough matching detail to auto-align")
        if self.align_report and abs(self.align_report.vertical_px) > 12 and not self.align_report.applied:
            bits.append("large vertical offset between the frames")
        return "; ".join(bits)

    # -------------------------------------------------------------- outputs

    def card(self, mode: str = "parallel",
             style: Optional[_render.CardStyle] = None) -> np.ndarray:
        L, R = self.processed()
        return _render.side_by_side(L, R, mode, style)

    def anaglyph(self, mode: str = "dubois", swap_glasses: bool = False) -> np.ndarray:
        L, R = self.processed()
        return _render.anaglyph(L, R, mode, swap_glasses)

    def wiggle(self, path: str, duration_ms: int = 120, extra: int = 0,
               smooth: bool = False, width: Optional[int] = None) -> str:
        L, R = self.processed()
        frames = _render.wiggle_frames(L, R, extra=extra, disparity_warp=smooth)
        return _render.save_gif(frames, path, duration_ms=duration_ms, width=width)


def from_paths(path_a: str, path_b: str, depth_fn=None) -> StereoPair:
    from .imaging import load

    pair = StereoPair(load(path_a), load(path_b))
    pair.detect(depth_fn=depth_fn)
    return pair


def from_card(path: str, mode: str = "parallel") -> StereoPair:
    """Re-open a finished side-by-side card as an editable pair."""
    from .imaging import load

    img = load(path)
    first, second = _render.split_card(img.bgr, mode)
    a = LoadedImage(first, path, img.exif)
    b = LoadedImage(second, path, img.exif)
    pair = StereoPair(a, b)
    pair.verdict = _ordering.OrderVerdict(True, 1.0, [])
    return pair
