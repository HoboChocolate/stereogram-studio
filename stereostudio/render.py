"""Turning an aligned pair into something you can actually look at.

Four output families:

* **side_by_side** -- the classic stereo card, parallel or cross-eyed.  The
  defaults reproduce the house style of the archive: a hairline dark rule
  around each panel, a white gutter, panels around 4:3.
* **anaglyph** -- red/cyan and friends, including the Dubois projection which
  is far kinder to the eyes than naive channel-swapping.
* **wiggle** -- animated GIF flicking between the two eyes.
* **contact_sheet** -- several pairs laid out on one page for printing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

from .imaging import fit_width, match_size

WHITE = (255, 255, 255)
HAIRLINE = (48, 48, 48)


# --------------------------------------------------------------- geometry

def apply_convergence(left: np.ndarray, right: np.ndarray, px: float
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Slide the two eyes horizontally relative to each other, then crop.

    This is the "stereo window" control.  Positive `px` pushes the scene
    away from the viewer (more of it sits behind the window); negative pulls
    it forward.  Both images are cropped to the overlap so no edge is left
    showing content its partner does not have -- that mismatch is a classic
    cause of eye strain.
    """
    left, right = match_size(left, right)
    n = int(round(px))
    if n == 0:
        return left, right
    h, w = left.shape[:2]
    k = min(abs(n), w - 8)
    if k <= 0:
        return left, right
    if n > 0:
        return left[:, k:], right[:, :w - k]
    return left[:, :w - k], right[:, k:]


def _panel(img: np.ndarray, border: int, colour: Sequence[int]) -> np.ndarray:
    if border <= 0:
        return img
    return cv2.copyMakeBorder(img, border, border, border, border,
                              cv2.BORDER_CONSTANT, value=tuple(int(c) for c in colour))


# --------------------------------------------------------------- stereo card

@dataclass
class CardStyle:
    gutter: int = 8
    border: int = 1
    border_colour: Sequence[int] = HAIRLINE
    background: Sequence[int] = WHITE
    margin: int = 0
    target_width: Optional[int] = None   # total width of the finished card


def side_by_side(left: np.ndarray, right: np.ndarray, mode: str = "parallel",
                 style: Optional[CardStyle] = None) -> np.ndarray:
    """Build a stereo card.

    mode="parallel"  -> left eye on the left  (free-view by diverging)
    mode="cross"     -> left eye on the right (free-view by crossing)
    """
    style = style or CardStyle()
    left, right = match_size(left, right)

    if style.target_width:
        # Work out the per-panel width that lands the card on the target.
        chrome = style.gutter + 4 * style.border + 2 * style.margin
        panel_w = max(16, (int(style.target_width) - chrome) // 2)
        left = fit_width(left, panel_w)
        right = fit_width(right, panel_w)
        left, right = match_size(left, right)

    a, b = (left, right) if mode == "parallel" else (right, left)
    a = _panel(a, style.border, style.border_colour)
    b = _panel(b, style.border, style.border_colour)

    h = max(a.shape[0], b.shape[0])
    total_w = a.shape[1] + b.shape[1] + style.gutter + 2 * style.margin
    canvas = np.zeros((h + 2 * style.margin, total_w, 3), np.uint8)
    canvas[:] = tuple(int(c) for c in style.background)

    y = style.margin
    x = style.margin
    canvas[y:y + a.shape[0], x:x + a.shape[1]] = a
    x += a.shape[1] + style.gutter
    canvas[y:y + b.shape[0], x:x + b.shape[1]] = b
    return canvas


def split_card(card: np.ndarray, mode: str = "parallel"
               ) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `side_by_side`: recover the two eyes from a finished card.

    Finds the gutter by looking for a near-uniform column run closest to the
    centre, then trims any border rule.  Handy for re-editing old work.
    """
    h, w = card.shape[:2]
    g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    uniform = (g > 240).mean(axis=0)
    band = max(4, w // 25)
    mid = w // 2
    window = uniform[mid - band:mid + band]
    idx = np.nonzero(window > 0.9)[0]
    if len(idx):
        a, b = mid - band + int(idx.min()), mid - band + int(idx.max()) + 1
    else:
        a = b = mid

    def trim(panel: np.ndarray) -> np.ndarray:
        if panel.size == 0:
            return panel
        pg = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
        rows = np.nonzero((pg > 240).mean(axis=1) < 0.9)[0]
        cols = np.nonzero((pg > 240).mean(axis=0) < 0.9)[0]
        if not len(rows) or not len(cols):
            return panel
        return panel[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    first, second = trim(card[:, :a]), trim(card[:, b:])
    return (first, second) if mode == "parallel" else (second, first)


# ----------------------------------------------------------------- anaglyph

#: Dubois least-squares projections -- much lower retinal rivalry than the
#: naive "take R from one eye, GB from the other" approach.
_DUBOIS_RC_L = np.array([[0.4370, 0.4490, 0.1640],
                         [-0.0620, -0.0620, -0.0240],
                         [-0.0480, -0.0500, -0.0170]], np.float32)
_DUBOIS_RC_R = np.array([[-0.0110, -0.0320, -0.0070],
                         [0.3770, 0.7610, 0.0090],
                         [-0.0260, -0.0930, 1.2340]], np.float32)

ANAGLYPH_MODES = ("dubois", "optimised", "half-colour", "full-colour",
                  "greyscale", "green-magenta", "amber-blue")


def _lin(x: np.ndarray) -> np.ndarray:
    return np.power(np.clip(x, 0, 1), 2.2)


def _srgb(x: np.ndarray) -> np.ndarray:
    return np.power(np.clip(x, 0, 1), 1 / 2.2)


def anaglyph(left: np.ndarray, right: np.ndarray, mode: str = "dubois",
             swap_glasses: bool = False) -> np.ndarray:
    """Combine the two eyes into one coloured image for glasses."""
    left, right = match_size(left, right)
    if swap_glasses:
        left, right = right, left

    # Work in RGB float for readability, convert back at the end.
    L = cv2.cvtColor(left, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    R = cv2.cvtColor(right, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if mode == "dubois":
        Ll, Rl = _lin(L), _lin(R)
        out = Ll @ _DUBOIS_RC_L.T + Rl @ _DUBOIS_RC_R.T
        out = _srgb(out)
    elif mode == "greyscale":
        lg = L @ np.array([0.299, 0.587, 0.114], np.float32)
        rg = R @ np.array([0.299, 0.587, 0.114], np.float32)
        out = np.stack([lg, rg, rg], axis=-1)
    elif mode == "half-colour":
        lg = L @ np.array([0.299, 0.587, 0.114], np.float32)
        out = np.stack([lg, R[..., 1], R[..., 2]], axis=-1)
    elif mode == "full-colour":
        out = np.stack([L[..., 0], R[..., 1], R[..., 2]], axis=-1)
    elif mode == "optimised":
        # Drop the red primary entirely and rebuild it from G/B, which kills
        # the retinal rivalry that makes pure reds strobe.
        lr = 0.7 * L[..., 1] + 0.3 * L[..., 2]
        out = np.stack([lr, R[..., 1], R[..., 2]], axis=-1)
    elif mode == "green-magenta":
        out = np.stack([R[..., 0], L[..., 1], R[..., 2]], axis=-1)
    elif mode == "amber-blue":
        out = np.stack([L[..., 0], L[..., 1], R[..., 2]], axis=-1)
    else:
        raise ValueError(f"unknown anaglyph mode: {mode!r}")

    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------- wiggle

def wiggle_frames(left: np.ndarray, right: np.ndarray, extra: int = 0,
                  disparity_warp: bool = False) -> list[np.ndarray]:
    """Frames for a wiggle gif: L, R and optionally views in between.

    With `extra` > 0 and `disparity_warp` on, intermediate viewpoints are
    synthesised so the motion is a smooth rock rather than a hard flick.
    """
    left, right = match_size(left, right)
    if extra <= 0:
        return [left, right]

    if not disparity_warp:
        # Cross-dissolve: cheap, and on small parallax it reads fine.
        frames = [left]
        for i in range(1, extra + 1):
            t = i / (extra + 1)
            frames.append(cv2.addWeighted(left, 1 - t, right, t, 0))
        frames.append(right)
        frames += frames[-2:0:-1]
        return frames

    from . import disparity as _d
    from .synth import warp_view

    res = _d.compute(left, right)
    disp = res.disp
    disp = np.where(np.isnan(disp), np.nanmedian(disp[~np.isnan(disp)]) if np.isfinite(
        np.nanmedian(disp)) else 0.0, disp)
    disp = cv2.resize(disp, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_LINEAR)
    disp = cv2.medianBlur(disp.astype(np.float32), 5)
    lo, hi = np.percentile(disp, [2, 98])
    near = np.clip((disp - lo) / max(hi - lo, 1e-6), 0, 1)
    span = float(hi - lo) / max(res.scale, 1e-6)

    frames = [left]
    for i in range(1, extra + 1):
        t = i / (extra + 1)
        img, _ = warp_view(left, near, -t * span, convergence=0.5)
        frames.append(img)
    frames.append(right)
    frames += frames[-2:0:-1]
    return frames


def save_gif(frames: Sequence[np.ndarray], path: str, duration_ms: int = 120,
             loop: int = 0, width: Optional[int] = None,
             bounce: bool = False, colours: int = 256) -> str:
    """Write frames out as an animated GIF."""
    from PIL import Image

    seq = list(frames)
    if bounce and len(seq) > 2:
        seq = seq + seq[-2:0:-1]
    if width:
        seq = [fit_width(f, width) for f in seq]

    h = min(f.shape[0] for f in seq)
    w = min(f.shape[1] for f in seq)
    pil = []
    for f in seq:
        f = f[:h, :w]
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        pil.append(im.convert("P", palette=Image.ADAPTIVE, colors=max(2, min(256, colours))))

    pil[0].save(path, save_all=True, append_images=pil[1:], loop=int(loop),
                duration=int(duration_ms), optimize=True, disposal=2)
    return path


# ------------------------------------------------------------ contact sheet

def contact_sheet(cards: Sequence[np.ndarray], columns: int = 1,
                  page: Optional[tuple[int, int]] = None,
                  margin: int = 24, spacing: int = 24,
                  background: Sequence[int] = WHITE) -> np.ndarray:
    """Lay finished stereo cards out on a page, like the old SHEETS folder."""
    cards = [c for c in cards if c is not None and c.size]
    if not cards:
        raise ValueError("nothing to lay out")
    columns = max(1, int(columns))
    rows = int(np.ceil(len(cards) / columns))

    if page:
        pw, ph = page
        cell_w = (pw - 2 * margin - (columns - 1) * spacing) // columns
        cards = [fit_width(c, cell_w) for c in cards]
    else:
        cell_w = max(c.shape[1] for c in cards)
        cards = [fit_width(c, cell_w) if c.shape[1] != cell_w else c for c in cards]

    row_heights = []
    for r in range(rows):
        chunk = cards[r * columns:(r + 1) * columns]
        row_heights.append(max(c.shape[0] for c in chunk) if chunk else 0)

    width = page[0] if page else (2 * margin + columns * cell_w + (columns - 1) * spacing)
    height = (page[1] if page else
              2 * margin + sum(row_heights) + (rows - 1) * spacing)
    sheet = np.zeros((height, width, 3), np.uint8)
    sheet[:] = tuple(int(c) for c in background)

    y = margin
    for r in range(rows):
        chunk = cards[r * columns:(r + 1) * columns]
        x = margin
        for c in chunk:
            if y + c.shape[0] > height or x + c.shape[1] > width:
                continue
            sheet[y:y + c.shape[0], x:x + c.shape[1]] = c
            x += cell_w + spacing
        y += row_heights[r] + spacing
    return sheet
