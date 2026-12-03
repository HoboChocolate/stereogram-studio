"""Stereograms built from typed text rather than from a photograph.

Two quite different things both get called "a stereogram from text":

* **Autostereogram** (the Magic Eye kind) -- one image of apparently random
  dots, with a hidden shape that appears when you let your eyes drift.  There
  is no second photograph involved at all; the depth is encoded in how the
  pattern repeats.
* **Floating text** -- real 3-D lettering rendered as an ordinary left/right
  pair, viewable as a stereo card or through anaglyph glasses.

Both start from the same place: turn the text into a depth map.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_SEARCH = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)


def find_font(path: Optional[str] = None, size: int = 96) -> ImageFont.FreeTypeFont:
    """Load a bold sans font, falling back through the usual system locations."""
    candidates = ([path] if path else []) + list(_FONT_SEARCH)
    for c in candidates:
        if c and os.path.exists(c):
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                continue
    # Last resort: PIL's built-in bitmap font cannot scale, so draw big and
    # let the caller resize.
    return ImageFont.load_default()


def list_system_fonts(limit: int = 400) -> list[str]:
    """Every .ttf/.otf we can find, for a font picker."""
    roots = ("/usr/share/fonts", "/usr/local/share/fonts",
             os.path.expanduser("~/.fonts"), os.path.expanduser("~/.local/share/fonts"),
             "/Library/Fonts", "C:/Windows/Fonts")
    found: list[str] = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if f.lower().endswith((".ttf", ".otf")):
                    found.append(os.path.join(dirpath, f))
                    if len(found) >= limit:
                        return sorted(found)
    return sorted(found)


def text_depth_map(text: str, width: int = 900, height: int = 600,
                   font_path: Optional[str] = None, font_size: Optional[int] = None,
                   near: float = 1.0, far: float = 0.0, padding: float = 0.08,
                   softness: float = 2.0, line_spacing: float = 1.15,
                   bevel: float = 0.0) -> np.ndarray:
    """Render `text` as a depth map: lettering near, background far.

    Returns float32 in 0..1 where 1 is nearest the viewer.
    """
    lines = [ln for ln in str(text).splitlines()] or [""]
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)

    usable_w = width * (1 - 2 * padding)
    usable_h = height * (1 - 2 * padding)

    size = font_size or max(8, int(height / (len(lines) * line_spacing) * 0.8))
    font = find_font(font_path, size)

    # Shrink until the whole block fits.
    for _ in range(80):
        font = find_font(font_path, size)
        widths, heights = [], []
        for ln in lines:
            box = draw.textbbox((0, 0), ln or " ", font=font)
            widths.append(box[2] - box[0])
            heights.append(box[3] - box[1])
        block_w = max(widths) if widths else 0
        block_h = sum(heights) + (len(lines) - 1) * max(1, int(size * (line_spacing - 1)))
        if (block_w <= usable_w and block_h <= usable_h) or size <= 8:
            break
        size = max(8, int(size * 0.92))

    y = (height - block_h) / 2
    for ln, lh in zip(lines, heights):
        box = draw.textbbox((0, 0), ln or " ", font=font)
        x = (width - (box[2] - box[0])) / 2 - box[0]
        draw.text((x, y - box[1]), ln, fill=255, font=font)
        y += lh + max(1, int(size * (line_spacing - 1)))

    mask = np.asarray(canvas, np.float32) / 255.0

    if bevel > 0:
        # Distance transform inside the glyphs gives a rounded, raised look.
        solid = (mask > 0.5).astype(np.uint8)
        dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
        if dist.max() > 0:
            dist = dist / dist.max()
        shaped = np.clip(dist / max(1e-3, 1.0 - bevel * 0.9), 0, 1)
        mask = np.maximum(mask * (1 - bevel), shaped * mask)

    depth = far + (near - far) * mask
    if softness > 0:
        depth = cv2.GaussianBlur(depth, (0, 0), float(softness))
    return np.clip(depth, 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------- autostereogram

def _random_strip(h: int, w: int, colours: int, seed: Optional[int],
                  palette: Optional[Sequence[Sequence[int]]]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if palette:
        pal = np.array(palette, np.uint8).reshape(-1, 3)
        idx = rng.integers(0, len(pal), size=(h, w))
        return pal[idx]
    if colours <= 2:
        bits = rng.integers(0, 2, size=(h, w, 1), dtype=np.uint8) * 255
        return np.repeat(bits, 3, axis=2)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def autostereogram(depth: np.ndarray, pattern: Optional[np.ndarray] = None,
                   eye_separation: int = 128, mu: float = 0.38,
                   cross_eyed: bool = False, colours: int = 256,
                   palette: Optional[Sequence[Sequence[int]]] = None,
                   seed: Optional[int] = None,
                   smooth: float = 1.0) -> np.ndarray:
    """Single-image random-dot (or textured) stereogram.

    `eye_separation` is the width in pixels of the repeating strip -- at a
    typical screen it should be about the distance between your pupils, so
    110-140 px is a good range.  `mu` controls how much depth is encoded;
    beyond about 0.5 the image gets hard to fuse.

    The construction is the standard one: walk left to right, and make each
    pixel a copy of one `separation` pixels to its left, where `separation`
    shrinks for nearer depths.  Everything is vectorised down the columns, so
    the loop runs once per *column*, not once per pixel.
    """
    d = np.clip(np.asarray(depth, np.float32), 0.0, 1.0)
    if smooth > 0:
        d = cv2.GaussianBlur(d, (0, 0), float(smooth))
    if cross_eyed:
        d = 1.0 - d

    h, w = d.shape[:2]
    E = int(max(24, eye_separation))

    # Thimbleby/Inglis/Witten separation: nearer depth -> shorter repeat.
    sep = np.rint((1.0 - mu * d) * E / (2.0 - mu * d)).astype(np.int32)
    sep = np.clip(sep, 8, E)

    if pattern is None:
        strip = _random_strip(h, E, colours, seed, palette)
    else:
        p = pattern
        if p.ndim == 2:
            p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
        scale = E / p.shape[1]
        p = cv2.resize(p, (E, max(1, int(round(p.shape[0] * scale)))),
                       interpolation=cv2.INTER_AREA)
        reps = int(np.ceil(h / p.shape[0]))
        strip = np.tile(p, (reps, 1, 1))[:h]

    out = np.zeros((h, w, 3), np.uint8)
    rows = np.arange(h)
    for x in range(w):
        if x < E:
            out[:, x] = strip[:, x]
            continue
        src = x - sep[:, x]
        np.clip(src, 0, w - 1, out=src)
        out[:, x] = out[rows, src]
    return out


def guide_dots(image: np.ndarray, separation: int, radius: int = 6,
               colour: Sequence[int] = (30, 30, 30), top_margin: int = 18
               ) -> np.ndarray:
    """Add the two convergence dots above the image that help people fuse it."""
    out = cv2.copyMakeBorder(image, top_margin + radius * 3, 0, 0, 0,
                             cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cx = out.shape[1] // 2
    y = top_margin
    for dx in (-separation // 2, separation // 2):
        cv2.circle(out, (cx + dx, y), radius, tuple(int(c) for c in colour), -1, cv2.LINE_AA)
    return out


# ------------------------------------------------------------ floating text

def text_stereo_pair(text: str, width: int = 900, height: int = 600,
                     font_path: Optional[str] = None,
                     background: Optional[np.ndarray] = None,
                     text_colour: Sequence[int] = (245, 245, 245),
                     bg_colour: Sequence[int] = (18, 22, 34),
                     strength: float = 0.5, bevel: float = 0.5,
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Render text as real 3-D lettering, returned as a left/right pair."""
    from .synth import stereo_from_depth

    depth = text_depth_map(text, width, height, font_path, bevel=bevel, softness=1.2)

    if background is not None:
        flat = cv2.resize(background, (width, height), interpolation=cv2.INTER_AREA).copy()
    else:
        flat = np.zeros((height, width, 3), np.uint8)
        flat[:] = tuple(int(c) for c in bg_colour)
        # A faint noise floor gives the eye something to lock onto.
        noise = np.random.default_rng(7).integers(-8, 9, (height, width, 1), dtype=np.int16)
        flat = np.clip(flat.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    glyph = (depth > 0.45).astype(np.float32)[..., None]
    glyph = cv2.GaussianBlur(glyph, (0, 0), 0.8)[..., None] if glyph.ndim == 2 else glyph
    colour = np.zeros_like(flat, np.uint8)
    colour[:] = tuple(int(c) for c in text_colour)
    # Shade the lettering by its own depth so the bevel reads.
    shade = (0.55 + 0.45 * depth)[..., None]
    lit = np.clip(colour.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    img = (flat * (1 - glyph) + lit * glyph).astype(np.uint8)

    return stereo_from_depth(img, depth, strength=strength, convergence=0.0)
