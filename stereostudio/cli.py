"""Command line access, for batch work and scripting.

    python -m stereostudio.cli card left.jpg right.jpg -o out.jpg --width 1000
    python -m stereostudio.cli anaglyph a.jpg b.jpg -o out.jpg --style dubois
    python -m stereostudio.cli wiggle a.jpg b.jpg -o out.gif --ms 120
    python -m stereostudio.cli photo3d photo.jpg -o out.gif --frames 14
    python -m stereostudio.cli text "HELLO" -o magiceye.png
    python -m stereostudio.cli press a.jpg b.jpg -o folder
    python -m stereostudio.cli sheet card1.jpg card2.jpg -o sheet.jpg --columns 2
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

from . import depth as DEPTH
from . import render, synth, textgen
from .imaging import load, save
from .pair import from_paths


def _style(args) -> render.CardStyle:
    return render.CardStyle(gutter=args.gutter, border=args.border,
                            target_width=args.width)


def _build_pair(args):
    fn = DEPTH.estimator() if not args.no_depth_model else None
    pair = from_paths(args.left, args.right, depth_fn=fn)
    if args.swap:
        pair.swap()
    pair.update(auto_align=not args.no_align, match_exposure=args.match_exposure)
    conv = (pair.suggest_convergence(args.converge)
            if args.converge != "none" else 0.0)
    pair.update(convergence_px=conv)
    if not args.quiet:
        print(f"  {pair.verdict.summary}")
        if pair.align_report is None:
            pair.processed()
        print(f"  align: {pair.align_report.note}")
        print(f"  convergence: {conv:+.1f}px")
    return pair


def _press(args) -> int:
    """Everything a viewer needs to let people look around in a pair.

    Talks to whoever started it in lines of JSON: {"step": ...} as it goes,
    then {"done": ...} or {"error": ...}.
    """
    import json

    from . import glide

    def say(**kw):
        print(json.dumps(kw), flush=True)

    if len(args.photos) > 2:
        say(error="Choose two photos, or one finished side-by-side card.")
        return 1
    try:
        say(step="Opening the photos")
        images = [load(p).bgr for p in args.photos]
    except Exception:
        say(error="One of those files is not a photo Stereogram Studio can open.")
        return 1
    if len(images) == 1:
        h, w = images[0].shape[:2]
        if w < h * 1.6:
            say(error="That is a single photo. Choose the left and right photos "
                      "together, or one finished side-by-side card.")
            return 1
        images = list(render.split_card(images[0]))
    a, b = images
    pair = glide.build(a, b, a_is_left=args.first != "right",
                       keep_order=args.first is not None,
                       step=lambda s: say(step=s))
    if pair is None:
        say(error="Those two photos don't line up well enough to make a 3D picture. "
                  "Are they the same scene, taken a small step apart?")
        return 1
    say(step="Saving")
    os.makedirs(args.out, exist_ok=True)
    save(pair.left, os.path.join(args.out, "left.jpg"), 88)
    save(pair.right, os.path.join(args.out, "right.jpg"), 88)
    for name, img in zip(("depth-left.png", "depth-right.png"), pair.depth_images()):
        cv2.imwrite(os.path.join(args.out, name), img)
    h, w = pair.left.shape[:2]
    say(done=dict(w=w, h=h, lo=round(pair.lo, 2), hi=round(pair.hi, 2),
                  pivot=round(pair.pivot, 2), share=round(pair.share, 3),
                  first="right" if pair.swapped else "left", sure=pair.sure))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="stereostudio", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-q", "--quiet", action="store_true", dest="quiet_global")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, **kw):
        """Subcommand that also accepts -q after the command name."""
        p = sub.add_parser(name, **kw)
        p.add_argument("-q", "--quiet", action="store_true")
        return p

    def pair_args(p, need_out: bool = True):
        p.add_argument("left")
        p.add_argument("right")
        if need_out:
            p.add_argument("-o", "--out", required=True)
        else:
            p.set_defaults(out=None)
        p.add_argument("--swap", action="store_true",
                       help="override the detected left/right order")
        p.add_argument("--no-align", action="store_true")
        p.add_argument("--no-depth-model", action="store_true")
        p.add_argument("--match-exposure", type=float, default=0.0)
        p.add_argument("--converge", default="nearest",
                       choices=["nearest", "median", "farthest", "none"])

    c = add("card", help="side-by-side stereo card")
    pair_args(c)
    c.add_argument("--mode", default="parallel", choices=["parallel", "cross"])
    c.add_argument("--width", type=int, default=1000)
    c.add_argument("--gutter", type=int, default=8)
    c.add_argument("--border", type=int, default=1)

    a = add("anaglyph", help="red/cyan (and friends) anaglyph")
    pair_args(a)
    a.add_argument("--style", default="dubois", choices=list(render.ANAGLYPH_MODES))

    g = add("wiggle", help="animated GIF from a pair")
    pair_args(g)
    g.add_argument("--ms", type=int, default=120)
    g.add_argument("--extra", type=int, default=0)
    g.add_argument("--smooth", action="store_true")
    g.add_argument("--gif-width", type=int, default=600)

    d = add("detect", help="just report which image is which eye")
    pair_args(d, need_out=False)

    p3 = add("photo3d", help="3D GIF from one flat photograph")
    p3.add_argument("photo")
    p3.add_argument("-o", "--out", required=True)
    p3.add_argument("--frames", type=int, default=12)
    p3.add_argument("--strength", type=float, default=0.45)
    p3.add_argument("--convergence", type=float, default=0.45)
    p3.add_argument("--ms", type=int, default=90)
    p3.add_argument("--path", default="sine", choices=["sine", "triangle", "pingpong"])
    p3.add_argument("--fallback", default="bottom-near",
                    choices=["bottom-near", "top-near", "centre-near", "flat"])
    p3.add_argument("--gif-width", type=int, default=640)

    t = add("text", help="stereogram from typed text")
    t.add_argument("text")
    t.add_argument("-o", "--out", required=True)
    t.add_argument("--kind", default="autostereogram",
                   choices=["autostereogram", "card", "anaglyph"])
    t.add_argument("--width", type=int, default=1000)
    t.add_argument("--height", type=int, default=650)
    t.add_argument("--separation", type=int, default=128)
    t.add_argument("--mu", type=float, default=0.38)
    t.add_argument("--mono", action="store_true", help="black & white dots")
    t.add_argument("--pattern", default=None, help="texture image to repeat")
    t.add_argument("--cross", action="store_true")
    t.add_argument("--no-dots", action="store_true")

    s = add("sheet", help="lay cards out on a page")
    s.add_argument("cards", nargs="+")
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--columns", type=int, default=1)
    s.add_argument("--page", default="1700x2200")

    pr = add("press", help="depth files for HoboPress's 3D photo viewer")
    pr.add_argument("photos", nargs="+", help="two photos, or one side-by-side card")
    pr.add_argument("-o", "--out", required=True, help="folder to write into")
    pr.add_argument("--first", choices=["left", "right"],
                    help="which eye the first photo is (default: work it out)")

    sub.add_parser("fetch-model", help="download the depth model now")

    args = ap.parse_args(argv)
    # -q is accepted on either side of the subcommand name.
    args.quiet = bool(getattr(args, "quiet", False) or args.quiet_global)

    if args.cmd == "fetch-model":
        path = DEPTH.download_model(
            progress=lambda f, m: print(f"\r{m}", end="", flush=True))
        print(f"\nModel at {path}")
        return 0

    if args.cmd == "press":
        return _press(args)

    if args.cmd in ("card", "anaglyph", "wiggle", "detect"):
        if not args.quiet:
            print(f"{os.path.basename(args.left)} + {os.path.basename(args.right)}")
        pair = _build_pair(args)
        if args.cmd == "detect":
            print(pair.verdict.explain())
            return 0
        if args.cmd == "card":
            save(pair.card(args.mode, _style(args)), args.out)
        elif args.cmd == "anaglyph":
            save(pair.anaglyph(args.style), args.out)
        else:
            pair.wiggle(args.out, args.ms, args.extra, args.smooth, args.gif_width)
        print(f"wrote {args.out}")
        return 0

    if args.cmd == "photo3d":
        img = load(args.photo).bgr
        fn = DEPTH.estimator()
        if fn is not None:
            d = DEPTH.refine(fn(img), img, 0.5)
        else:
            if not args.quiet:
                print("no depth model installed — using the "
                      f"'{args.fallback}' guess. Run `fetch-model` for real depth.")
            d = DEPTH.gradient_depth(img.shape[:2], args.fallback)
        frames = synth.orbit_frames(img, d, args.frames, args.strength,
                                    args.convergence, args.path)
        render.save_gif(frames, args.out, args.ms, width=args.gif_width)
        print(f"wrote {args.out}")
        return 0

    if args.cmd == "text":
        depth = textgen.text_depth_map(args.text.replace("\\n", "\n"),
                                       args.width, args.height, bevel=0.5)
        if args.kind == "autostereogram":
            pattern = load(args.pattern).bgr if args.pattern else None
            img = textgen.autostereogram(depth, pattern=pattern,
                                         eye_separation=args.separation, mu=args.mu,
                                         cross_eyed=args.cross,
                                         colours=2 if args.mono else 256, seed=11)
            if not args.no_dots:
                img = textgen.guide_dots(img, args.separation)
        else:
            L, R = textgen.text_stereo_pair(args.text.replace("\\n", "\n"),
                                            args.width, args.height)
            img = (render.anaglyph(L, R, "dubois") if args.kind == "anaglyph"
                   else render.side_by_side(L, R,
                                            "cross" if args.cross else "parallel",
                                            render.CardStyle(gutter=8, border=1)))
        save(img, args.out)
        print(f"wrote {args.out}")
        return 0

    if args.cmd == "sheet":
        w, h = (int(v) for v in args.page.lower().split("x"))
        cards = [load(p).bgr for p in args.cards]
        save(render.contact_sheet(cards, args.columns, page=(w, h)), args.out)
        print(f"wrote {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
