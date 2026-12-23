# Stereogram Studio

Tools for making stereograms and 3D gifs, built around the way the
`STEREOGRAMS` archive was already put together: side-by-side cards with a
hairline rule and a white gutter, parallel (`par`) and cross-eyed (`xyd`)
versions of the same pair, and contact sheets for printing.

## Running it

```bash
./run.sh
```

First run makes a virtual environment and installs the dependencies, which
takes a minute. After that it starts straight away.

To put it in the applications menu:

```bash
sed "s|__DIR__|$PWD|" stereogram-studio.desktop > ~/.local/share/applications/stereogram-studio.desktop
```

## The interface

Every tab is laid out the same way: a sidebar on the left for **what the
picture looks like**, the image in the middle, and a sidebar on the right for
**how the 3D is built and how it leaves here**. The controls are grouped into
titled cards so each side stays short enough to take in at a glance.

**Light and dark**, both built round the same blue. `Ctrl+T` switches; it is
also under *View → Theme*. The choice is remembered between runs, and the
first time you ever open the app it follows whatever your desktop is set to.

Either sidebar can be put away when the screen is tight — `Ctrl+1` and
`Ctrl+2`, or drag its edge shut and bring it back from the *View* menu.

**The mouse wheel only ever scrolls.** Sliders, spin boxes and dropdowns
deliberately ignore it, so running the wheel down a sidebar cannot drag a
value on the way past and quietly change your picture. To set a control,
drag it, click the groove, or focus it and use the arrow keys.

## The four tabs

### Stereo Pair

Drop in two photographs of the same scene taken a few inches apart. The app:

1. **Works out which is the left eye and which is the right.** More on this
   below.
2. **Aligns them** — removes the rotation, tilt and scale drift you always get
   shooting hand-held, while leaving horizontal disparity alone, because that
   *is* the depth. Both frames take half the correction each, then both are
   cropped to the region they share.
3. **Sets the stereo window** — the convergence slider slides the two eyes
   horizontally against each other. "Set automatically" puts the nearest point
   of the scene at the window, so nothing pokes out of the frame, which is the
   restful choice for a card.

Then export as a parallel card, a cross-eyed card, an anaglyph, or a wiggle
GIF. Everything is live in the preview.

The **Match exposure** slider pulls the two frames' colour and brightness
towards each other. Two shots taken seconds apart often differ more than you
would think, and the mismatch fights your eyes harder than people expect.

### Single Photo → 3D

One flat photograph becomes a 3D gif. A depth model estimates how far away
everything is, then the app synthesises new viewpoints by sliding pixels
sideways in proportion to their nearness and filling in the strips that get
uncovered behind foreground edges.

The model is about 100 MB, downloads once, and then runs offline on the CPU in
a few seconds a picture. Until you download it the tab falls back to a crude
depth guess (a simple ramp), which flatters some pictures and ruins others —
it is there so the tab does something before you commit to the download, not
because it is any good.

### Text

Two different things, both reached from typed text:

- **Magic-Eye autostereogram** — one image of apparently random dots with the
  words hidden inside, which appear when you let your eyes drift past the
  screen. You can swap the dots for a repeating texture of your own.
- **Floating 3D text** — real dimensional lettering, output as a stereo card
  or an anaglyph.

The two dots above the image are convergence guides: let them drift together
into a third dot in the middle and the image fuses.

### Contact Sheet

Several finished cards laid out on one page, like the old `SHEETS` folder.

## About the left/right detection

Getting this wrong turns the picture inside out — near things look far — so
it is worth knowing how much to trust it.

The strongest cue is **depth agreement**. The depth model says which parts of
the scene are near; in a genuine left image, near things sit further right
than they do in the right image, so disparity should rise with nearness.
Correlate the two and the sign tells you the answer. This assumes nothing
about the scene and is what the app leans on when the model is installed.

The app also reads **filenames** (`_L`/`_R`, `left`/`right`) and **EXIF
capture times**, and falls back on a **ground-plane assumption** — that the
bottom of the frame is nearer than the top. That last one is a genuinely weak
prior: measured against known-good pairs from the archive it got 12 out of 16
right on its own. It is a fallback, not a foundation.

So: **the confidence figure is honest, and when it is low, check.** The
quickest check is the Wiggle view. If the scene turns inside out as it rocks,
press **Swap** (or the `X` key). Your eyes settle this in about two seconds,
which is faster than any heuristic.

An occlusion-geometry cue was built and then removed: in principle the side of
a foreground object that hidden strips fall on gives the answer with no
assumptions at all, but measured against the archive it performed no better
than a coin toss, because the dense disparity it depends on is not reliable on
ordinary hand-held photographs. It is better to have four cues that work than
five where one lies.

## Command line

For batch work:

```bash
python -m stereostudio.cli detect   left.jpg right.jpg
python -m stereostudio.cli card     left.jpg right.jpg -o card.jpg --width 1000
python -m stereostudio.cli card     left.jpg right.jpg -o card-xyd.jpg --mode cross
python -m stereostudio.cli anaglyph left.jpg right.jpg -o ana.jpg --style dubois
python -m stereostudio.cli wiggle   left.jpg right.jpg -o wiggle.gif --ms 120
python -m stereostudio.cli photo3d  photo.jpg -o 3d.gif --frames 14
python -m stereostudio.cli text     'HOBO\nCHOCOLATE' -o magiceye.png
python -m stereostudio.cli sheet    a.jpg b.jpg c.jpg -o sheet.jpg --columns 2
python -m stereostudio.cli fetch-model
```

`--swap` overrides the detected order. `--converge nearest|median|farthest|none`
picks where the stereo window goes. Run any subcommand with `-h` for the rest.

## Working with HoboPress

[HoboPress](https://github.com/HoboChocolate/HoboPress) uses this app to make
the 3D photos in its newsletters. It runs:

```bash
python -m stereostudio.cli press a.jpg b.jpg -o folder
```

which writes the two photos lined up, plus a picture of how far away everything
is in each one. With those, HoboPress can draw the scene from any point between
the two shots, so people can look around in it.

It tells left from right in a new way (`order_vote` in `glide.py`). Beside every
near object is a strip only one eye can see, and that strip is always
background. If it looks like the object in front instead, the photos are the
wrong way round. On 13 pairs from the archive this was right on all 12 with
enough detail to measure closely, with no depth model. The older occlusion cue
described above only asked which *side* the strips were on, which does not
settle it. The Stereo Pair tab still uses the earlier cues.

To run the tests: `python -m unittest discover tests`

## Anaglyph styles

`dubois` is the default and the best starting point — it is a least-squares fit
that minimises the ghosting you get from naive channel-splitting. `optimised`
rebuilds the red channel from green and blue, which kills the strobing you get
on saturated reds at the cost of colour accuracy. `half-colour` and
`full-colour` keep more colour and ghost more. `greyscale` ghosts least of all.
`green-magenta` and `amber-blue` are there for other glasses.

## Troubleshooting

**Working from an external drive can hang the whole machine.** This is not
specific to this app, and it is worth knowing because it looks exactly like a
crash. If a USB drive stalls — a bus reset, power management, a tired cable —
anything reading from it drops into uninterruptible sleep, which cannot be
killed even with `kill -9`. If the desktop touches that mount while it is
stalled, the pointer freezes solid and only a hard reset gets you out. Copy
the images you are working on to the internal disk first.

**"Could not load the Qt platform plugin xcb".** The ordinary
`opencv-python` wheel ships its own Qt5 plugins and points Qt at them on
import, which stops PySide6 (Qt6) from starting. `requirements.txt` asks for
`opencv-python-headless` for exactly this reason, and `run.sh` will replace a
GUI build if it finds one. There is also a guard in `app/main.py` that clears
the offending variable.

**"xcb-cursor0 or libxcb-cursor0 is needed".** Qt 6.5+ wants a system library
that pip cannot provide: `sudo apt install libxcb-cursor0`.

**Anything else.** Every run writes `~/.cache/stereogram-studio/session.log`,
flushed and fsynced line by line so it survives a power cut. It records each
stage with memory figures, and carries a watchdog: the interface pushes a
timer back twice a second, and if it ever stops, a separate thread dumps every
thread's stack into the log. If the app wedges, that file says where.

## Layout

```
stereostudio/      the library — no Qt anywhere in here, so it scripts cleanly
  imaging.py       loading, saving, EXIF, conversions
  align.py         feature matching; alignment; disparity_matches
  ordering.py      which image is the left eye
  disparity.py     dense disparity (used for smooth wiggles)
  depth.py         Depth Anything V2 via ONNX Runtime, with download
  synth.py         new viewpoints from one image plus depth
  render.py        cards, anaglyphs, wiggle gifs, contact sheets
  textgen.py       text → depth map; autostereograms; 3D lettering
  editing.py       crop, straighten, tone, and colour matching between eyes
  pair.py          the working object that ties it together
  cli.py           command line
app/               the desktop interface
  main.py          the window, the four tabs, the menus
  widgets.py       drop zones, preview, sliders, section cards, sidebars
  theme.py         the light and dark palettes, and the stylesheet
  diagnostics.py   session log and hang watchdog
```

No colour is written anywhere but `theme.py`. Widgets take an object name and
let the stylesheet paint them, which is why switching theme is one call and
not a tour of every widget in the program.

One thing worth knowing if you read the code: `align.robust_matches` and
`align.disparity_matches` filter feature matches differently on purpose.
Alignment fits one transform to the whole frame and discards whatever
disagrees — but what disagrees is the foreground, because foreground is
exactly what moves differently from the background. That is right for
alignment and wrong for measuring depth, so anything that needs depth uses
`disparity_matches`, which only enforces vertical consistency and leaves
horizontal disparity free.

## License

MIT. See [LICENSE](LICENSE).
