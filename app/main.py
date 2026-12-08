"""Stereogram Studio -- desktop interface."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np


def _scrub_cv2_qt_plugins() -> None:
    """Stop OpenCV from hijacking Qt's plugin search path.

    The GUI build of opencv-python ships its own Qt5 plugins and points Qt at
    them the moment it is imported.  PySide6 then tries to load a Qt5 platform
    plugin into a Qt6 process and the application dies at startup with
    "Could not load the Qt platform plugin xcb".  requirements.txt asks for
    opencv-python-headless, which has no Qt at all, but a stray GUI build in
    the environment would otherwise still break things.
    """
    for var in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_PLUGIN_PATH"):
        if "cv2" in os.environ.get(var, ""):
            os.environ.pop(var, None)


_scrub_cv2_qt_plugins()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog,
                               QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QSplitter,
                               QTabWidget, QVBoxLayout, QWidget)

from stereostudio import depth as DEPTH
from stereostudio import editing, render, synth, textgen
from stereostudio.imaging import fit_within, fit_width, load, save
from stereostudio.pair import PairSettings, StereoPair

from . import diagnostics, theme
from .widgets import (ComboBox, DropZone, Preview, Section, SpinBox,
                      ValueSlider, Worker, action_button, sidebar)

PREVIEW_WIDTH = 1100
#: Long edge the originals are capped to. Well above anything a stereo card
#: needs, and it keeps a stray 50-megapixel scan from exhausting memory.
MAX_SOURCE = 3200
APP_NAME = "Stereogram Studio"


# --------------------------------------------------------------- depth bits

class DepthProvider:
    """Shared, lazily-downloaded depth model. Safe to ask repeatedly."""

    def __init__(self):
        self._fn = None
        self._tried = False

    def ready(self) -> bool:
        return self._fn is not None or DEPTH.available()

    def get(self):
        if self._fn is None and DEPTH.available():
            self._fn = DEPTH.estimator()
        return self._fn

    def fetch(self, progress=None):
        DEPTH.download_model(progress=progress)
        self._fn = DEPTH.estimator()
        return self._fn


DEPTHS = DepthProvider()


def _labelled(text: str, widget: QWidget, fill: bool = False) -> QWidget:
    """A caption and a control on one line, as a single widget.

    A widget rather than a layout so the pair can be enabled or disabled
    together -- the caption greys out with the control it names.
    """
    holder = QWidget()
    row = QHBoxLayout(holder)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(8)
    row.addWidget(QLabel(text))
    if fill:
        row.addWidget(widget, 1)
    else:
        row.addStretch(1)
        row.addWidget(widget)
    return holder


def _centre(*items) -> QWidget:
    """The work area between the two sidebars."""
    holder = QWidget()
    col = QVBoxLayout(holder)
    col.setContentsMargins(10, 10, 10, 10)
    col.setSpacing(9)
    for item, stretch in items:
        if isinstance(item, (QVBoxLayout, QHBoxLayout)):
            col.addLayout(item, stretch)
        else:
            col.addWidget(item, stretch)
    return holder


class StudioTab(QWidget):
    """Shared shell for every tab: a status signal and a three-pane layout.

    The controls used to live in one tall column on the right, which meant
    scrolling past a dozen sliders to reach the export buttons. They are
    split across two sidebars now -- broadly, what the picture looks like on
    the left, how the 3-D is built and saved on the right -- so each side is
    short enough to need little or no scrolling, and the image in the middle
    gets the room it deserves.
    """

    status = Signal(str)

    def _assemble(self, left, centre: QWidget, right) -> None:
        self.left_panel, self.right_panel = left, right
        split = QSplitter(Qt.Horizontal)
        for pane in (left, centre, right):
            if pane is not None:
                split.addWidget(pane)
        split.setStretchFactor(split.indexOf(centre), 1)
        split.setChildrenCollapsible(True)
        for pane in (left, right):
            if pane is not None:
                # Dragging a sidebar shut is a legitimate way to get room
                # back on a small screen; the View menu brings it back.
                split.setCollapsible(split.indexOf(pane), True)
                split.setStretchFactor(split.indexOf(pane), 0)
        self.centre_pane = centre
        self.split = split
        # Proportional hints; Qt scales them to the real width on show.
        split.setSizes([330 if left else 0, 920, 330 if right else 0])

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(split)

    def set_panel_visible(self, side: str, on: bool) -> None:
        pane = self.left_panel if side == "left" else self.right_panel
        if pane is None:
            return
        pane.setVisible(on)
        if on:
            # A pane the user had dragged shut comes back at zero width
            # unless the splitter is handed fresh sizes.
            QTimer.singleShot(0, self._balance)

    def _balance(self) -> None:
        """Give the sidebars what they ask for and the image the rest."""
        sizes = []
        for i in range(self.split.count()):
            pane = self.split.widget(i)
            if not pane.isVisible() or pane is self.centre_pane:
                sizes.append(0)
            else:
                sizes.append(max(pane.minimumWidth(), 330))
        sizes[self.split.indexOf(self.centre_pane)] = max(
            360, self.split.width() - sum(sizes))
        self.split.setSizes(sizes)


def _ask_save(parent, caption: str, default: str, filt: str) -> str:
    path, _ = QFileDialog.getSaveFileName(
        parent, caption, os.path.join(os.path.expanduser("~"), default), filt)
    return path


# ============================================================= stereo pair

class PairTab(StudioTab):

    def __init__(self):
        super().__init__()
        self.pair: StereoPair | None = None
        self.preview_pair: StereoPair | None = None
        self.preview_scale = 1.0
        self._busy = False

        self.drop_a = DropZone("First image")
        self.drop_b = DropZone("Second image")
        self.drop_a.changed.connect(self._sources_changed)
        self.drop_b.changed.connect(self._sources_changed)

        self.verdict = QLabel("Drop two photographs of the same scene, "
                              "taken a few inches apart.")
        self.verdict.setObjectName("verdict")
        self.verdict.setWordWrap(True)
        self.swap_btn = action_button("Swap left / right  (X)", self._swap)
        self.swap_btn.setEnabled(False)
        self.why = QLabel("")
        self.why.setObjectName("hint")
        self.why.setWordWrap(True)

        self.preview = Preview()

        self.view_mode = ComboBox()
        self.view_mode.addItems(["Side-by-side — parallel", "Side-by-side — cross-eyed",
                                 "Anaglyph (glasses)", "Wiggle animation",
                                 "Left eye only", "Right eye only"])
        self.view_mode.currentIndexChanged.connect(self._queue)

        self.ana_mode = ComboBox()
        self.ana_mode.addItems(list(render.ANAGLYPH_MODES))
        self.ana_mode.currentIndexChanged.connect(self._queue)

        self.wiggle_ms = ValueSlider("Wiggle speed", 40, 400, 120, 0, " ms")
        self.wiggle_ms.valueChanged.connect(
            lambda v: self.preview.set_interval(int(v)))
        self.wiggle_extra = SpinBox()
        self.wiggle_extra.setRange(0, 8)
        self.wiggle_extra.setValue(0)
        self.wiggle_extra.valueChanged.connect(self._queue)
        self.wiggle_smooth = QCheckBox("Synthesise in-between views")
        self.wiggle_smooth.toggled.connect(self._queue)

        self.auto_align = QCheckBox("Auto-align (rotation, tilt, scale)")
        self.auto_align.setChecked(True)
        self.auto_align.toggled.connect(self._queue)

        self.exposure = ValueSlider("Match exposure between eyes", 0, 1, 0.0, 2)
        self.exposure.valueChanged.connect(self._queue)

        self.convergence = ValueSlider("Convergence (stereo window)", -120, 120, 0, 0, " px")
        self.convergence.valueChanged.connect(self._queue)
        self.conv_where = ComboBox()
        self.conv_where.addItems(["nearest point at window", "scene centred",
                                  "everything floats forward"])

        self.b_auto_conv = action_button("Set automatically", self._auto_convergence)

        # editing
        self.sl_bright = ValueSlider("Brightness", -1, 1, 0, 2)
        self.sl_contrast = ValueSlider("Contrast", -1, 1, 0, 2)
        self.sl_sat = ValueSlider("Saturation", -1, 1, 0, 2)
        self.sl_warm = ValueSlider("Warmth", -1, 1, 0, 2)
        self.sl_gamma = ValueSlider("Gamma", 0.3, 2.5, 1.0, 2)
        self.sl_sharp = ValueSlider("Sharpen", 0, 1, 0, 2)
        for s in (self.sl_bright, self.sl_contrast, self.sl_sat, self.sl_warm,
                  self.sl_gamma, self.sl_sharp):
            s.valueChanged.connect(self._queue)
        self.cb_levels = QCheckBox("Auto levels")
        self.cb_levels.toggled.connect(self._queue)
        self.sl_straighten = ValueSlider("Straighten", -8, 8, 0, 1, "°")
        self.sl_straighten.valueChanged.connect(self._queue)

        # card style
        self.sp_width = SpinBox()
        self.sp_width.setRange(200, 8000)
        self.sp_width.setValue(1000)
        self.sp_width.setSingleStep(50)
        self.sp_width.setSuffix(" px")
        self.sp_gutter = SpinBox()
        self.sp_gutter.setRange(0, 80)
        self.sp_gutter.setValue(8)
        self.sp_gutter.setSuffix(" px")
        self.sp_border = SpinBox()
        self.sp_border.setRange(0, 12)
        self.sp_border.setValue(1)
        self.sp_border.setSuffix(" px")
        for s in (self.sp_width, self.sp_gutter, self.sp_border):
            s.valueChanged.connect(self._queue)

        self.comfort = QLabel("")
        self.comfort.setObjectName("warn")
        self.comfort.setWordWrap(True)

        self._build()
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(140)
        self._debounce.timeout.connect(self._render_preview)

    # ------------------------------------------------------------- layout
    def _build(self) -> None:
        # ---- left: everything about how the photographs themselves look
        colour = Section("Light & colour").add(
            self.sl_bright, self.sl_contrast, self.sl_sat, self.sl_warm,
            self.sl_gamma, self.cb_levels)
        detail = Section("Detail & framing").add(
            self.sl_sharp, self.sl_straighten)
        matching = Section("Matching the pair").add(
            self.auto_align, self.exposure)
        matching.add_note("Both eyes get the same treatment, so the pair stays "
                          "consistent.")

        # ---- right: how the 3-D is built from them, and how it leaves here
        self.ana_row = _labelled("Anaglyph style", self.ana_mode, fill=True)
        self.wiggle_row = _labelled("Extra frames", self.wiggle_extra)
        view = Section("View").add(
            self.view_mode, self.ana_row, self.wiggle_ms, self.wiggle_row,
            self.wiggle_smooth)

        window = Section("Stereo window").add(
            self.convergence, self.conv_where, self.b_auto_conv)

        card = Section("Stereo card")
        card.add_row("Total width", self.sp_width)
        card.add_row("Gutter", self.sp_gutter)
        card.add_row("Border", self.sp_border)

        export = Section("Export").add(
            action_button("Save stereo card…", self._save_card, primary=True),
            action_button("Save anaglyph…", self._save_anaglyph),
            action_button("Save wiggle GIF…", self._save_gif),
            action_button("Save left / right separately…", self._save_eyes))

        drops = QHBoxLayout()
        drops.setSpacing(9)
        drops.addWidget(self.drop_a)
        drops.addWidget(self.drop_b)

        self._view_changed(self.view_mode.currentIndex())
        self.view_mode.currentIndexChanged.connect(self._view_changed)

        self._assemble(
            sidebar(colour, detail, matching),
            _centre((drops, 0), (self.verdict, 0), (self.swap_btn, 0),
                    (self.why, 0), (self.preview, 1), (self.comfort, 0)),
            sidebar(view, window, card, export))

    def _view_changed(self, index: int) -> None:
        """Grey out the controls the current view has no use for."""
        self.ana_row.setEnabled(index == 2)
        for w in (self.wiggle_ms, self.wiggle_row, self.wiggle_smooth):
            w.setEnabled(index == 3)

    # ------------------------------------------------------------- loading
    def _sources_changed(self, _path: str) -> None:
        if not (self.drop_a.path and self.drop_b.path):
            diagnostics.note("one image chosen; waiting for the other")
            return
        diagnostics.note("both images chosen; starting load+detect worker")
        self.status.emit("Reading images…")
        self.verdict.setText("Working out which eye is which…")
        w = Worker(self._load_and_detect, self.drop_a.path, self.drop_b.path)
        w.signals.done.connect(self._loaded)
        w.signals.failed.connect(self._failed)
        QThreadPool.globalInstance().start(w)

    @staticmethod
    def _load_and_detect(pa: str, pb: str):
        """Everything expensive about opening a pair, off the GUI thread.

        Detection, feature matching and the first alignment all happen here.
        Nothing downstream is allowed to re-run them: `StereoPair.match()`
        caches, so convergence, disparity range and the comfort note are all
        cheap afterwards and safe to touch from the interface.
        """
        with diagnostics.Stage("load originals"):
            a, b = load(pa), load(pb)
            for img in (a, b):
                img.bgr = fit_within(img.bgr, MAX_SOURCE, MAX_SOURCE)
            diagnostics.note(f"sizes {a.bgr.shape} {b.bgr.shape}")
        pair = StereoPair(a, b)
        with diagnostics.Stage("detect left/right"):
            pair.detect(depth_fn=DEPTHS.get())
        small = StereoPair(
            type(a)(fit_within(a.bgr, PREVIEW_WIDTH, PREVIEW_WIDTH), a.path, a.exif),
            type(b)(fit_within(b.bgr, PREVIEW_WIDTH, PREVIEW_WIDTH), b.path, b.exif))
        small.verdict = pair.verdict
        scale = small.a.bgr.shape[1] / max(1, a.bgr.shape[1])
        # Do the first alignment here too, so the very first preview does not
        # have to pay for it on the interface thread.
        with diagnostics.Stage("first alignment"):
            small.processed()
        return pair, small, scale

    def _loaded(self, result) -> None:
        self.pair, self.preview_pair, self.preview_scale = result
        v = self.pair.verdict
        self.swap_btn.setEnabled(True)
        self._update_verdict_text()
        detail = [f"{c.name}: {c.detail}" for c in v.cues if c.weight > 0]
        if not DEPTHS.ready():
            detail.append("depth model not installed — using weaker cues; "
                          "install it in the Single Photo tab for better accuracy")
        self.why.setText("   ·   ".join(detail) if detail else "")
        lo, _m, hi = self.pair.disparity_range()
        span = max(40.0, abs(hi - lo) * 1.6)
        self.convergence.set_range(-span, span)
        self._auto_convergence()
        self.status.emit("Ready.")

    def _update_verdict_text(self) -> None:
        if not self.pair:
            return
        v = self.pair.verdict
        a_left = self.pair.detected_a_is_left
        if self.pair.settings.swapped:
            a_left = not a_left
        first = os.path.basename(self.drop_a.path or "first")
        second = os.path.basename(self.drop_b.path or "second")
        lhs, rhs = (first, second) if a_left else (second, first)
        conf = "" if self.pair.settings.swapped else f"  ({v.confidence * 100:.0f}% confident)"
        flag = "  — set by hand" if self.pair.settings.swapped else ""
        self.verdict.setText(f"Left eye: {lhs}     Right eye: {rhs}{conf}{flag}")
        self.drop_a.set_title("First image" + ("  → LEFT" if a_left else "  → RIGHT"))
        self.drop_b.set_title("Second image" + ("  → RIGHT" if a_left else "  → LEFT"))
        if v.confidence < 0.45 and not self.pair.settings.swapped:
            self.verdict.setText(
                self.verdict.text() +
                "\nNot certain — switch to Wiggle view; if the scene turns inside "
                "out, press Swap.")

    def _swap(self) -> None:
        if not (self.pair and self.preview_pair):
            return
        self.pair.swap()
        self.preview_pair.swap()
        self._update_verdict_text()
        self._auto_convergence()

    # ------------------------------------------------------------ settings
    def _adjustments(self) -> editing.Adjustments:
        return editing.Adjustments(
            brightness=self.sl_bright.value(), contrast=self.sl_contrast.value(),
            saturation=self.sl_sat.value(), warmth=self.sl_warm.value(),
            gamma=self.sl_gamma.value(), sharpen=self.sl_sharp.value(),
            auto_levels=self.cb_levels.isChecked(),
            straighten_deg=self.sl_straighten.value())

    def _sync(self) -> None:
        """Push the controls onto both the full and the preview pair.

        Convergence is in pixels, so it has to be rescaled for the smaller
        preview copy or the window would land somewhere else.
        """
        if not (self.pair and self.preview_pair):
            return
        adj = self._adjustments()
        conv = self.convergence.value()
        common = dict(auto_align=self.auto_align.isChecked(),
                      match_exposure=self.exposure.value(), adjust=adj)
        self.pair.update(convergence_px=conv, **common)
        self.preview_pair.update(convergence_px=conv * self.preview_scale, **common)

    def _queue(self) -> None:
        self._debounce.start()

    def _auto_convergence(self) -> None:
        if not self.pair:
            return
        where = {0: "nearest", 1: "median", 2: "farthest"}[self.conv_where.currentIndex()]
        px = self.pair.suggest_convergence(where)
        lo, hi = self.convergence.lo, self.convergence.hi
        if not (lo <= px <= hi):
            self.convergence.set_range(min(lo, px * 1.4), max(hi, px * 1.4))
        self.convergence.set_value(px)
        self._queue()

    # ------------------------------------------------------------- preview
    def _render_preview(self) -> None:
        if not self.preview_pair or self._busy:
            if self.preview_pair:
                self._debounce.start()
            return
        self._sync()
        self._busy = True
        mode = self.view_mode.currentIndex()
        w = Worker(self._compose, self.preview_pair, mode,
                   self.ana_mode.currentText(), self.wiggle_extra.value(),
                   self.wiggle_smooth.isChecked(), self._card_style(preview=True))
        w.signals.done.connect(self._show)
        w.signals.failed.connect(self._failed)
        QThreadPool.globalInstance().start(w)

    @staticmethod
    def _compose(pair: StereoPair, mode: int, ana: str, extra: int,
                 smooth: bool, style: render.CardStyle):
        with diagnostics.Stage(f"compose preview mode={mode}"):
            return PairTab._compose_inner(pair, mode, ana, extra, smooth, style)

    @staticmethod
    def _compose_inner(pair: StereoPair, mode: int, ana: str, extra: int,
                       smooth: bool, style: render.CardStyle):
        L, R = pair.processed()
        if mode == 0:
            return ("still", render.side_by_side(L, R, "parallel", style))
        if mode == 1:
            return ("still", render.side_by_side(L, R, "cross", style))
        if mode == 2:
            return ("still", render.anaglyph(L, R, ana))
        if mode == 3:
            return ("anim", render.wiggle_frames(L, R, extra=extra,
                                                 disparity_warp=smooth))
        if mode == 4:
            return ("still", L)
        return ("still", R)

    def _show(self, payload) -> None:
        self._busy = False
        kind, data = payload
        n = 1 if kind == "still" else len(data)
        diagnostics.note(f"preview -> {kind}, {n} frame(s)")
        if kind == "still":
            self.preview.show_image(data)
        else:
            self.preview.show_animation(data, int(self.wiggle_ms.value()))
        if self.pair:
            self.comfort.setText(self.pair.comfort_note())
        self.status.emit("Ready.")

    def _failed(self, message: str) -> None:
        self._busy = False
        self.status.emit(f"Problem: {message}")

    def _card_style(self, preview: bool = False) -> render.CardStyle:
        width = int(self.sp_width.value())
        if preview:
            width = min(width, PREVIEW_WIDTH)
        return render.CardStyle(gutter=int(self.sp_gutter.value()),
                                border=int(self.sp_border.value()),
                                target_width=width)

    # -------------------------------------------------------------- export
    def _guard(self) -> bool:
        if self.pair is None:
            QMessageBox.information(self, APP_NAME, "Load two images first.")
            return False
        self._sync()
        return True

    def _export(self, job) -> None:
        """Run a save on a worker and report the result in the status bar."""
        self.status.emit("Saving…")
        w = Worker(job)
        w.signals.done.connect(
            lambda p: self.status.emit(f"Saved {os.path.basename(p)}" if p else "Saved."))
        w.signals.failed.connect(self._failed)
        QThreadPool.globalInstance().start(w)

    def _save_card(self) -> None:
        if not self._guard():
            return
        mode = "cross" if self.view_mode.currentIndex() == 1 else "parallel"
        suffix = "xyd" if mode == "cross" else "par"
        path = _ask_save(self, "Save stereo card", f"stereo-{suffix}.jpg",
                         "JPEG (*.jpg);;PNG (*.png)")
        if not path:
            return
        # The first full-resolution export has to align the originals, which
        # takes a second or two -- so it goes to a worker like everything else.
        self._export(lambda: save(self.pair.card(mode, self._card_style()), path))

    def _save_anaglyph(self) -> None:
        if not self._guard():
            return
        path = _ask_save(self, "Save anaglyph", "anaglyph.jpg",
                         "JPEG (*.jpg);;PNG (*.png)")
        if not path:
            return
        self._export(lambda: save(self.pair.anaglyph(self.ana_mode.currentText()), path))

    def _save_gif(self) -> None:
        if not self._guard():
            return
        path = _ask_save(self, "Save wiggle GIF", "wiggle.gif", "GIF (*.gif)")
        if not path:
            return
        self.status.emit("Writing GIF…")
        w = Worker(self.pair.wiggle, path, int(self.wiggle_ms.value()),
                   self.wiggle_extra.value(), self.wiggle_smooth.isChecked(), 600)
        w.signals.done.connect(lambda p: self.status.emit(f"Saved {os.path.basename(p)}"))
        w.signals.failed.connect(self._failed)
        QThreadPool.globalInstance().start(w)

    def _save_eyes(self) -> None:
        if not self._guard():
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder",
                                                  os.path.expanduser("~"))
        if not folder:
            return

        def job():
            L, R = self.pair.processed()
            save(L, os.path.join(folder, "left.jpg"))
            save(R, os.path.join(folder, "right.jpg"))
            return os.path.join(folder, "left.jpg / right.jpg")

        self._export(job)


# ============================================================= single photo

class SingleTab(StudioTab):

    def __init__(self):
        super().__init__()
        self.image: np.ndarray | None = None
        self.depth: np.ndarray | None = None
        self._busy = False

        self.drop = DropZone("Photograph")
        self.drop.changed.connect(self._loaded)
        self.preview = Preview()

        self.model_label = QLabel()
        self.model_label.setObjectName("hint")
        self.model_btn = action_button("Download depth model (~100 MB, once)",
                                       self._download, primary=True)
        self.progress = QProgressBar()
        self.progress.setVisible(False)

        self.fallback = ComboBox()
        self.fallback.addItems(["bottom nearer", "top nearer", "centre nearer", "flat"])
        self.fallback.currentIndexChanged.connect(self._recompute_depth)

        self.strength = ValueSlider("Depth strength", 0.05, 1.0, 0.45, 2)
        self.conv = ValueSlider("Convergence", 0.0, 1.0, 0.45, 2)
        self.frames = SpinBox()
        self.frames.setRange(2, 32)
        self.frames.setValue(12)
        self.speed = ValueSlider("Speed", 40, 300, 90, 0, " ms")
        self.speed.valueChanged.connect(lambda v: self.preview.set_interval(int(v)))
        self.path_mode = ComboBox()
        self.path_mode.addItems(["sine (smooth rock)", "triangle", "pingpong (hard cut)"])
        for widget in (self.strength, self.conv):
            widget.valueChanged.connect(self._queue)
        self.frames.valueChanged.connect(self._queue)
        self.path_mode.currentIndexChanged.connect(self._queue)

        self.view = ComboBox()
        self.view.addItems(["Wiggle animation", "Anaglyph", "Side-by-side — parallel",
                            "Depth map"])
        self.view.currentIndexChanged.connect(self._queue)

        self._build()
        self._refresh_model_label()
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(180)
        self._debounce.timeout.connect(self._render)

    def _build(self) -> None:
        # ---- left: where the depth comes from and how deep it goes
        source = Section("Depth source").add(
            self.model_label, self.model_btn, self.progress,
            _labelled("Without a model, assume", self.fallback, fill=True))

        shape = Section("Depth shape").add(self.strength, self.conv)
        shape.add_note("Strength is how far the eyes move apart; convergence "
                       "sets what sits at the screen.")

        # ---- right: the animation and the output
        motion = Section("Motion").add(
            _labelled("Frames", self.frames), self.speed, self.path_mode)
        view = Section("View").add(self.view)
        export = Section("Export").add(
            action_button("Save 3D GIF…", self._save_gif, primary=True),
            action_button("Save stereo card…", self._save_card),
            action_button("Save anaglyph…", self._save_anaglyph))

        self._assemble(
            sidebar(source, shape),
            _centre((self.drop, 0), (self.preview, 1)),
            sidebar(motion, view, export))

    def _refresh_model_label(self) -> None:
        if DEPTHS.ready():
            self.model_label.setText("Depth model installed — real depth from the photo.")
            self.model_btn.setEnabled(False)
        else:
            self.model_label.setText(
                "No depth model yet. Without it the app falls back to a simple "
                "depth guess, which only suits some pictures.")
            self.model_btn.setEnabled(True)
        self.model_label.setWordWrap(True)

    def _download(self) -> None:
        self.progress.setVisible(True)
        self.model_btn.setEnabled(False)
        w = Worker(DEPTHS.fetch)
        w.signals.progress.connect(
            lambda f, m: (self.progress.setValue(int(f * 100)), self.status.emit(m)))
        w.signals.done.connect(lambda _fn: (self.progress.setVisible(False),
                                            self._refresh_model_label(),
                                            self._recompute_depth()))
        w.signals.failed.connect(lambda m: (self.progress.setVisible(False),
                                            self.model_btn.setEnabled(True),
                                            QMessageBox.warning(self, APP_NAME, m)))
        QThreadPool.globalInstance().start(w)

    def _loaded(self, path: str) -> None:
        self.image = fit_within(load(path).bgr, 1600, 1600)
        self._recompute_depth()

    def _recompute_depth(self) -> None:
        if self.image is None:
            return
        self.status.emit("Estimating depth…")
        kind = ["bottom-near", "top-near", "centre-near", "flat"][self.fallback.currentIndex()]
        w = Worker(self._depth_for, self.image, kind)
        w.signals.done.connect(self._depth_ready)
        w.signals.failed.connect(lambda m: self.status.emit(f"Problem: {m}"))
        QThreadPool.globalInstance().start(w)

    @staticmethod
    def _depth_for(img: np.ndarray, fallback_kind: str) -> np.ndarray:
        fn = DEPTHS.get()
        if fn is not None:
            return DEPTH.refine(fn(img), img, 0.5)
        return DEPTH.gradient_depth(img.shape[:2], fallback_kind)

    def _depth_ready(self, d: np.ndarray) -> None:
        self.depth = d
        self._queue()

    def _queue(self) -> None:
        self._debounce.start()

    def _render(self) -> None:
        if self.image is None or self.depth is None or self._busy:
            return
        self._busy = True
        mode = self.view.currentIndex()
        small = fit_within(self.image, 900, 900)
        dsmall = cv2.resize(self.depth, (small.shape[1], small.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
        w = Worker(self._compose, small, dsmall, mode, self.strength.value(),
                   self.conv.value(), int(self.frames.value()),
                   self._path_key())
        w.signals.done.connect(self._show)
        w.signals.failed.connect(lambda m: (setattr(self, "_busy", False),
                                            self.status.emit(f"Problem: {m}")))
        QThreadPool.globalInstance().start(w)

    def _path_key(self) -> str:
        return ["sine", "triangle", "pingpong"][self.path_mode.currentIndex()]

    @staticmethod
    def _compose(img, d, mode, strength, conv, frames, path):
        if mode == 3:
            return ("still", cv2.applyColorMap(
                (np.clip(d, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO))
        if mode == 0:
            return ("anim", synth.orbit_frames(img, d, frames, strength, conv, path))
        L, R = synth.stereo_from_depth(img, d, strength, conv)
        if mode == 1:
            return ("still", render.anaglyph(L, R, "dubois"))
        return ("still", render.side_by_side(L, R, "parallel",
                                             render.CardStyle(gutter=8, border=1)))

    def _show(self, payload) -> None:
        self._busy = False
        kind, data = payload
        if kind == "still":
            self.preview.show_image(data)
        else:
            self.preview.show_animation(data, int(self.speed.value()))
        self.status.emit("Ready.")

    def _ready(self) -> bool:
        if self.image is None or self.depth is None:
            QMessageBox.information(self, APP_NAME, "Load a photograph first.")
            return False
        return True

    def _save_gif(self) -> None:
        if not self._ready():
            return
        path = _ask_save(self, "Save 3D GIF", "3d-wiggle.gif", "GIF (*.gif)")
        if not path:
            return
        self.status.emit("Rendering frames…")

        def job():
            frames = synth.orbit_frames(self.image, self.depth, int(self.frames.value()),
                                        self.strength.value(), self.conv.value(),
                                        self._path_key())
            return render.save_gif(frames, path, int(self.speed.value()), width=640)

        w = Worker(job)
        w.signals.done.connect(lambda p: self.status.emit(f"Saved {os.path.basename(p)}"))
        w.signals.failed.connect(lambda m: self.status.emit(f"Problem: {m}"))
        QThreadPool.globalInstance().start(w)

    def _pair(self):
        return synth.stereo_from_depth(self.image, self.depth,
                                       self.strength.value(), self.conv.value())

    def _save_card(self) -> None:
        if not self._ready():
            return
        path = _ask_save(self, "Save stereo card", "from-photo-par.jpg",
                         "JPEG (*.jpg);;PNG (*.png)")
        if path:
            L, R = self._pair()
            save(render.side_by_side(L, R, "parallel",
                                     render.CardStyle(gutter=8, border=1)), path)
            self.status.emit(f"Saved {os.path.basename(path)}")

    def _save_anaglyph(self) -> None:
        if not self._ready():
            return
        path = _ask_save(self, "Save anaglyph", "from-photo-anaglyph.jpg",
                         "JPEG (*.jpg);;PNG (*.png)")
        if path:
            L, R = self._pair()
            save(render.anaglyph(L, R, "dubois"), path)
            self.status.emit(f"Saved {os.path.basename(path)}")


# ==================================================================== text

class TextTab(StudioTab):

    def __init__(self):
        super().__init__()
        self.result: np.ndarray | None = None
        self.pattern: np.ndarray | None = None

        self.text = QPlainTextEdit("HOBO\nCHOCOLATE")
        self.text.setMaximumHeight(96)
        self.text.textChanged.connect(self._queue)

        self.kind = ComboBox()
        self.kind.addItems(["Magic-Eye autostereogram", "Floating 3D text (stereo card)",
                            "Floating 3D text (anaglyph)"])
        self.kind.currentIndexChanged.connect(self._queue)

        self.preview = Preview()

        self.sep = ValueSlider("Eye separation", 60, 200, 128, 0, " px")
        self.mu = ValueSlider("Depth", 0.1, 0.6, 0.38, 2)
        self.bevel = ValueSlider("Bevel", 0.0, 1.0, 0.5, 2)
        self.soft = ValueSlider("Softness", 0.0, 6.0, 2.0, 1)
        for s in (self.sep, self.mu, self.bevel, self.soft):
            s.valueChanged.connect(self._queue)

        self.colours = ComboBox()
        self.colours.addItems(["full colour dots", "black & white dots",
                               "texture image…"])
        self.colours.currentIndexChanged.connect(self._colours_changed)
        self.dots = QCheckBox("Add convergence dots")
        self.dots.setChecked(True)
        self.dots.toggled.connect(self._queue)
        self.cross = QCheckBox("For cross-eyed viewing")
        self.cross.toggled.connect(self._queue)

        self.w = SpinBox()
        self.w.setRange(300, 4000)
        self.w.setValue(1000)
        self.h = SpinBox()
        self.h.setRange(200, 4000)
        self.h.setValue(650)
        for s in (self.w, self.h):
            s.setSingleStep(50)
            s.setSuffix(" px")
            s.valueChanged.connect(self._queue)

        self._build()
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(200)
        self._debounce.timeout.connect(self._render)
        self._queue()

    def _build(self) -> None:
        # ---- left: the words and how they are drawn
        words = Section("Words").add(self.text)
        words.add_note("One line per row.")

        lettering = Section("Lettering").add(self.bevel, self.soft)

        canvas = Section("Canvas")
        canvas.add_row("Width", self.w)
        canvas.add_row("Height", self.h)

        # ---- right: how it becomes a stereogram, and the output
        kind = Section("Kind").add(self.kind)
        stereo = Section("Stereogram").add(
            self.sep, self.mu, self.colours, self.dots, self.cross)
        export = Section("Export").add(
            action_button("Save…", self._save, primary=True))

        self._assemble(
            sidebar(words, lettering, canvas),
            _centre((self.preview, 1)),
            sidebar(kind, stereo, export))

    def _colours_changed(self, idx: int) -> None:
        if idx == 2:
            p, _ = QFileDialog.getOpenFileName(self, "Choose a texture",
                                               os.path.expanduser("~"),
                                               "Images (*.jpg *.jpeg *.png *.bmp)")
            self.pattern = load(p).bgr if p else None
            if self.pattern is None:
                self.colours.setCurrentIndex(0)
                return
        else:
            self.pattern = None
        self._queue()

    def _queue(self) -> None:
        self._debounce.start()

    def _render(self) -> None:
        txt = self.text.toPlainText() or " "
        w, h = int(self.w.value()), int(self.h.value())
        kind = self.kind.currentIndex()
        try:
            if kind == 0:
                depth = textgen.text_depth_map(txt, w, h, bevel=self.bevel.value(),
                                               softness=self.soft.value())
                img = textgen.autostereogram(
                    depth, pattern=self.pattern, eye_separation=int(self.sep.value()),
                    mu=self.mu.value(), cross_eyed=self.cross.isChecked(),
                    colours=2 if self.colours.currentIndex() == 1 else 256, seed=11)
                if self.dots.isChecked():
                    img = textgen.guide_dots(img, int(self.sep.value()))
            else:
                L, R = textgen.text_stereo_pair(txt, w, h, strength=0.5,
                                                bevel=self.bevel.value())
                if kind == 1:
                    mode = "cross" if self.cross.isChecked() else "parallel"
                    img = render.side_by_side(L, R, mode,
                                              render.CardStyle(gutter=8, border=1))
                else:
                    img = render.anaglyph(L, R, "dubois")
        except Exception as exc:  # noqa: BLE001
            self.status.emit(f"Problem: {exc}")
            return
        self.result = img
        self.preview.show_image(img)
        self.status.emit("Ready.")

    def _save(self) -> None:
        if self.result is None:
            return
        path = _ask_save(self, "Save", "stereogram.png", "PNG (*.png);;JPEG (*.jpg)")
        if path:
            save(self.result, path)
            self.status.emit(f"Saved {os.path.basename(path)}")


# =========================================================== contact sheet

class SheetTab(StudioTab):

    def __init__(self):
        super().__init__()
        self.cards: list[np.ndarray] = []
        self.preview = Preview()
        self.preview.clear_view("No cards added yet.")

        self.cols = SpinBox()
        self.cols.setRange(1, 4)
        self.cols.setValue(1)
        self.pw = SpinBox()
        self.pw.setRange(300, 6000)
        self.pw.setValue(1700)
        self.pw.setSuffix(" px")
        self.ph = SpinBox()
        self.ph.setRange(300, 8000)
        self.ph.setValue(2200)
        self.ph.setSuffix(" px")
        for s in (self.cols, self.pw, self.ph):
            s.setSingleStep(50)
            s.valueChanged.connect(self._render)

        self.listing = QLabel("No cards added yet.")
        self.listing.setObjectName("hint")
        self.listing.setWordWrap(True)

        cards = Section("Cards").add(
            action_button("Add finished stereo cards…", self._add, primary=True),
            action_button("Clear", self._clear),
            self.listing)

        page = Section("Page")
        page.add_row("Columns", self.cols)
        page.add_row("Width", self.pw)
        page.add_row("Height", self.ph)

        export = Section("Export").add(
            action_button("Save sheet…", self._save, primary=True))

        self._assemble(
            sidebar(cards),
            _centre((self.preview, 1)),
            sidebar(page, export))

    def _add(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Choose stereo cards", os.path.expanduser("~"),
            "Images (*.jpg *.jpeg *.png *.tif *.tiff)")
        for p in paths:
            try:
                self.cards.append(load(p).bgr)
            except Exception:
                continue
        self._render()

    def _clear(self) -> None:
        self.cards.clear()
        self.preview.clear_view("No cards added yet.")
        self.listing.setText("No cards added yet.")

    def _sheet(self) -> np.ndarray | None:
        if not self.cards:
            return None
        return render.contact_sheet(self.cards, int(self.cols.value()),
                                    page=(int(self.pw.value()), int(self.ph.value())))

    def _render(self) -> None:
        self.listing.setText(f"{len(self.cards)} card(s) on the page."
                             if self.cards else "No cards added yet.")
        sheet = self._sheet()
        if sheet is None:
            return
        self.preview.show_image(fit_within(sheet, 900, 1200))

    def _save(self) -> None:
        sheet = self._sheet()
        if sheet is None:
            QMessageBox.information(self, APP_NAME, "Add some cards first.")
            return
        path = _ask_save(self, "Save sheet", "sheet.jpg", "JPEG (*.jpg);;PNG (*.png)")
        if path:
            save(sheet, path)
            self.status.emit(f"Saved {os.path.basename(path)}")


# ============================================================ main window

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        # Three panes need more room across than the old two did.
        self.resize(1460, 920)
        self.setMinimumSize(880, 600)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.pair_tab = PairTab()
        self.single_tab = SingleTab()
        self.text_tab = TextTab()
        self.sheet_tab = SheetTab()
        self.tabs.addTab(self.pair_tab, "Stereo Pair")
        self.tabs.addTab(self.single_tab, "Single Photo → 3D")
        self.tabs.addTab(self.text_tab, "Text")
        self.tabs.addTab(self.sheet_tab, "Contact Sheet")
        self.setCentralWidget(self.tabs)

        for t in self._tabs():
            t.status.connect(self.statusBar().showMessage)
        self.statusBar().showMessage("Ready.")

        # Heartbeat: while the GUI thread is healthy it keeps pushing the
        # watchdog back. If it ever stops, the watchdog fires from its own
        # thread and dumps every stack into the log -- which is the only way
        # to see inside a freeze after the fact.
        self._heartbeat = QTimer(self)
        self._heartbeat.timeout.connect(lambda: diagnostics.arm_watchdog(12.0))
        self._heartbeat.start(2000)
        diagnostics.arm_watchdog(12.0)

        swap = QAction("Swap left / right", self)
        swap.setShortcut(QKeySequence("X"))
        swap.triggered.connect(self.pair_tab._swap)
        self.addAction(swap)
        self._swap_action = swap

        # Last: the View menu lists the swap action above.
        self._menus()

    # ------------------------------------------------------------- menus
    def _tabs(self) -> tuple:
        return (self.pair_tab, self.single_tab, self.text_tab, self.sheet_tab)

    def _menus(self) -> None:
        bar = self.menuBar()

        file_menu = bar.addMenu("&File")
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view = bar.addMenu("&View")

        appearance = view.addMenu("&Theme")
        self._theme_actions = {}
        group = QActionGroup(self)
        group.setExclusive(True)
        for name in theme.NAMES:
            act = QAction(name.capitalize(), self, checkable=True)
            act.setChecked(theme.current() == name)
            act.triggered.connect(lambda _c, n=name: self._set_theme(n))
            group.addAction(act)
            appearance.addAction(act)
            self._theme_actions[name] = act

        flip = QAction("Switch light / dark", self)
        flip.setShortcut(QKeySequence("Ctrl+T"))
        flip.triggered.connect(lambda: self._set_theme(theme.other()))
        view.addAction(flip)

        view.addSeparator()
        for side, key, label in (("left", "Ctrl+1", "Show &left panel"),
                                 ("right", "Ctrl+2", "Show &right panel")):
            act = QAction(label, self, checkable=True)
            act.setChecked(True)
            act.setShortcut(QKeySequence(key))
            act.toggled.connect(lambda on, s=side: self._show_panels(s, on))
            view.addAction(act)

        view.addSeparator()
        view.addAction(self._swap_action)

        help_menu = bar.addMenu("&Help")
        about = QAction("&About Stereogram Studio", self)
        about.triggered.connect(self._about)
        help_menu.addAction(about)

    def _set_theme(self, name: str) -> None:
        theme.apply(QApplication.instance(), name)
        theme.remember(name)
        act = self._theme_actions.get(name)
        if act is not None and not act.isChecked():
            act.setChecked(True)
        self.statusBar().showMessage(f"{name.capitalize()} theme.", 2000)

    def _show_panels(self, side: str, on: bool) -> None:
        for t in self._tabs():
            t.set_panel_visible(side, on)

    def _about(self) -> None:
        QMessageBox.about(
            self, f"About {APP_NAME}",
            f"<h3>{APP_NAME}</h3>"
            "<p>Stereograms, anaglyphs and 3-D GIFs from a pair of "
            "photographs, a single photograph, or typed text.</p>"
            "<p>Built with Claude for hobochocolate.com.<br>"
            "<a href='https://hobochocolate.com/stereogram-studio'>"
            "hobochocolate.com/stereogram-studio</a></p>")


def main() -> int:
    # Qt reads the plugin path when the platform plugin loads, which is here.
    _scrub_cv2_qt_plugins()
    log_path = diagnostics.start()

    # Leave the desktop a core to breathe with. OpenCV will happily saturate
    # every thread it can find, and on a machine doing compositing at the same
    # time that reads as the whole system locking up.
    try:
        cv2.setNumThreads(max(1, (os.cpu_count() or 2) - 1))
        diagnostics.note(f"opencv threads capped to {cv2.getNumThreads()}")
    except Exception:
        pass

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName("HoboChocolate")
    # Before the window is built, so nothing is drawn in the wrong colours.
    theme.apply(app, theme.saved())
    win = MainWindow()
    win.show()
    diagnostics.note(f"window shown; logging to {log_path}")
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
