"""Reusable bits of interface: drop zones, a preview that can animate, and
sliders that speak in real units rather than integer ticks.
"""
from __future__ import annotations

import os
from typing import Callable, Optional, Sequence

import cv2
import numpy as np
from PySide6.QtCore import (QObject, QRunnable, Qt, QThreadPool, QTimer,
                            Signal, Slot)
from PySide6.QtGui import QFont, QImage, QPixmap

from . import diagnostics
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QHBoxLayout,
                               QLabel, QLayout, QPushButton, QScrollArea,
                               QSizePolicy, QSlider, QSpinBox, QVBoxLayout,
                               QWidget)

IMAGE_FILTER = ("Images (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp);;"
                "All files (*)")


def to_pixmap(bgr: np.ndarray) -> QPixmap:
    if bgr is None or bgr.size == 0:
        return QPixmap()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w, _ = rgb.shape
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(img)


# ------------------------------------------------- controls that don't spin

class _NoWheel:
    """Mixin: let the mouse wheel scroll the panel, not change the value.

    Qt gives sliders, spin boxes and combo boxes a wheel handler, and they
    take precedence over the scroll area they sit in. Rolling the wheel to
    reach the bottom of a sidebar therefore drags whatever control happens
    to be under the pointer -- brightness, contrast, convergence -- and
    silently rewrites the picture on the way past.

    Ignoring the event hands it to the scroll area instead, so the wheel
    only ever scrolls. The controls are still adjustable by dragging, by
    clicking the groove, and by arrow keys / Page Up / Page Down once
    focused; `NoFocus` on the wheel also stops a stray roll from stealing
    focus from whatever the keyboard was aimed at.
    """

    def wheelEvent(self, event):  # noqa: N802 -- Qt's spelling
        event.ignore()


class Slider(_NoWheel, QSlider):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        # Default is WheelFocus, which would focus the slider on a roll-past.
        self.setFocusPolicy(Qt.StrongFocus)


class SpinBox(_NoWheel, QSpinBox):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.setFocusPolicy(Qt.StrongFocus)


class ComboBox(_NoWheel, QComboBox):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.setFocusPolicy(Qt.StrongFocus)


# --------------------------------------------------------------- threading

#: Strong references to workers that are still in flight. See Worker.
_live_workers: set["Worker"] = set()


class WorkerSignals(QObject):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(float, str)
    finished = Signal()

    def __init__(self):
        super().__init__()
        self.owner: "Worker | None" = None
        # This object was created on the GUI thread, so a bound-method
        # connection to it is a *queued* connection when `finished` is emitted
        # from the worker thread. That matters: it guarantees the worker is
        # released only after done/failed have already been delivered, because
        # queued signals keep their emission order.
        self.finished.connect(self._retire)

    @Slot()
    def _retire(self) -> None:
        _live_workers.discard(self.owner)
        self.owner = None


class Worker(QRunnable):
    """Run a callable off the GUI thread.

    The callable may accept a `progress` keyword; if it does, it gets one.

    Two lifetime hazards here, and both show up as an intermittent
    segmentation fault rather than an exception, which makes them easy to
    mistake for a hang:

    * `QThreadPool` owns a `QRunnable` and deletes it the moment `run()`
      returns. That can take the Python wrapper -- and the `WorkerSignals`
      QObject it holds -- down while a queued `done` signal is still waiting
      in the event loop, and delivering a signal from a destroyed sender
      crashes the process.
    * Nothing else keeps a reference to the worker, so ordinary garbage
      collection can do the same thing even sooner.

    So auto-delete is switched off and a strong reference is held until
    `finished` arrives back on the GUI thread.
    """

    def __init__(self, fn: Callable, *args, **kwargs):
        super().__init__()
        self.setAutoDelete(False)
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = WorkerSignals()
        self.signals.owner = self
        _live_workers.add(self)

    @Slot()
    def run(self) -> None:
        try:
            import inspect

            try:
                takes_progress = "progress" in inspect.signature(self.fn).parameters
            except (TypeError, ValueError):
                takes_progress = False
            if takes_progress:
                self.kwargs["progress"] = (
                    lambda f, m="": self.signals.progress.emit(float(f), str(m)))
            result = self.fn(*self.args, **self.kwargs)
        except Exception as exc:  # noqa: BLE001 -- surfaced in the UI
            import traceback
            traceback.print_exc()
            self.signals.failed.emit(str(exc))
        else:
            self.signals.done.emit(result)
        finally:
            self.signals.finished.emit()


# -------------------------------------------------------------- drop zone

class DropZone(QFrame):
    """A click-or-drag target for one image."""

    changed = Signal(str)

    def __init__(self, caption: str, parent=None):
        super().__init__(parent)
        self.setObjectName("dropzone")
        self.setAcceptDrops(True)
        self.setMinimumSize(190, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setCursor(Qt.PointingHandCursor)
        self.caption = caption
        self.path: Optional[str] = None
        self._pix: Optional[QPixmap] = None
        self._dialog_open = False

        self.thumb = QLabel(alignment=Qt.AlignCenter)
        self.thumb.setMinimumHeight(104)
        self.title = QLabel(caption, alignment=Qt.AlignCenter)
        self.title.setObjectName("dropzone-title")
        self.name = QLabel("drop an image, or click to browse",
                           alignment=Qt.AlignCenter, wordWrap=True)
        self.name.setObjectName("dropzone-name")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)
        lay.addWidget(self.title)
        lay.addWidget(self.thumb, 1)
        lay.addWidget(self.name)
        self._restyle(False)

    def _restyle(self, hot: bool) -> None:
        """Flip the `hot` property the stylesheet keys off."""
        self.setProperty("hot", "true" if hot else "false")
        # Property selectors are only re-tested on an unpolish/polish cycle.
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    # drag and drop
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._restyle(True)

    def dragLeaveEvent(self, e):
        self._restyle(False)

    def dropEvent(self, e):
        self._restyle(False)
        for url in e.mimeData().urls():
            p = url.toLocalFile()
            if p and os.path.isfile(p):
                self.set_path(p)
                break

    def mousePressEvent(self, e):
        # A second dialog opened on top of the first leaves the desktop with a
        # pointer grab it cannot get back, so refuse to re-enter.
        if self._dialog_open:
            return
        self._dialog_open = True
        # Qt's own dialog by default. The native one is routed through
        # xdg-desktop-portal / GTK, which drags a D-Bus round trip and a
        # separate toolkit into the middle of this; set
        # STEREOSTUDIO_NATIVE_DIALOG=1 to use it instead.
        options = QFileDialog.Option(0)
        if os.environ.get("STEREOSTUDIO_NATIVE_DIALOG", "") != "1":
            options |= QFileDialog.Option.DontUseNativeDialog
        try:
            diagnostics.note(f"BEGIN file dialog ({self.caption}) "
                             f"native={'yes' if options == QFileDialog.Option(0) else 'no'}")
            p, _ = QFileDialog.getOpenFileName(
                self, f"Choose the {self.caption} image",
                os.path.expanduser("~"), IMAGE_FILTER, "", options)
            diagnostics.note(f"END   file dialog ({self.caption}) -> "
                             f"{os.path.basename(p) if p else '(cancelled)'}")
        finally:
            self._dialog_open = False
        if p:
            self.set_path(p)

    def set_path(self, path: str) -> None:
        self.path = path
        self.name.setText(os.path.basename(path))
        self.thumb.setText("reading…")
        # Decoding even a thumbnail means decoding the whole JPEG, so it does
        # not belong on the GUI thread -- least of all immediately after a
        # file dialog has closed.
        w = Worker(self._read_thumbnail, path)
        w.signals.done.connect(self._thumbnail_ready)
        w.signals.failed.connect(lambda _m: self.thumb.setText("could not read that file"))
        QThreadPool.globalInstance().start(w)
        self.changed.emit(path)

    @staticmethod
    def _read_thumbnail(path: str) -> np.ndarray:
        from stereostudio.imaging import fit_within, load

        with diagnostics.Stage(f"thumbnail {os.path.basename(path)}"):
            return fit_within(load(path).bgr, 420, 300)

    def _thumbnail_ready(self, bgr: np.ndarray) -> None:
        self._pix = to_pixmap(bgr)
        self.thumb.setText("")
        self._refresh()

    def set_title(self, text: str) -> None:
        self.title.setText(text)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._refresh()

    def _refresh(self) -> None:
        if self._pix is None:
            return
        self.thumb.setPixmap(self._pix.scaled(
            max(32, self.thumb.width()), max(32, self.thumb.height()),
            Qt.KeepAspectRatio, Qt.SmoothTransformation))


# ----------------------------------------------------------------- preview

class Preview(QLabel):
    """Shows a still or plays a sequence of frames."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("preview")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(420, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setText("Load two images to begin")

        self._frames: list[QPixmap] = []
        self._i = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def show_image(self, bgr: np.ndarray) -> None:
        self._timer.stop()
        self._frames = [to_pixmap(bgr)]
        self._i = 0
        self._paint()

    def show_animation(self, frames: Sequence[np.ndarray], interval_ms: int = 120) -> None:
        self._timer.stop()
        self._frames = [to_pixmap(f) for f in frames]
        self._i = 0
        if not self._frames:
            return
        self._paint()
        if len(self._frames) > 1:
            self._timer.start(max(20, int(interval_ms)))

    def set_interval(self, ms: int) -> None:
        if self._timer.isActive():
            self._timer.start(max(20, int(ms)))

    def clear_view(self, message: str = "") -> None:
        self._timer.stop()
        self._frames = []
        self.setText(message)

    def _tick(self) -> None:
        if not self._frames:
            return
        self._i = (self._i + 1) % len(self._frames)
        self._paint()

    def _paint(self) -> None:
        if not self._frames:
            return
        pm = self._frames[self._i]
        self.setPixmap(pm.scaled(self.size() * 0.99, Qt.KeepAspectRatio,
                                 Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._paint()


# ------------------------------------------------------------------ slider

class ValueSlider(QWidget):
    """A float slider with a label and a live read-out."""

    valueChanged = Signal(float)

    def __init__(self, label: str, lo: float, hi: float, value: float = 0.0,
                 decimals: int = 2, suffix: str = "", steps: int = 400, parent=None):
        super().__init__(parent)
        self.lo, self.hi, self.steps = float(lo), float(hi), int(steps)
        self.decimals, self.suffix = decimals, suffix

        self.caption = QLabel(label)
        self.readout = QLabel("")
        self.readout.setObjectName("slider-readout")
        self.readout.setMinimumWidth(62)
        self.readout.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.slider = Slider(Qt.Horizontal)
        self.slider.setRange(0, self.steps)
        self.slider.valueChanged.connect(self._on_change)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.caption)
        top.addStretch(1)
        top.addWidget(self.readout)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 3, 0, 3)
        lay.setSpacing(3)
        lay.addLayout(top)
        lay.addWidget(self.slider)

        self.set_value(value)

    def _to_float(self, tick: int) -> float:
        return self.lo + (self.hi - self.lo) * tick / self.steps

    def _to_tick(self, v: float) -> int:
        if self.hi == self.lo:
            return 0
        return int(round((float(v) - self.lo) / (self.hi - self.lo) * self.steps))

    def value(self) -> float:
        return self._to_float(self.slider.value())

    def set_value(self, v: float) -> None:
        blocked = self.slider.blockSignals(True)
        self.slider.setValue(max(0, min(self.steps, self._to_tick(v))))
        self.slider.blockSignals(blocked)
        self._update_readout()

    def set_range(self, lo: float, hi: float) -> None:
        current = self.value()
        self.lo, self.hi = float(lo), float(hi)
        self.set_value(max(self.lo, min(self.hi, current)))

    def _update_readout(self) -> None:
        self.readout.setText(f"{self.value():.{self.decimals}f}{self.suffix}")

    def _on_change(self, _tick: int) -> None:
        self._update_readout()
        self.valueChanged.emit(self.value())


# ----------------------------------------------------------------- panels

class Section(QFrame):
    """A titled card holding one column of related controls.

    The sidebars are stacks of these. Grouping the controls visually is
    what lets the panel be split in two without the halves looking
    arbitrary, and it gives the eye somewhere to stop on the way down.
    """

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("section")
        self.title = QLabel(title.upper())
        self.title.setObjectName("section-title")

        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(7)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(13, 11, 13, 13)
        outer.setSpacing(9)
        outer.addWidget(self.title)
        outer.addLayout(self.body)

    def add(self, *items) -> "Section":
        """Add widgets and/or layouts, in order."""
        for item in items:
            if isinstance(item, QLayout):
                self.body.addLayout(item)
            else:
                self.body.addWidget(item)
        return self

    def add_row(self, label: str, *widgets) -> "Section":
        """A caption on the left, controls on the right."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(QLabel(label))
        row.addStretch(1)
        for w in widgets:
            row.addWidget(w)
        self.body.addLayout(row)
        return self

    def add_note(self, text: str) -> QLabel:
        """Small muted help text."""
        lab = QLabel(text)
        lab.setObjectName("hint")
        lab.setWordWrap(True)
        self.body.addWidget(lab)
        return lab


def sidebar(*sections, width: tuple[int, int] = (300, 400)) -> QScrollArea:
    """Stack `sections` into a scrollable column.

    Nothing inside reacts to the wheel (see `_NoWheel`), so rolling
    anywhere over the column scrolls it and changes no values.
    """
    inner = QWidget()
    col = QVBoxLayout(inner)
    col.setContentsMargins(10, 10, 10, 10)
    col.setSpacing(10)
    for s in sections:
        if isinstance(s, QLayout):
            col.addLayout(s)
        else:
            col.addWidget(s)
    col.addStretch(1)

    area = QScrollArea()
    area.setWidget(inner)
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setMinimumWidth(width[0])
    area.setMaximumWidth(width[1])
    return area


def heading(text: str) -> QLabel:
    """A bare section heading. Kept for anything not yet in a `Section`."""
    lab = QLabel(text.upper())
    lab.setObjectName("section-title")
    f = QFont()
    f.setBold(True)
    lab.setFont(f)
    return lab


def action_button(text: str, slot: Callable, primary: bool = False) -> QPushButton:
    b = QPushButton(text)
    b.clicked.connect(slot)
    b.setCursor(Qt.PointingHandCursor)
    if primary:
        # Keyed on by the stylesheet to fill the button with the accent.
        b.setProperty("primary", "true")
    return b
