"""Light and dark themes for Stereogram Studio.

One place for every colour in the interface. Widgets never hard-code a
colour; they take an object name (``setObjectName``) and let the stylesheet
below paint them, which is what makes switching themes at runtime a single
call to :func:`apply` rather than a tour of every widget in the program.

Both palettes are built round the same light blue so the app reads the same
way in either mode. Contrast was checked against WCAG AA: body text clears
7:1 on its own background, muted text and the blue clear 4.5:1, and white on
the blue buttons clears 5.4:1.
"""
from __future__ import annotations

import os
import tempfile

from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QPalette

#: Theme names, in the order they appear in the View menu.
NAMES = ("light", "dark")

LIGHT = {
    "window":       "#eef4f9",   # the surface everything sits on
    "surface":      "#ffffff",   # cards, panels, the tab body
    "surface_alt":  "#e3edf5",   # inputs, slider grooves, hover states
    "border":       "#c9dbe8",
    "text":         "#0f2231",
    "muted":        "#5a7384",   # read-outs, captions, help text
    "accent":       "#0a6fa8",   # buttons, slider fill, focus
    "accent_hover": "#0b84c7",
    "accent_soft":  "#d6e9f6",   # selected tab, checked check-box tint
    "accent_text":  "#ffffff",   # text drawn on top of accent
    "preview":      "#d7e3ec",   # backdrop behind the image being viewed
    "warn":         "#8a5a00",   # the eye-comfort note
}

DARK = {
    "window":       "#0c1520",
    "surface":      "#13202c",
    "surface_alt":  "#1b2a38",
    "border":       "#27394a",
    "text":         "#e4eef6",
    "muted":        "#90a7b9",
    "accent":       "#38bdf8",
    "accent_hover": "#7dd3fc",
    "accent_soft":  "#1d3a4f",
    "accent_text":  "#06212e",
    "preview":      "#080e14",
    "warn":         "#e0b341",
}

PALETTES = {"light": LIGHT, "dark": DARK}

#: The theme in force. Read it with :func:`current`.
_current = "light"


def colours(name: str | None = None) -> dict:
    """The colour table for `name`, or for the theme in force."""
    return PALETTES.get(name or _current, LIGHT)


def current() -> str:
    return _current


def other(name: str | None = None) -> str:
    """The theme that isn't this one -- for a single toggle action."""
    return "dark" if (name or _current) == "light" else "light"


# ------------------------------------------------------------------ palette

def _qpalette(c: dict) -> QPalette:
    """A QPalette matching the table.

    Worth setting even though the stylesheet does most of the painting:
    Qt uses the palette for things no stylesheet reaches -- text cursors,
    the file dialog, tooltips, and anything drawn by a native style.
    """
    p = QPalette()
    g = QPalette.ColorRole
    p.setColor(g.Window, QColor(c["window"]))
    p.setColor(g.WindowText, QColor(c["text"]))
    p.setColor(g.Base, QColor(c["surface"]))
    p.setColor(g.AlternateBase, QColor(c["surface_alt"]))
    p.setColor(g.Text, QColor(c["text"]))
    p.setColor(g.PlaceholderText, QColor(c["muted"]))
    p.setColor(g.Button, QColor(c["surface_alt"]))
    p.setColor(g.ButtonText, QColor(c["text"]))
    p.setColor(g.Highlight, QColor(c["accent"]))
    p.setColor(g.HighlightedText, QColor(c["accent_text"]))
    p.setColor(g.Link, QColor(c["accent_hover"]))
    p.setColor(g.ToolTipBase, QColor(c["surface"]))
    p.setColor(g.ToolTipText, QColor(c["text"]))
    # `palette(mid)` is used by a few older inline styles for muted text.
    p.setColor(g.Mid, QColor(c["muted"]))
    p.setColor(g.Dark, QColor(c["border"]))
    p.setColor(g.Light, QColor(c["surface"]))
    for role in (g.WindowText, g.Text, g.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(c["muted"]))
    return p


# -------------------------------------------------------------------- icons

#: Qt stylesheets can't rotate a border into a chevron and won't take a
#: `data:` URL, so the three glyphs the controls need are written out as
#: small SVGs -- recoloured for whichever theme is going on.
_GLYPHS = {
    "chevron-down": "M2.6 4.6 6 8l3.4-3.4",
    "chevron-up":   "M2.6 7.4 6 4l3.4 3.4",
    "check":        "M2.6 6.3 4.9 8.6 9.4 3.6",
}
_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" '
        'viewBox="0 0 12 12"><path d="%s" fill="none" stroke="%s" '
        'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>')


def _write_icons(name: str, c: dict) -> str:
    """Write the glyphs for this theme and return the folder, or "".

    An empty return means the caller leaves the image rules out and Qt
    draws its own arrows -- plainer, but never a missing glyph.
    """
    try:
        folder = os.path.join(tempfile.gettempdir(),
                              "stereogram-studio-icons", name)
        os.makedirs(folder, exist_ok=True)
        for name, path in _GLYPHS.items():
            ink = c["accent_text"] if name == "check" else c["muted"]
            target = os.path.join(folder, name + ".svg")
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(_SVG % (path, ink))
        # Backslashes would be read as escapes inside a stylesheet url().
        return folder.replace("\\", "/")
    except OSError:
        return ""


_ICON_RULES = """
QComboBox::down-arrow { image: url(%(icons)s/chevron-down.svg); width: 12px; height: 12px; }
QSpinBox::up-arrow    { image: url(%(icons)s/chevron-up.svg);   width: 12px; height: 12px; }
QSpinBox::down-arrow  { image: url(%(icons)s/chevron-down.svg); width: 12px; height: 12px; }
QCheckBox::indicator:checked { image: url(%(icons)s/check.svg); }
"""


# --------------------------------------------------------------- stylesheet

#: `%(name)s` rather than `str.format`, because QSS is mostly braces.
_QSS = """
QWidget {
    color: %(text)s;
    font-size: 13px;
}
QMainWindow, QDialog { background: %(window)s; }

/* ---------------------------------------------------------------- tabs */
QTabWidget::pane {
    background: %(window)s;
    border: none;
    border-top: 1px solid %(border)s;
    top: -1px;
}
QTabBar { qproperty-drawBase: 0; background: transparent; }
QTabBar::tab {
    background: transparent;
    color: %(muted)s;
    padding: 9px 18px;
    margin-right: 2px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 600;
}
QTabBar::tab:hover { color: %(text)s; background: %(surface_alt)s; }
QTabBar::tab:selected {
    color: %(accent)s;
    background: %(surface)s;
    border-bottom: 2px solid %(accent)s;
}

/* ------------------------------------------------------------- sections */
/* A titled card. The sidebars are columns of these. */
QFrame#section {
    background: %(surface)s;
    border: 1px solid %(border)s;
    border-radius: 10px;
}
QLabel#section-title {
    color: %(accent)s;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.2px;
    background: transparent;
}
QLabel#section-note, QLabel#slider-readout, QLabel#hint {
    color: %(muted)s;
    background: transparent;
}
QLabel#slider-readout { font-size: 12px; }
QLabel#hint { font-size: 11px; }
QLabel#verdict { font-size: 14px; font-weight: 600; background: transparent; }
QLabel#warn { color: %(warn)s; background: transparent; }
QFrame#section QLabel { background: transparent; }

/* ---------------------------------------------------------- drop target */
QFrame#dropzone {
    background: %(surface)s;
    border: 2px dashed %(border)s;
    border-radius: 10px;
}
QFrame#dropzone:hover { border-color: %(accent_hover)s; }
QFrame#dropzone[hot="true"] {
    border: 2px solid %(accent)s;
    background: %(accent_soft)s;
}
QFrame#dropzone QLabel { background: transparent; }
QLabel#dropzone-title { font-weight: 700; }
QLabel#dropzone-name { color: %(muted)s; font-size: 11px; }

/* -------------------------------------------------------------- preview */
QLabel#preview {
    background: %(preview)s;
    border: 1px solid %(border)s;
    border-radius: 10px;
    color: %(muted)s;
}

/* -------------------------------------------------------------- buttons */
QPushButton {
    background: %(surface_alt)s;
    color: %(text)s;
    border: 1px solid %(border)s;
    border-radius: 7px;
    padding: 7px 12px;
    font-weight: 600;
}
QPushButton:hover { border-color: %(accent)s; color: %(accent)s; }
QPushButton:pressed { background: %(accent_soft)s; }
QPushButton:disabled { color: %(muted)s; border-color: %(border)s; }
QPushButton[primary="true"] {
    background: %(accent)s;
    color: %(accent_text)s;
    border: 1px solid %(accent)s;
}
QPushButton[primary="true"]:hover {
    background: %(accent_hover)s;
    border-color: %(accent_hover)s;
    color: %(accent_text)s;
}
QPushButton[primary="true"]:disabled {
    background: %(surface_alt)s;
    color: %(muted)s;
    border-color: %(border)s;
}

/* --------------------------------------------------------------- inputs */
QComboBox, QSpinBox, QPlainTextEdit, QLineEdit {
    background: %(surface_alt)s;
    color: %(text)s;
    border: 1px solid %(border)s;
    border-radius: 7px;
    padding: 5px 8px;
    selection-background-color: %(accent)s;
    selection-color: %(accent_text)s;
}
QComboBox:hover, QSpinBox:hover { border-color: %(accent_hover)s; }
QComboBox:focus, QSpinBox:focus, QPlainTextEdit:focus, QLineEdit:focus {
    border-color: %(accent)s;
}
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView {
    background: %(surface)s;
    border: 1px solid %(border)s;
    border-radius: 7px;
    padding: 4px;
    outline: none;
    selection-background-color: %(accent)s;
    selection-color: %(accent_text)s;
}
QSpinBox::up-button, QSpinBox::down-button {
    background: transparent;
    border: none;
    width: 18px;
}

/* ----------------------------------------------------------- check-boxes */
QCheckBox { spacing: 8px; background: transparent; }
QCheckBox::indicator {
    width: 17px; height: 17px;
    border: 1px solid %(border)s;
    border-radius: 4px;
    background: %(surface_alt)s;
}
QCheckBox::indicator:hover { border-color: %(accent)s; }
QCheckBox::indicator:checked {
    background: %(accent)s;
    border-color: %(accent)s;
}

/* -------------------------------------------------------------- disabled */
/* The rules above set an explicit colour, which Qt would otherwise keep
   using when a control is switched off, so say what "off" looks like. */
QLabel:disabled, QCheckBox:disabled,
QComboBox:disabled, QSpinBox:disabled, QPlainTextEdit:disabled {
    color: %(muted)s;
}
QComboBox:disabled, QSpinBox:disabled {
    background: %(window)s;
    border-color: %(border)s;
}
QCheckBox::indicator:disabled {
    background: %(window)s;
    border-color: %(border)s;
}
QCheckBox::indicator:checked:disabled {
    background: %(muted)s;
    border-color: %(muted)s;
}
QSlider::sub-page:horizontal:disabled {
    background: %(border)s;
    border-color: %(border)s;
}
QSlider::handle:horizontal:disabled {
    background: %(window)s;
    border-color: %(border)s;
}

/* --------------------------------------------------------------- sliders */
QSlider::groove:horizontal {
    height: 5px;
    background: %(surface_alt)s;
    border: 1px solid %(border)s;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    height: 5px;
    background: %(accent)s;
    border: 1px solid %(accent)s;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 15px;
    height: 15px;
    margin: -6px 0;
    border-radius: 8px;
    background: %(surface)s;
    border: 2px solid %(accent)s;
}
QSlider::handle:horizontal:hover { background: %(accent_soft)s; }
QSlider::handle:horizontal:pressed { background: %(accent)s; }
QSlider:focus::handle:horizontal { border-color: %(accent_hover)s; }

/* ------------------------------------------------------------- progress */
QProgressBar {
    background: %(surface_alt)s;
    border: 1px solid %(border)s;
    border-radius: 7px;
    height: 14px;
    text-align: center;
    color: %(text)s;
    font-size: 11px;
}
QProgressBar::chunk { background: %(accent)s; border-radius: 6px; }

/* ----------------------------------------------------------- scrolling */
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical {
    background: transparent;
    width: 11px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: %(border)s;
    border-radius: 5px;
    min-height: 32px;
}
QScrollBar::handle:vertical:hover { background: %(muted)s; }
QScrollBar:horizontal { background: transparent; height: 11px; }
QScrollBar::handle:horizontal {
    background: %(border)s;
    border-radius: 5px;
    min-width: 32px;
}
QScrollBar::handle:horizontal:hover { background: %(muted)s; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

/* --------------------------------------------------------------- chrome */
QSplitter::handle { background: transparent; }
QSplitter::handle:horizontal { width: 8px; }
QSplitter::handle:horizontal:hover { background: %(accent_soft)s; }

QMenuBar { background: %(window)s; color: %(text)s; border: none; }
QMenuBar::item { padding: 6px 11px; background: transparent; }
QMenuBar::item:selected { background: %(surface_alt)s; border-radius: 5px; }
QMenu {
    background: %(surface)s;
    border: 1px solid %(border)s;
    border-radius: 8px;
    padding: 5px;
}
QMenu::item { padding: 6px 22px 6px 14px; border-radius: 5px; }
QMenu::item:selected { background: %(accent)s; color: %(accent_text)s; }
QMenu::separator { height: 1px; background: %(border)s; margin: 4px 8px; }

QStatusBar {
    background: %(window)s;
    color: %(muted)s;
    border-top: 1px solid %(border)s;
}
QStatusBar::item { border: none; }

QToolTip {
    background: %(surface)s;
    color: %(text)s;
    border: 1px solid %(border)s;
    border-radius: 6px;
    padding: 4px 7px;
}

QGroupBox {
    background: %(surface)s;
    border: 1px solid %(border)s;
    border-radius: 9px;
    margin-top: 10px;
    padding: 10px 10px 8px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 11px;
    padding: 0 5px;
    color: %(accent)s;
}
"""


def stylesheet(name: str | None = None) -> str:
    c = colours(name)
    qss = _QSS % c
    icons = _write_icons(name or _current, c)
    if icons:
        qss += _ICON_RULES % {"icons": icons}
    return qss


# ------------------------------------------------------------------- apply

def apply(app, name: str) -> None:
    """Put `name` into force across the whole application."""
    global _current
    if name not in PALETTES:
        name = "light"
    _current = name
    # Fusion draws the same on every desktop, which matters here: the stock
    # GTK-flavoured style ignores several of the rules above.
    try:
        app.setStyle("Fusion")
    except Exception:  # noqa: BLE001 -- a missing style is not fatal
        pass
    app.setPalette(_qpalette(colours(name)))
    app.setStyleSheet(stylesheet(name))
    _repolish(app)


def _repolish(app) -> None:
    """Make live widgets pick up the new rules.

    Setting a stylesheet on the application re-polishes automatically, but
    property-based selectors (``[primary="true"]``, ``[hot="true"]``) are
    only re-evaluated when the widget itself is unpolished and polished
    again, so do that by hand.
    """
    for w in app.allWidgets():
        style = w.style()
        style.unpolish(w)
        style.polish(w)
        w.update()


# ---------------------------------------------------------------- settings

def _settings() -> QSettings:
    return QSettings("HoboChocolate", "Stereogram Studio")


def system_scheme() -> str:
    """Whatever the desktop is set to, as far as Qt can tell."""
    try:
        from PySide6.QtCore import Qt as _Qt
        from PySide6.QtGui import QGuiApplication

        hints = QGuiApplication.styleHints()
        if hints is not None and hints.colorScheme() == _Qt.ColorScheme.Dark:
            return "dark"
    except Exception:  # noqa: BLE001 -- older Qt, or no GUI application yet
        pass
    return "light"


def saved() -> str:
    """The theme chosen last time; first time round, follow the desktop."""
    value = _settings().value("theme", "")
    return value if value in PALETTES else system_scheme()


def remember(name: str) -> None:
    _settings().setValue("theme", name)
