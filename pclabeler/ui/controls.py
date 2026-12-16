"""Small, theme-aware line icons and shared workstation controls."""

from __future__ import annotations

from functools import lru_cache
from PyQt6.QtCore import Qt, QRectF, QSize
from PyQt6.QtGui import QIcon, QPainter, QPixmap, QColor
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import (
    QComboBox,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionSpinBox,
    QSpinBox,
    QDoubleSpinBox,
)

_PATHS = {
    "open": "M3 18V5h6l2 2h9v3 M3 19l3-8h16l-3 8Z",
    "project": "M4 4h6l2 2h8v14H4Z M8 11h8 M8 15h5",
    "save": "M4 3h12l5 5v13H4Z M8 3v6h8V3 M8 21v-7h9v7",
    "export": "M4 15v5h16v-5 M12 16V3m-5 5 5-5 5 5",
    "plus": "M12 5V19 M5 12H19",
    "minus": "M5 12H19",
    "undo": "M8 4 3 9l5 5 M4 9h10a6 6 0 0 1 0 12h-2",
    "redo": "M16 4l5 5-5 5 M20 9H10a6 6 0 0 0 0 12h2",
    "fit": "M3 9V4h5 M16 4h5v5 M21 15v5h-5 M8 20H3v-5 M8 12h8 M12 8v8",
    "cube": "M12 2 3 7v10l9 5 9-5V7Z M3 7l9 5 9-5 M12 12v10",
    "sliders": "M4 7h5m4 0h7M4 17h9m4 0h3 M13 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0 M17 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
    "layers": "m3 7 9-5 9 5-9 5Z M3 12l9 5 9-5 M3 17l9 5 9-5",
    "cursor": "M5 4l15 7-7 2-2 7Z M14 14l6 6",
    "auto": "m11 3 2.2 6.8L20 12l-6.8 2.2L11 21l-2.2-6.8L2 12l6.8-2.2Z M19 2v5m-2.5-2.5h5",
    "play": "M6 4v16l13-8Z",
    "down": "m6 9 6 6 6-6",
    "up": "m6 15 6-6 6 6",
    "grid": "M3 4h18v16H3Z M3 12h18 M9 4v16 M15 4v16",
    "left": "M3 4h18v16H3Z M9 4v16 M5.8 8v8",
    "right": "M3 4h18v16H3Z M15 4v16 M18.2 8v8",
    "focus": "M8 3H3v5 M16 3h5v5 M21 16v5h-5 M8 21H3v-5",
    "target": "M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0 M12 2v5m0 10v5 M2 12h5m10 0h5",
    "search": "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0 M15 15l6 6",
    "trash": "M3 6h18M9 6V3h6v3 M6 6l1 15h10l1-15 M10 10v7m4-7v7",
    "tree": "M12 2 5 11h3l-5 6h18l-5-6h3Z M12 17v5",
    "info": "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M12 11v5m0-9v.6",
    "check": "M4 12l5 5L20 6",
    "cancel": "M6 6l12 12M6 18 18 6",
    "keyboard": "M2 5h20v14H2Z M6 9h.25M10 9h.25M14 9h.25M18 9h.25M6 12h.25M10 12h.25M14 12h.25M18 12h.25M8 15h8",
    "edit": "M4 16 16 4l4 4L8 20H4ZM13 7l4 4",
    "ghost": "M2 12Q12-3 22 12 12 27 2 12Z M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
}


@lru_cache(maxsize=120)
def icon(name: str, color: str = "#53534f") -> QIcon:
    if name == "logo":
        from .brand import app_icon

        return app_icon()
    else:
        body = f'<path d="{_PATHS[name]}" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
    svg = QSvgRenderer(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'.encode())
    pix = QPixmap(72, 72)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    svg.render(painter)
    painter.end()
    return QIcon(pix)


def swatch(rgb, radius=3) -> QIcon:
    pix = QPixmap(36, 36)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(*map(int, rgb)))
    painter.drawRoundedRect(QRectF(4, 4, 28, 28), radius * 2, radius * 2)
    painter.end()
    result = QIcon(pix)
    result.addPixmap(pix, QIcon.Mode.Disabled)
    return result


def label(text, style="subtle", wrap=False):
    widget = QLabel(text)
    widget.setObjectName(style)
    widget.setWordWrap(wrap)
    return widget


def button(text, style="", glyph=None, color="#53534f"):
    btn = QPushButton(text)
    btn.setObjectName(style)
    if glyph:
        btn.setIcon(icon(glyph, color))
        btn.setIconSize(QSize(17, 17))
    return btn


@lru_cache(maxsize=16)
def badge(glyph):
    pix = QPixmap(72, 72)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    from PyQt6.QtGui import QPen

    p.setPen(QPen(QColor("#dededb"), 3))
    p.setBrush(QColor("#fdfcf9"))
    p.drawEllipse(QRectF(2, 2, 68, 68))
    icon(glyph, "#dd7549").paint(p, 12, 12, 48, 48)
    p.end()
    result = QIcon(pix)
    result.addPixmap(pix, QIcon.Mode.Disabled)
    return result


class Combo(QComboBox):
    """Ignore incidental wheel events, and draw an unmistakable dropdown affordance."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(3)
        self.setMaxVisibleItems(18)
        self.setIconSize(QSize(21, 21))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def wheelEvent(self, event):
        event.ignore()

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        ink = "#bcd2e0" if self.property("dark") else "#807f7a"
        icon("down", ink).paint(p, self.width() - 22, (self.height() - 14) // 2, 14, 14)
        p.end()


class _ParameterField:
    """Draw symbols explicitly; some Windows styles leave styled steppers blank."""

    def wheelEvent(self, event):
        event.ignore()  # Scrolling the parameter sheet must never change a model setting.

    def paintEvent(self, event):
        super().paintEvent(event)
        opt = QStyleOptionSpinBox()
        self.initStyleOption(opt)
        painter = QPainter(self)
        painter.setPen(QColor("#585855"))
        for control, symbol in ((QStyle.SubControl.SC_SpinBoxUp, "+"), (QStyle.SubControl.SC_SpinBoxDown, "−")):
            rect = self.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, opt, control, self)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, symbol)
        painter.end()


class IntField(_ParameterField, QSpinBox):
    pass


class FloatField(_ParameterField, QDoubleSpinBox):
    pass


class StatusText(QLabel):
    """Keep long filenames, progress and model output from resizing the window."""

    def __init__(self, text=""):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setText(text)

    def setText(self, text, detail=""):
        self._full_text = text
        self._detail = detail
        self.setToolTip(text + ("\n" + detail if detail else ""))
        super().setText(
            self.fontMetrics().elidedText(text.replace("\n", "  "), Qt.TextElideMode.ElideRight, self.width())
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self._full_text, self._detail)
