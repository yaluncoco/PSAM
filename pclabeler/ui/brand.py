"""The three-return mark, redrawn from the supplied reference for every icon size."""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer

MARK = b"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48">
<circle cx="12.3" cy="12.8" r="8.4" fill="#646464"/>
<g stroke="#646464" stroke-width="2.9" fill="none">
<circle cx="35.6" cy="24.6" r="7.05"/>
<circle cx="16.1" cy="35.1" r="7.05"/>
</g></svg>"""
SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def mark_image(size):
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    renderer = QSvgRenderer(MARK if size > 20 else MARK.replace(b"2.9", b"3.55"))
    renderer.render(p)
    p.end()
    return pix


def app_icon():
    result = QIcon()
    for side in SIZES:
        result.addPixmap(mark_image(side))
    return result
