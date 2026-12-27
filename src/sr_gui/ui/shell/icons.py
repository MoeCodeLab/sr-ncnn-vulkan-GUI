"""Crisp HiDPI vector icons for navigation, branding, empty states, and tables."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QTableView


def _draw_glyph(painter: QPainter, name: str, size: float) -> None:
    s = size
    if name == "image":
        painter.drawRoundedRect(QRectF(s * 0.14, s * 0.18, s * 0.72, s * 0.64), 2.2, 2.2)
        painter.drawEllipse(QPointF(s * 0.36, s * 0.40), s * 0.08, s * 0.08)
        pts = QPolygonF(
            [
                QPointF(s * 0.20, s * 0.76),
                QPointF(s * 0.46, s * 0.54),
                QPointF(s * 0.60, s * 0.66),
                QPointF(s * 0.72, s * 0.52),
                QPointF(s * 0.84, s * 0.70),
            ]
        )
        painter.drawPolyline(pts)
    elif name == "video":
        painter.drawRoundedRect(QRectF(s * 0.12, s * 0.24, s * 0.54, s * 0.52), 2.2, 2.2)
        tri = QPolygonF(
            [
                QPointF(s * 0.68, s * 0.40),
                QPointF(s * 0.88, s * 0.28),
                QPointF(s * 0.88, s * 0.72),
                QPointF(s * 0.68, s * 0.60),
            ]
        )
        painter.drawPolygon(tri)
    elif name == "compare":
        painter.drawRoundedRect(QRectF(s * 0.14, s * 0.20, s * 0.72, s * 0.60), 2.2, 2.2)
        painter.drawLine(QPointF(s * 0.50, s * 0.12), QPointF(s * 0.50, s * 0.88))
        painter.drawLine(QPointF(s * 0.30, s * 0.50), QPointF(s * 0.38, s * 0.42))
        painter.drawLine(QPointF(s * 0.30, s * 0.50), QPointF(s * 0.38, s * 0.58))
        painter.drawLine(QPointF(s * 0.70, s * 0.50), QPointF(s * 0.62, s * 0.42))
        painter.drawLine(QPointF(s * 0.70, s * 0.50), QPointF(s * 0.62, s * 0.58))
    elif name == "play":
        painter.drawRoundedRect(QRectF(s * 0.14, s * 0.18, s * 0.72, s * 0.64), 3.0, 3.0)
        tri = QPolygonF(
            [
                QPointF(s * 0.41, s * 0.35),
                QPointF(s * 0.66, s * 0.50),
                QPointF(s * 0.41, s * 0.65),
            ]
        )
        painter.drawPolygon(tri)
    elif name == "models":
        top = QPolygonF(
            [
                QPointF(s * 0.50, s * 0.16),
                QPointF(s * 0.84, s * 0.34),
                QPointF(s * 0.50, s * 0.52),
                QPointF(s * 0.16, s * 0.34),
            ]
        )
        painter.drawPolygon(top)
        mid = QPolygonF(
            [
                QPointF(s * 0.16, s * 0.52),
                QPointF(s * 0.50, s * 0.70),
                QPointF(s * 0.84, s * 0.52),
            ]
        )
        painter.drawPolyline(mid)
        bot = QPolygonF(
            [
                QPointF(s * 0.16, s * 0.68),
                QPointF(s * 0.50, s * 0.86),
                QPointF(s * 0.84, s * 0.68),
            ]
        )
        painter.drawPolyline(bot)
    elif name == "settings":
        for y_frac, knob_x in ((0.28, 0.36), (0.50, 0.66), (0.72, 0.44)):
            y = s * y_frac
            painter.drawLine(QPointF(s * 0.16, y), QPointF(s * 0.84, y))
            painter.setBrush(painter.pen().color())
            painter.drawEllipse(QPointF(s * knob_x, y), s * 0.08, s * 0.08)
            painter.setBrush(Qt.BrushStyle.NoBrush)
    elif name == "about":
        painter.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.36, s * 0.36)
        painter.drawLine(QPointF(s * 0.50, s * 0.46), QPointF(s * 0.50, s * 0.70))
        painter.setBrush(painter.pen().color())
        painter.drawEllipse(QPointF(s * 0.50, s * 0.32), s * 0.04, s * 0.04)
        painter.setBrush(Qt.BrushStyle.NoBrush)
    elif name == "upload":
        painter.drawLine(QPointF(s * 0.50, s * 0.66), QPointF(s * 0.50, s * 0.22))
        painter.drawLine(QPointF(s * 0.34, s * 0.38), QPointF(s * 0.50, s * 0.22))
        painter.drawLine(QPointF(s * 0.66, s * 0.38), QPointF(s * 0.50, s * 0.22))
        tray = QPolygonF(
            [
                QPointF(s * 0.18, s * 0.62),
                QPointF(s * 0.18, s * 0.80),
                QPointF(s * 0.82, s * 0.80),
                QPointF(s * 0.82, s * 0.62),
            ]
        )
        painter.drawPolyline(tray)
    elif name == "warning":
        tri = QPolygonF(
            [
                QPointF(s * 0.50, s * 0.16),
                QPointF(s * 0.86, s * 0.82),
                QPointF(s * 0.14, s * 0.82),
            ]
        )
        painter.drawPolygon(tri)
        painter.drawLine(QPointF(s * 0.50, s * 0.40), QPointF(s * 0.50, s * 0.62))
        painter.setBrush(painter.pen().color())
        painter.drawEllipse(QPointF(s * 0.50, s * 0.72), s * 0.035, s * 0.035)
        painter.setBrush(Qt.BrushStyle.NoBrush)


def _render_pixmap(name: str, color: str, size: int, pen_width: float = 1.55) -> QPixmap:
    dpr = 2.0
    px = int(round(size * dpr))
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(dpr)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), pen_width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    _draw_glyph(painter, name, float(size))
    painter.end()
    return pixmap


def build_nav_icon(
    name: str,
    normal_color: str,
    active_color: str,
    size: int = 18,
) -> QIcon:
    """Create a crisp 2x HiDPI vector ``QIcon`` with off/on states for ``NavRail``."""
    icon = QIcon()
    normal_pm = _render_pixmap(name, normal_color, size)
    active_pm = _render_pixmap(name, active_color, size)
    icon.addPixmap(normal_pm, QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(active_pm, QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(active_pm, QIcon.Mode.Active, QIcon.State.On)
    return icon


def build_app_logo_pixmap(size: int, accent_color: str) -> QPixmap:
    """Render a minimal rounded-square brand mark symbolizing 1x-to-4x upscaling."""
    dpr = 2.0
    px = int(round(size * dpr))
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(dpr)

    s = float(size)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(accent_color))
    painter.drawRoundedRect(QRectF(0.0, 0.0, s, s), s * 0.24, s * 0.24)

    # Diagonal upscale arrow + subtle frame corner
    pen = QPen(QColor("#FFFFFF"), max(1.6, s * 0.09))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.drawLine(QPointF(s * 0.28, s * 0.72), QPointF(s * 0.72, s * 0.28))
    painter.drawLine(QPointF(s * 0.44, s * 0.28), QPointF(s * 0.72, s * 0.28))
    painter.drawLine(QPointF(s * 0.72, s * 0.28), QPointF(s * 0.72, s * 0.56))
    painter.end()
    return pixmap


def build_app_icon(accent_color: str, *, icon_path: Path | None = None) -> QIcon:
    """Load the bundled application icon, or render a multi-size vector fallback."""
    if icon_path is not None and icon_path.is_file():
        file_icon = QIcon(str(icon_path))
        if not file_icon.isNull():
            return file_icon
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128):
        icon.addPixmap(build_app_logo_pixmap(sz, accent_color))
    return icon


def build_empty_icon_pixmap(kind: str, color: str, size: int = 40) -> QPixmap:
    """Render a soft large vector icon for empty states and drop zones."""
    return _render_pixmap(kind, color, size, pen_width=1.8)


def style_table_view(table: QTableView) -> None:
    """Apply consistent borderless, alternating, left-aligned styling to a ``QTableView``."""
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setWordWrap(False)
    v_header = table.verticalHeader()
    v_header.setVisible(False)
    v_header.setDefaultSectionSize(34)
    h_header = table.horizontalHeader()
    h_header.setHighlightSections(False)
    h_header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
