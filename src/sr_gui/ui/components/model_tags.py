"""Localized model tag labels and theme-aware rounded pill delegate."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QCoreApplication, QModelIndex, QPersistentModelIndex, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem, QWidget

MODEL_TAGS_ROLE = int(Qt.ItemDataRole.UserRole) + 17

TAG_SOURCE_LABELS: dict[str, str] = {
    "anime": "动画",
    "manga": "漫画",
    "illustration": "插画",
    "photo": "写实",
    "grayscale": "黑白",
    "video": "视频",
    "fast": "轻量",
    "denoise": "降噪",
    "auto": "自动路由",
}

# (background, foreground, border)
_LIGHT_TAG_COLORS: dict[str, tuple[str, str, str]] = {
    "anime": ("#E8F0FE", "#1D4ED8", "#BFDBFE"),
    "manga": ("#F3E8FF", "#7E22CE", "#D8B4FE"),
    "illustration": ("#FCE7F3", "#BE185D", "#FBCFE8"),
    "photo": ("#DCFCE7", "#15803D", "#BBF7D0"),
    "grayscale": ("#F1F5F9", "#334155", "#CBD5E1"),
    "video": ("#CFFAFE", "#0E7490", "#A5F3FC"),
    "fast": ("#FEF3C7", "#B45309", "#FDE68A"),
    "denoise": ("#E0F2FE", "#0369A1", "#BAE6FD"),
    "auto": ("#EDE9FE", "#5B21B6", "#C4B5FD"),
}

_DARK_TAG_COLORS: dict[str, tuple[str, str, str]] = {
    "anime": ("#1E3A5F", "#93C5FD", "#2563EB"),
    "manga": ("#3B1E54", "#D8B4FE", "#7E22CE"),
    "illustration": ("#4C1D3D", "#F9A8D4", "#BE185D"),
    "photo": ("#143D29", "#86EFAC", "#15803D"),
    "grayscale": ("#2B323D", "#CBD5E1", "#475569"),
    "video": ("#163E4A", "#67E8F9", "#0E7490"),
    "fast": ("#473214", "#FCD34D", "#B45309"),
    "denoise": ("#15384F", "#7DD3FC", "#0369A1"),
    "auto": ("#312357", "#C4B5FD", "#6D28D9"),
}

_DEFAULT_LIGHT_COLOR = ("#F3F4F6", "#374151", "#D1D5DB")
_DEFAULT_DARK_COLOR = ("#2D333B", "#D1D5DB", "#4B5563")


def translate_model_tag(tag: str) -> str:
    """Translate a canonical model tag slug using the ``ModelTags`` Qt context."""
    slug = tag.strip().lower()
    source = TAG_SOURCE_LABELS.get(slug)
    if source is None:
        return tag
    return QCoreApplication.translate("ModelTags", source)


def format_model_tags_compact(tags: Sequence[str], *, separator: str = " / ") -> str:
    """Format a sequence of model tags into a concise translated text string."""
    labels = [translate_model_tag(tag) for tag in tags if tag.strip()]
    return separator.join(labels)


class ModelTagDelegate(QStyledItemDelegate):
    """Paints model tags as compact rounded pill badges inside a table column."""

    def __init__(self, parent: QWidget | None = None, *, effective_theme: str = "light") -> None:
        super().__init__(parent)
        self._effective_theme = effective_theme

    def set_theme(self, effective_theme: str) -> None:
        """Switch pill badge palette between ``light`` and ``dark`` modes."""
        self._effective_theme = effective_theme

    def _pill_font(self, base_font: QFont) -> QFont:
        font = QFont(base_font)
        pt = font.pointSizeF()
        if pt > 0:
            font.setPointSizeF(max(8.0, pt - 1.0))
        font.setWeight(QFont.Weight.Medium)
        return font

    def _colors_for(self, slug: str) -> tuple[QColor, QColor, QColor]:
        palette = _DARK_TAG_COLORS if self._effective_theme == "dark" else _LIGHT_TAG_COLORS
        default = _DEFAULT_DARK_COLOR if self._effective_theme == "dark" else _DEFAULT_LIGHT_COLOR
        bg_hex, fg_hex, border_hex = palette.get(slug, default)
        return QColor(bg_hex), QColor(fg_hex), QColor(border_hex)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        """Render selection background plus compact rounded pills for each tag."""
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        widget = opt.widget
        style = widget.style() if widget is not None else None
        if style is not None:
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)

        raw_tags = index.data(MODEL_TAGS_ROLE)
        if not raw_tags or isinstance(raw_tags, (str, bytes)):
            return

        tags = [str(t) for t in raw_tags if str(t).strip()]
        if not tags:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setClipRect(option.rect.adjusted(2, 1, -2, -1))

        pill_font = self._pill_font(option.font)
        painter.setFont(pill_font)
        fm = QFontMetrics(pill_font)

        pill_h = min(max(18, fm.height() + 4), max(16, option.rect.height() - 6))
        y = option.rect.y() + (option.rect.height() - pill_h) / 2.0
        x = float(option.rect.x() + 6)
        max_x = float(option.rect.right() - 4)
        h_pad = 7.0
        gap = 5.0
        radius = pill_h / 2.0

        for slug in tags:
            label = translate_model_tag(slug)
            pill_w = float(fm.horizontalAdvance(label)) + h_pad * 2.0
            if x + pill_w > max_x and x > option.rect.x() + 6:
                break
            draw_w = min(pill_w, max(16.0, max_x - x))
            rect = QRectF(x, y, draw_w, float(pill_h))
            bg_color, fg_color, border_color = self._colors_for(slug)

            painter.setBrush(bg_color)
            painter.setPen(QPen(border_color, 1.0))
            painter.drawRoundedRect(rect, radius, radius)

            painter.setPen(fg_color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
            x += draw_w + gap

        painter.restore()

    def sizeHint(  # noqa: N802
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> QSize:
        """Compute preferred cell dimensions accommodating all tag pills."""
        base = super().sizeHint(option, index)
        raw_tags = index.data(MODEL_TAGS_ROLE)
        if not raw_tags or isinstance(raw_tags, (str, bytes)):
            return base
        tags = [str(t) for t in raw_tags if str(t).strip()]
        if not tags:
            return base

        pill_font = self._pill_font(option.font)
        fm = QFontMetrics(pill_font)
        total_w = 12
        for idx, slug in enumerate(tags):
            total_w += fm.horizontalAdvance(translate_model_tag(slug)) + 14
            if idx > 0:
                total_w += 5
        return QSize(max(base.width(), total_w), max(base.height(), fm.height() + 10))
