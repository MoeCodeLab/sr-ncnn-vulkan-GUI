"""Application-wide Qt polish for frameless rounded popups and wheel guards."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFrame,
    QMenu,
    QSlider,
    QStyledItemDelegate,
    QWidget,
)

_FILTER_OBJECT_NAME = "SrUiBehaviorFilter"
_COMBO_POPUP_OBJECT_NAME = "ComboPopupContainer"


class UiBehaviorFilter(QObject):
    """Global event filter fixing popup backdrops and blocking accidental wheel edits."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(_FILTER_OBJECT_NAME)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Polish combo/menu popups and ignore wheel events on value inputs."""
        etype = event.type()
        if etype == QEvent.Type.Polish:
            if isinstance(watched, QComboBox):
                self._polish_combobox(watched)
            elif isinstance(watched, QAbstractSpinBox | QSlider):
                self._disable_wheel_focus(watched)
            elif (
                isinstance(watched, QFrame)
                and watched.metaObject().className() == "QComboBoxPrivateContainer"
            ):
                self._polish_popup_container(watched)
            elif isinstance(watched, QMenu):
                self._polish_menu(watched)
        elif etype == QEvent.Type.Wheel:
            if isinstance(watched, QComboBox | QAbstractSpinBox | QSlider):
                event.ignore()
                return True
        return super().eventFilter(watched, event)

    def polish_existing_widgets(self, app: QApplication) -> None:
        """Apply polish rules to widgets already constructed before installation."""
        for widget in app.allWidgets():
            if isinstance(widget, QComboBox):
                self._polish_combobox(widget)
            elif isinstance(widget, QAbstractSpinBox | QSlider):
                self._disable_wheel_focus(widget)
            elif (
                isinstance(widget, QFrame)
                and widget.metaObject().className() == "QComboBoxPrivateContainer"
            ):
                self._polish_popup_container(widget)
            elif isinstance(widget, QMenu):
                self._polish_menu(widget)

    @staticmethod
    def _disable_wheel_focus(widget: QWidget) -> None:
        if widget.focusPolicy() == Qt.FocusPolicy.WheelFocus:
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _polish_combobox(self, combo: QComboBox) -> None:
        self._disable_wheel_focus(combo)
        if not combo.property("_sr_combo_styled"):
            combo.setProperty("_sr_combo_styled", True)
            if not isinstance(combo.itemDelegate(), QStyledItemDelegate):
                combo.setItemDelegate(QStyledItemDelegate(combo))
        view = combo.view()
        if view is not None:
            viewport = view.viewport()
            if viewport is not None:
                viewport.setAutoFillBackground(False)
            container = view.parentWidget()
            if isinstance(container, QFrame):
                self._polish_popup_container(container)

    @staticmethod
    def _polish_popup_container(container: QFrame) -> None:
        if container.property("_sr_popup_styled"):
            return
        container.setProperty("_sr_popup_styled", True)
        container.setObjectName(_COMBO_POPUP_OBJECT_NAME)
        container.setFrameShape(QFrame.Shape.NoFrame)
        if not container.isVisible():
            container.setWindowFlags(
                container.windowFlags()
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.NoDropShadowWindowHint
            )
        container.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        container.setAutoFillBackground(False)
        style = container.style()
        if style is not None:
            style.unpolish(container)
            style.polish(container)

    @staticmethod
    def _polish_menu(menu: QMenu) -> None:
        if menu.property("_sr_popup_styled"):
            return
        menu.setProperty("_sr_popup_styled", True)
        if not menu.isVisible():
            menu.setWindowFlags(
                menu.windowFlags()
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.NoDropShadowWindowHint
            )
        menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)


def install_ui_behavior_filter(app: QApplication) -> UiBehaviorFilter:
    """Install ``UiBehaviorFilter`` on ``app`` idempotently and return the instance."""
    existing = app.findChild(UiBehaviorFilter, _FILTER_OBJECT_NAME)
    if isinstance(existing, UiBehaviorFilter):
        existing.polish_existing_widgets(app)
        return existing
    behavior_filter = UiBehaviorFilter(app)
    app.installEventFilter(behavior_filter)
    behavior_filter.polish_existing_widgets(app)
    return behavior_filter
