"""Declarative two-way setting bindings guarded with ``QSignalBlocker``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QSpinBox

from sr_gui.core.config_store import AppSettings, ConfigStore


class SettingBinding:
    """Binds a Qt input widget to a single ``AppSettings`` field without signal loops."""

    def __init__(
        self,
        store: ConfigStore,
        key: str,
        *,
        on_changed: Callable[[Any], None] | None = None,
    ) -> None:
        self._store = store
        self._key = key
        self._on_changed = on_changed
        self._sync_fn: Callable[[AppSettings], None] | None = None

    def bind_checkbox(self, widget: QCheckBox) -> SettingBinding:
        """Bind a ``QCheckBox`` to a boolean setting."""

        def _push(value: bool) -> None:
            self._store.update_settings(**{self._key: bool(value)})
            if self._on_changed is not None:
                self._on_changed(bool(value))

        def _sync(settings: AppSettings) -> None:
            blocker = QSignalBlocker(widget)
            widget.setChecked(bool(getattr(settings, self._key)))
            del blocker

        self._sync_fn = _sync
        _sync(self._store.get_settings())
        widget.toggled.connect(_push)
        return self

    def bind_spinbox(self, widget: QSpinBox) -> SettingBinding:
        """Bind a ``QSpinBox`` to an integer setting."""

        def _push(value: int) -> None:
            self._store.update_settings(**{self._key: int(value)})
            if self._on_changed is not None:
                self._on_changed(int(value))

        def _sync(settings: AppSettings) -> None:
            blocker = QSignalBlocker(widget)
            widget.setValue(int(getattr(settings, self._key)))
            del blocker

        self._sync_fn = _sync
        _sync(self._store.get_settings())
        widget.valueChanged.connect(_push)
        return self

    def bind_combobox(self, widget: QComboBox) -> SettingBinding:
        """Bind a ``QComboBox`` using each item's ``userData`` value."""

        def _push(_index: int) -> None:
            value = widget.currentData()
            if value is None:
                return
            self._store.update_settings(**{self._key: value})
            if self._on_changed is not None:
                self._on_changed(value)

        def _sync(settings: AppSettings) -> None:
            current = getattr(settings, self._key)
            idx = widget.findData(current)
            if idx >= 0:
                blocker = QSignalBlocker(widget)
                widget.setCurrentIndex(idx)
                del blocker

        self._sync_fn = _sync
        _sync(self._store.get_settings())
        widget.currentIndexChanged.connect(_push)
        return self

    def bind_line_edit(self, widget: QLineEdit) -> SettingBinding:
        """Bind a ``QLineEdit`` to a string setting on editing finished."""

        def _push() -> None:
            text = widget.text().strip()
            self._store.update_settings(**{self._key: text})
            if self._on_changed is not None:
                self._on_changed(text)

        def _sync(settings: AppSettings) -> None:
            blocker = QSignalBlocker(widget)
            widget.setText(str(getattr(settings, self._key)))
            del blocker

        self._sync_fn = _sync
        _sync(self._store.get_settings())
        widget.editingFinished.connect(_push)
        return self

    def refresh(self, settings: AppSettings | None = None) -> None:
        """Sync the bound widget from ``settings`` without triggering write-back."""
        if self._sync_fn is not None:
            self._sync_fn(settings or self._store.get_settings())
