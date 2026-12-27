"""Dialog for registering or editing a custom ncnn ``.param``/``.bin`` model."""

from __future__ import annotations

import uuid
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QWidget,
)

from sr_gui.domain.models import VALID_ENGINES, CustomModelSpec, EngineType


class CustomModelDialog(QDialog):
    """Modal dialog collecting custom ncnn model metadata and file pairing."""

    def __init__(
        self,
        *,
        existing: CustomModelSpec | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._existing_id = existing.id if existing is not None else uuid.uuid4().hex
        self.setWindowTitle(self.tr("编辑自定义模型") if existing else self.tr("注册自定义模型"))
        self.setMinimumWidth(460)

        form = QFormLayout(self)
        form.setContentsMargins(18, 16, 18, 16)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)

        self.name_edit = QLineEdit(existing.display_name if existing else "", self)
        form.addRow(self.tr("显示名称"), self.name_edit)

        param_row = QHBoxLayout()
        initial_param = (
            str(Path(existing.model_dir) / f"{existing.file_name}.param") if existing else ""
        )
        self.param_edit = QLineEdit(initial_param, self)
        self.browse_btn = QPushButton(self.tr("选择 .param..."), self)
        self.browse_btn.clicked.connect(self._browse_param)
        param_row.addWidget(self.param_edit, 1)
        param_row.addWidget(self.browse_btn)
        form.addRow(self.tr("模型文件 (.param)"), param_row)

        self.engine_combo = QComboBox(self)
        for eng in VALID_ENGINES:
            self.engine_combo.addItem(eng, eng)
        default_engine = existing.engine if existing is not None else "realesrgan"
        idx = self.engine_combo.findData(default_engine)
        if idx >= 0:
            self.engine_combo.setCurrentIndex(idx)
        form.addRow(self.tr("引擎"), self.engine_combo)

        self.scale_spin = QSpinBox(self)
        self.scale_spin.setRange(1, 4)
        self.scale_spin.setValue(existing.scale if existing else 4)
        form.addRow(self.tr("原生倍率"), self.scale_spin)

        self.prepadding_spin = QSpinBox(self)
        self.prepadding_spin.setRange(-1, 64)
        self.prepadding_spin.setValue(existing.prepadding if existing else -1)
        form.addRow(self.tr("prepadding (-1 默认)"), self.prepadding_spin)

        self.noise_spin = QSpinBox(self)
        self.noise_spin.setRange(-1, 3)
        self.noise_spin.setValue(existing.noise if existing else -1)
        form.addRow(self.tr("noise (-1 默认)"), self.noise_spin)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setProperty("role", "primary")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _browse_param(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("选择 ncnn .param 文件"),
            "",
            "ncnn param (*.param);;All Files (*.*)",
        )
        if selected:
            self.param_edit.setText(selected)
            if not self.name_edit.text().strip():
                self.name_edit.setText(Path(selected).stem)

    def _on_accept(self) -> None:
        param_path = Path(self.param_edit.text().strip())
        if not param_path.is_file() or param_path.suffix.lower() != ".param":
            QMessageBox.warning(self, self.tr("文件无效"), self.tr("请选择存在的 .param 文件"))
            return
        if not param_path.with_suffix(".bin").is_file():
            QMessageBox.warning(
                self,
                self.tr("缺少 .bin"),
                self.tr("同目录下未找到配对的 {0}.bin").format(param_path.stem),
            )
            return
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, self.tr("名称无效"), self.tr("请填写模型显示名称"))
            return
        self.accept()

    def build_spec(self) -> CustomModelSpec:
        """Build a ``CustomModelSpec`` from the validated form inputs."""
        param_path = Path(self.param_edit.text().strip())
        engine_val = str(self.engine_combo.currentData() or "realesrgan")
        engine: EngineType = engine_val if engine_val in VALID_ENGINES else "realesrgan"  # type: ignore[assignment]
        return CustomModelSpec(
            id=self._existing_id,
            display_name=self.name_edit.text().strip(),
            model_dir=str(param_path.parent),
            file_name=param_path.stem,
            engine=engine,
            scale=int(self.scale_spin.value()),
            prepadding=int(self.prepadding_spin.value()),
            noise=int(self.noise_spin.value()),
        )
