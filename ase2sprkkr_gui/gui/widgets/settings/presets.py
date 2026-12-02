"""Manage stored input presets using the existing Expert editor."""
from __future__ import annotations

from ase2sprkkr import InputParameters
from ase2sprkkr.input_parameters.presets import PresetStore
from PyQt6.QtWidgets import (
    QFrame, QHBoxLayout, QInputDialog, QLabel, QListWidget,
    QMessageBox, QPushButton, QVBoxLayout,
)

from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog


class PresetsSettingsPage(QFrame):
    """Manage exact preset scopes; all persistence belongs to PresetStore."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.store = PresetStore()
        layout = QVBoxLayout(self)
        notice = QLabel(
            "Create presets for input parameter definitions or individual tasks. "
            "Changes are saved immediately, even if Settings is cancelled.", self,
        )
        notice.setWordWrap(True)
        layout.addWidget(notice)
        self.presets = QListWidget(self)
        layout.addWidget(self.presets, 1)
        actions = QHBoxLayout()
        self.add_button = QPushButton("Add…", self)
        self.copy_button = QPushButton("Copy…", self)
        self.remove_button = QPushButton("Remove", self)
        for button, callback in (
            (self.add_button, self._add),
            (self.copy_button, self._copy),
            (self.remove_button, self._remove),
        ):
            actions.addWidget(button)
            button.clicked.connect(callback)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.presets.currentItemChanged.connect(self._selection_changed)
        self._refresh()

    def _selection_changed(self, current, previous):
        self.copy_button.setEnabled(current is not None)
        self.remove_button.setEnabled(current is not None)

    def _refresh(self):
        try:
            names = self.store.list()
        except OSError as exc:
            QMessageBox.critical(self, "Cannot list presets", str(exc))
            names = ()
        self.presets.blockSignals(True)
        self.presets.clear()
        self.presets.addItems(names)
        self.presets.setCurrentRow(0)
        self.presets.blockSignals(False)
        self._selection_changed(self.presets.currentItem(), None)

    def _add(self):
        try:
            scopes = sorted(
                f"{kind}:{name.lower()}"
                for kind, registry in (
                    ("input_parameters", InputParameters.input_parameters_registry),
                    ("task", InputParameters.task_registry),
                )
                for name in registry.names()
            )
        except Exception as exc:
            QMessageBox.critical(self, "Cannot list preset scopes", str(exc))
            return
        if scopes:
            scope, ok = QInputDialog.getItem(
                self, "New preset", "Choose an IPD or task:", scopes, 0, False,
            )
            if ok:
                self._open_editor(scope)

    def _copy(self):
        item = self.presets.currentItem()
        if item is not None:
            identifier = item.text()
            self._open_editor(identifier.rsplit(".", 1)[0], identifier)

    def _open_editor(self, scope, source=None):
        try:
            kind, owner = scope.split(":", 1)
            parameters = (InputParameters.for_task(owner) if kind == "task"
                          else InputParameters.for_definition(owner))
            if source is not None:
                parameters.load_preset(source, load_structural_info=True, store=self.store)
            dialog = InputParametersDialog(parameters, self, preset_scope=scope)
        except Exception as exc:
            QMessageBox.critical(self, "Cannot open preset editor", str(exc))
            return
        if dialog.exec() == dialog.DialogCode.Accepted:
            self._refresh()

    def _remove(self):
        item = self.presets.currentItem()
        if item is None:
            return
        identifier = item.text()
        if QMessageBox.question(
            self, "Remove preset", f"Delete {identifier!r} permanently?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.resolve(identifier).unlink()
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "Cannot remove preset", str(exc))
        self._refresh()
