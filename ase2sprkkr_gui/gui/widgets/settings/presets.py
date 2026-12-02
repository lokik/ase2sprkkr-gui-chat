"""Manage stored input presets through the existing input editors."""
from __future__ import annotations

from ase2sprkkr import InputParameters
from ase2sprkkr.input_parameters.presets import PresetStore
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QVBoxLayout,
)

from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog
from ase2sprkkr_gui.gui.input_parameters.tasks import is_guided_task


class PresetsSettingsPage(QFrame):
    """Show exact IPD/task scopes and their presets from one store listing."""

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
        columns = QHBoxLayout()
        layout.addLayout(columns, 1)
        left, right = QVBoxLayout(), QVBoxLayout()
        columns.addLayout(left, 1)
        columns.addLayout(right, 2)
        left.addWidget(QLabel("IPDs and tasks with presets", self))
        self.scopes = QListWidget(self)
        left.addWidget(self.scopes, 1)
        self.new_scope_button = QPushButton("New preset for…", self)
        self.new_scope_button.clicked.connect(self._choose_scope)
        left.addWidget(self.new_scope_button)
        right.addWidget(QLabel("Presets", self))
        self.presets = QListWidget(self)
        right.addWidget(self.presets, 1)
        actions = QHBoxLayout()
        self.add_button = QPushButton("Add…", self)
        self.copy_button = QPushButton("Copy…", self)
        self.remove_button = QPushButton("Remove", self)
        for button, callback in (
            (self.add_button, self._add),
            (self.copy_button, self._copy),
            (self.remove_button, self._remove),
        ):
            actions.addWidget(button, 1)
            button.clicked.connect(callback)
        right.addLayout(actions)
        self.scopes.currentItemChanged.connect(self._show_scope)
        self.presets.currentItemChanged.connect(self._selection_changed)
        self._refresh()

    @staticmethod
    def _selected(widget):
        item = widget.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _selection_changed(self, current, previous):
        self.copy_button.setEnabled(current is not None)
        self.remove_button.setEnabled(current is not None)

    def _refresh(self, scope=None):
        scope = scope or self._selected(self.scopes)
        self._groups = {}
        try:
            for identifier in self.store.list():
                owner, name = identifier.rsplit(".", 1)
                self._groups.setdefault(owner, []).append((name, identifier))
        except OSError as exc:
            QMessageBox.critical(self, "Cannot list presets", str(exc))
        self.scopes.blockSignals(True)
        self.scopes.clear()
        for owner in self._groups:
            kind, name = owner.split(":", 1)
            item = QListWidgetItem(f"{'IPD' if kind == 'input_parameters' else 'Task'} · {name.upper()}")
            item.setData(Qt.ItemDataRole.UserRole, owner)
            self.scopes.addItem(item)
            if owner == scope:
                self.scopes.setCurrentItem(item)
        if self.scopes.currentRow() < 0:
            self.scopes.setCurrentRow(0)
        self.scopes.blockSignals(False)
        self._show_scope(self.scopes.currentItem(), None)

    def _show_scope(self, current, previous):
        scope = self._selected(self.scopes)
        self.presets.clear()
        for name, identifier in self._groups.get(scope, ()):
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, identifier)
            self.presets.addItem(item)
        self.presets.setCurrentRow(0)
        self.add_button.setEnabled(scope is not None)
        self._selection_changed(self.presets.currentItem(), None)

    def _choose_scope(self):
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

    def _add(self):
        scope = self._selected(self.scopes)
        if scope is not None:
            self._open_editor(scope)

    def _copy(self):
        identifier = self._selected(self.presets)
        if identifier is not None:
            self._open_editor(self._selected(self.scopes), identifier)

    def _open_editor(self, scope, source=None):
        try:
            kind, owner = scope.split(":", 1)
            parameters = (InputParameters.for_task(owner) if kind == "task"
                          else InputParameters.for_definition(owner))
            if source is not None:
                parameters.load_preset(source, load_structural_info=True, store=self.store)
            task = parameters.task_name
            dialog = (GuidedInputParametersDialog(task, parameters, self, preset_scope=scope)
                      if task and is_guided_task(task)
                      else InputParametersDialog(parameters, self, preset_scope=scope))
        except Exception as exc:
            QMessageBox.critical(self, "Cannot open preset editor", str(exc))
            return
        if dialog.exec() == dialog.DialogCode.Accepted:
            self._refresh(scope)

    def _remove(self):
        identifier = self._selected(self.presets)
        if identifier is None:
            return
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
