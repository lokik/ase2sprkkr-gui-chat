"""Shared, non-blocking diagnostics for the current input-parameter draft."""
from __future__ import annotations

from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QListWidget, QListWidgetItem, QToolButton, QVBoxLayout, QWidget


class ValidationWarnings(QWidget):
    """Show current setup warnings without changing the draft."""

    activated = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._issues = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.toggle = QToolButton(self)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.ArrowType.DownArrow)
        self.toggle.toggled.connect(self._set_expanded)
        layout.addWidget(self.toggle)
        self.messages = QListWidget(self)
        self.messages.setWordWrap(True)
        self.messages.setMaximumHeight(132)
        self.messages.itemClicked.connect(self._activate)
        self.messages.itemActivated.connect(self._activate)
        layout.addWidget(self.messages)
        self.hide()

    def _set_expanded(self, expanded):
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.messages.setVisible(expanded)

    def _activate(self, item):
        paths = item.data(Qt.ItemDataRole.UserRole)
        if paths:
            self.activated.emit(paths)

    def update_for(self, issues):
        """Show warnings from the current immutable session snapshot."""
        if issues is self._issues:
            return
        warnings = dict.fromkeys(
            (str(issue), issue.paths) for issue in issues
            if isinstance(issue, DataValidityWarning) and not isinstance(issue, DataValidityError)
        )
        self._issues = issues
        self.messages.clear()
        for message, paths in warnings:
            item = QListWidgetItem(message)
            item.setToolTip(message)
            item.setData(Qt.ItemDataRole.UserRole, paths)
            self.messages.addItem(item)
        self.toggle.setText(f"⚠ Warnings ({len(warnings)})")
        self.setVisible(bool(warnings))
