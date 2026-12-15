"""Shared presentation of current input-parameter diagnostics."""
from __future__ import annotations

from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush
from PyQt6.QtWidgets import (
    QApplication, QListWidget, QListWidgetItem, QMenu,
    QStyle, QToolButton, QVBoxLayout, QWidget,
)

from ase2sprkkr_gui.gui.style import diagnostic_color


def diagnostic_entries(issues):
    """Deduplicate diagnostics while retaining severity and navigation paths."""
    return tuple(dict.fromkeys(
        (isinstance(issue, DataValidityError), str(issue), issue.paths)
        for issue in issues if isinstance(issue, DataValidityWarning)
    ))


def diagnostics_for_paths(entries, paths):
    return tuple(entry for entry in entries if any(path[:2] in paths for path in entry[2]))


def diagnostic_icon(widget, error):
    return widget.style().standardIcon(
        QStyle.StandardPixmap.SP_MessageBoxCritical if error else QStyle.StandardPixmap.SP_MessageBoxWarning
    )


class ValidationDiagnostics(QWidget):
    """Show current setup errors and warnings without changing the draft."""

    activated = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._entries = ()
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
        self.messages.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.messages.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.messages.customContextMenuRequested.connect(self._context_menu)
        self.messages.setWordWrap(True)
        self.messages.setMaximumHeight(132)
        self.messages.itemClicked.connect(self._activate)
        self.messages.itemActivated.connect(self._activate)
        layout.addWidget(self.messages)
        self.hide()

    def _context_menu(self, position):
        item = self.messages.itemAt(position)
        if item is not None and not item.isSelected():
            self.messages.clearSelection()
            item.setSelected(True)
        menu = QMenu(self.messages)
        copy = menu.addAction("Copy")
        copy.setEnabled(bool(self.messages.selectedItems()))
        copy.triggered.connect(lambda: self._copy())
        copy_all = menu.addAction("Copy all")
        copy_all.setEnabled(bool(self.messages.count()))
        copy_all.triggered.connect(lambda: self._copy(all_items=True))
        menu.exec(self.messages.viewport().mapToGlobal(position))

    def _copy(self, *, all_items=False):
        items = ([self.messages.item(i) for i in range(self.messages.count())]
                 if all_items else self.messages.selectedItems())
        if items:
            QApplication.clipboard().setText("\n".join(item.toolTip() for item in items))

    def _set_expanded(self, expanded):
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.messages.setVisible(expanded)

    def _activate(self, item):
        paths = item.data(Qt.ItemDataRole.UserRole)
        if paths:
            self.activated.emit(paths)

    def update_for(self, issues):
        entries = diagnostic_entries(issues)
        if entries == self._entries:
            return
        self._entries = entries
        self.messages.clear()
        for error, message, paths in sorted(entries, key=lambda entry: not entry[0]):
            item = QListWidgetItem(diagnostic_icon(self, error), message)
            item.setForeground(QBrush(diagnostic_color(self.palette(), error)))
            item.setToolTip(f"{'Error' if error else 'Warning'}: {message}")
            item.setData(Qt.ItemDataRole.UserRole, paths)
            self.messages.addItem(item)
        errors = sum(error for error, _, _ in entries)
        warnings = len(entries) - errors
        self.toggle.setText(f"Diagnostics — Errors ({errors}), Warnings ({warnings})")
        self.setVisible(bool(entries))
