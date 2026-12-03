"""Run blocking operations without freezing the Qt event loop."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from os import _exit
from typing import Any, TypeVar

from PyQt6.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget

from ase2sprkkr_gui.gui.misc.background_task import resolve_operation, start_future

_T = TypeVar("_T")
_MISSING = object()


class _ModalTaskDialog(QDialog):
    """Wait for an operation and its GUI-thread presentation, or force quit."""

    completed = pyqtSignal(object)

    def __init__(self, parent, title, label, on_success):
        super().__init__(parent)
        self.setWindowTitle(title)
        self._on_success = on_success
        self.value = _MISSING
        self.error: BaseException | None = None
        self._settled = False
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(label, self))
        progress = QProgressBar(self)
        progress.setRange(0, 0)
        layout.addWidget(progress)
        button = QPushButton("Force quit…", self)
        button.setAutoDefault(False)
        button.clicked.connect(self.reject)
        layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignRight)
        self.completed.connect(self.finish, Qt.ConnectionType.QueuedConnection)

    def reject(self) -> None:
        if self._settled:
            super().reject()
            return
        answer = QMessageBox.question(
            self, "Force quit?",
            "The operation is still pending. Force quit the GUI? "
            "Pending writes may be incomplete and calculations may continue.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if not self._settled and answer == QMessageBox.StandardButton.Yes:
            _exit(1)

    def closeEvent(self, event) -> None:
        if not self._settled:
            event.ignore()
            self.reject()
            return
        super().closeEvent(event)

    @pyqtSlot(object)
    def finish(self, future) -> None:
        try:
            value = future.result()
            self.value = self._on_success(value) if self._on_success else value
        except BaseException as exc:
            self.error = exc
        self._settled = True
        self.done(QDialog.DialogCode.Accepted if self.error is None else QDialog.DialogCode.Rejected)


def active_modal_task():
    """Find the visible task that prevents a normal application shutdown."""
    return next((widget for widget in QApplication.topLevelWidgets()
                 if isinstance(widget, _ModalTaskDialog) and widget.isVisible()), None)


def run_modal_task(
    parent: QWidget | None,
    operation: Callable[[], _T] | Future[_T],
    *,
    title: str = "Please Wait",
    label: str = "Working…",
    on_success: Callable[[_T], Any] | None = None,
    modality: Qt.WindowModality = Qt.WindowModality.WindowModal,
) -> Any:
    """Wait with a responsive GUI. Generic operations cannot be cancelled safely."""
    if parent is None or not isinstance(parent, QWidget):
        result = resolve_operation(operation)
        return on_success(result) if on_success else result

    dialog = _ModalTaskDialog(parent, title, label, on_success)
    dialog.setWindowModality(modality)
    future = operation if isinstance(operation, Future) else Future()

    def notify(completed):
        try:
            dialog.completed.emit(completed)
        except RuntimeError:
            pass  # The application may already have shut down.

    future.add_done_callback(notify)
    if future is not operation:
        start_future(future, operation, name="ase2sprkkr_gui-modal-task")
    try:
        dialog.exec()
        if dialog.error is not None:
            raise dialog.error
        if dialog.value is _MISSING:
            raise RuntimeError("Modal task ended without a result.")
        return dialog.value
    finally:
        dialog.deleteLater()
