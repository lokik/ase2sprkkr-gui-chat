from __future__ import annotations

from threading import Event

import pytest


from PyQt6.QtCore import QThread, QTimer
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from ase2sprkkr_gui.gui.misc import modal_task
from ase2sprkkr_gui.gui.misc.modal_task import _ModalTaskDialog


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("force", [False, True])
def test_modal_task_close_offers_force_quit_but_never_abandons_operation(monkeypatch, force):
    app = _app()
    parent = QWidget()
    release = Event()
    exits = []
    visible = []

    monkeypatch.setattr(QMessageBox, "question", lambda *args: (
        QMessageBox.StandardButton.Yes if force else QMessageBox.StandardButton.Cancel
    ))
    monkeypatch.setattr(modal_task, "_exit", exits.append)

    def close_dialog():
        dialog = parent.findChild(_ModalTaskDialog)
        assert modal_task.active_modal_task() is dialog
        from ase2sprkkr_gui.main import GuiApplication
        from types import SimpleNamespace
        assert not GuiApplication.request_exit(SimpleNamespace(_exit_in_progress=False))
        dialog.close()
        visible.append(dialog.isVisible())
        release.set()

    def operation():
        assert release.wait(5)
        return 42

    QTimer.singleShot(0, close_dialog)
    assert modal_task.run_modal_task(parent, operation) == 42
    assert visible == [True]
    assert exits == ([1] if force else [])
    assert modal_task.active_modal_task() is None


@pytest.mark.parametrize("failure", [None, "worker", "prepare", "cancelled"])
def test_modal_task_prepares_on_gui_thread_and_preserves_errors(failure):
    from asyncio import CancelledError

    app = _app()
    parent = QWidget()
    called = []
    error = CancelledError() if failure == "cancelled" else ValueError("loading failed")

    def read():
        assert QThread.currentThread() is not app.thread()
        if failure in ("worker", "cancelled"):
            raise error
        return 21

    def prepare(value):
        assert QThread.currentThread() is app.thread()
        dialog = parent.findChild(_ModalTaskDialog)
        assert dialog is not None and dialog.isVisible()
        called.append(value)
        if failure == "prepare":
            raise error
        return 2 * value

    if failure:
        with pytest.raises(type(error)) as caught:
            modal_task.run_modal_task(parent, read, on_success=prepare)
        assert caught.value is error
    else:
        assert modal_task.run_modal_task(parent, read, on_success=prepare) == 42
    assert called == ([] if failure in ("worker", "cancelled") else [21])
    assert modal_task.active_modal_task() is None


def test_modal_task_observes_existing_future_without_starting_worker(monkeypatch):
    from concurrent.futures import Future

    app = _app()
    parent = QWidget()
    future = Future()

    def unexpected_start(*args, **kwargs):
        pytest.fail("Waiting for an existing Future must not create another thread")

    monkeypatch.setattr(modal_task, "start_future", unexpected_start)
    QTimer.singleShot(0, lambda: future.set_result(42))
    assert modal_task.run_modal_task(parent, future) == 42
