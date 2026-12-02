"""Exit requests keep the Qt event loop alive and respect native lifetime."""
from __future__ import annotations

import os
from threading import Event
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QThread, QTimer
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from ase2sprkkr_gui.main import GuiApplication


def _application(monitors, parent):
    return SimpleNamespace(
        persistent_jobs_controller=SimpleNamespace(monitor_windows=lambda: tuple(monitors)),
        _workflow_window=parent,
    )


def test_declining_exit_does_not_cancel_any_monitor(monkeypatch):
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    stopped = []
    monitor = SimpleNamespace(active_thread=object(), shutdown_cancels_job=True,
                              shutdown_blocked=False,
                              request_shutdown=lambda: (stopped.append(True) or ()))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
    assert not GuiApplication._stop_run_monitors_for_exit(_application([monitor], parent))
    assert stopped == []
    parent.close()
    assert app is QApplication.instance()


def test_shutdown_waits_for_owned_monitor_completion_without_blocking_qt(monkeypatch):
    from ase2sprkkr_gui.gui.dialogs.run_monitor import RunMonitorWindow, RunMonitorWorker

    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    release = Event()
    delivered = []

    class Worker(RunMonitorWorker):
        def run(self):
            if release.wait(5):
                self.cancelled.emit()
            else:
                self.error.emit("GUI callback did not run")

    monitors = [RunMonitorWindow(lambda _: Worker(), autostart=False,
                                 observation_only=True) for _ in range(2)]
    for monitor in monitors:
        monitor.start()
        monitor._worker.cancelled.connect(lambda: delivered.append(True))

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    QTimer.singleShot(0, release.set)
    try:
        assert GuiApplication._stop_run_monitors_for_exit(_application(monitors, parent))
        assert delivered == [True, True]
        assert not warnings
    finally:
        release.set()
        for monitor in monitors:
            assert monitor._thread.wait(2000)
            monitor.close()
        parent.close()
    assert app is QApplication.instance()


def test_exit_is_blocked_by_close_confirmation_even_without_run_thread(monkeypatch):
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    stopped = []
    warnings = []
    monitor = SimpleNamespace(
        active_thread=None, shutdown_blocked=True, shutdown_cancels_job=False,
        request_shutdown=lambda: (stopped.append(True) or ()),
    )
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    gui = _application([monitor], parent)
    assert not GuiApplication._stop_run_monitors_for_exit(gui)
    assert warnings and not stopped
    monitor.shutdown_blocked = False
    assert GuiApplication._stop_run_monitors_for_exit(gui)
    parent.close()
    assert app is QApplication.instance()


def test_aborted_exit_restores_monitor_refresh(monkeypatch):
    from ase2sprkkr_gui.gui.dialogs.run_monitor import RunMonitorWindow

    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    idle = RunMonitorWindow(lambda _: object(), autostart=False)
    active = RunMonitorWindow(lambda _: object(), autostart=False, observation_only=True)
    thread = QThread(active)
    active._thread = thread
    thread.start()
    pending = Event()
    request_shutdown = idle.request_shutdown
    monkeypatch.setattr(idle, "request_shutdown", lambda: (*request_shutdown(), pending))
    monkeypatch.setattr("ase2sprkkr_gui.main._SHUTDOWN_TIMEOUT", 0.1)
    prompts = []
    def answer(*args):
        prompts.append(args)
        return (QMessageBox.StandardButton.Cancel if len(prompts) == 1
                else QMessageBox.StandardButton.Yes)

    monkeypatch.setattr(QMessageBox, "question", answer)
    def force_exit(code):
        raise SystemExit(code)
    monkeypatch.setattr("ase2sprkkr_gui.main._exit", force_exit)
    # Let even a regressed unbounded wait finish, then fail the assertion.
    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(pending.set)
    watchdog.start(2000)
    try:
        assert not GuiApplication._stop_run_monitors_for_exit(
            _application([idle, active], parent)
        )
        assert not pending.is_set()
        assert len(prompts) == 1
        assert idle._refresh_btn.isEnabled()
        assert active._refresh_btn.isEnabled()
        assert active._cancellation.requested
        with pytest.raises(SystemExit) as exc:
            GuiApplication._stop_run_monitors_for_exit(_application([idle, active], parent))
        assert exc.value.code == 1
        assert len(prompts) == 2 and not pending.is_set()
    finally:
        watchdog.stop()
        thread.quit()
        assert thread.wait(2000)
        active.close()
        idle.close()
        parent.close()
    assert app is QApplication.instance()
