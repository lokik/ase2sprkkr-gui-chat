"""The browser loads selected results without changing the live workspace."""
from __future__ import annotations

import os
from threading import Event, get_ident

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from ase2sprkkr_gui.gui.misc.background_task import resolve_operation
from ase2sprkkr_gui.gui.misc.modal_task import _ModalTaskDialog
from PyQt6.QtWidgets import QApplication, QMessageBox

import pytest

from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJob
from ase2sprkkr_gui.gui.application.result_presentation import ResultPresentation, ResultValuePresentation
from ase2sprkkr_gui.gui.controllers.persistent_jobs import PersistentJobsController
from ase2sprkkr_gui.gui.widgets.persistent_jobs import PersistentJobsWidget


@pytest.fixture(autouse=True)
def _fail_on_warning(monkeypatch):
    """Turn unexpected modal errors into test failures, not blocked dialogs."""
    def fail(_parent, title, message, *_args, **_kwargs):
        pytest.fail(f"{title}: {message}")

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(fail))
    monkeypatch.setattr("ase2sprkkr_gui.gui.controllers.persistent_jobs.present_result",
                        lambda result: ResultPresentation(None, (ResultValuePresentation(result, "Result", "", ""),)))


def _job(job_id: str, updated: str = "2026-11-13T10:00:00+00:00") -> PersistentJob:
    return PersistentJob(
        id=job_id, state="finished", file_state="done", created_at=updated, updated_at=updated,
        finished_at=updated, task="DOS", directory="/tmp", dataset=job_id,
        target="Local", return_code=0, message=None,
    )


class _Source:
    history_warning = None

    def __init__(self):
        self.metadata = {"first": _job("first"), "second": _job("second")}
        self.started = Event()
        self.release = Event()
        self.calls = []
        self.listeners = []

    def subscribe(self, listener):
        self.listeners.append(listener)
        return lambda: self.listeners.remove(listener)

    def jobs(self):
        return tuple(self.metadata.values())

    def job(self, job_id):
        return self.metadata.get(job_id)

    def load_result(self, job_id):
        self.calls.append((job_id, get_ident()))
        self.started.set()
        assert self.release.wait(timeout=5)
        return {"name": job_id}


def _spin_until(app, predicate, timeout=5):
    import time
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    assert predicate(), "Timed out waiting for background result"


def test_selected_preview_stays_off_gui_thread_and_never_adopts(monkeypatch):
    app = QApplication.instance() or QApplication([])
    source = _Source()
    adopted = []
    controller = PersistentJobsController(source, result_adopter=lambda *args: adopted.append(args))
    view = PersistentJobsWidget(lambda *_: None, auto_load_results=True)
    shown = []
    monkeypatch.setattr(view.result_widget, "set_result", shown.append)
    controller.bind_view(view)
    assert source.started.wait(timeout=5)
    assert source.calls[0][1] != get_ident()
    assert not adopted
    assert [job for job, _ in source.calls] == ["first"]

    # Switching away and back while the first read is running must not queue another parse.
    second = next(
        view.tree.topLevelItem(i).child(j)
        for i in range(view.tree.topLevelItemCount())
        for j in range(view.tree.topLevelItem(i).childCount())
        if view.tree.topLevelItem(i).child(j).data(0, int(Qt.ItemDataRole.UserRole)) == "second"
    )
    view.tree.setCurrentItem(second)
    first = next(
        view.tree.topLevelItem(i).child(j)
        for i in range(view.tree.topLevelItemCount())
        for j in range(view.tree.topLevelItem(i).childCount())
        if view.tree.topLevelItem(i).child(j).data(0, int(Qt.ItemDataRole.UserRole)) == "first"
    )
    view.tree.setCurrentItem(first)
    source.release.set()
    _spin_until(app, lambda: shown and shown[-1] is not None and shown[-1].values[0].value == {"name": "first"})
    assert [name for name, _thread in source.calls] == ["first"]
    assert adopted == []
    view.tree.setCurrentItem(second)
    _spin_until(app, lambda: shown and shown[-1] is not None and shown[-1].values[0].value == {"name": "second"})
    view.tree.setCurrentItem(first)
    assert shown[-1].values[0].value == {"name": "first"}
    assert [name for name, _thread in source.calls] == ["first", "second"]

    from dataclasses import replace
    shown.clear()
    source.metadata["first"] = replace(source.metadata["first"], updated_at="2026-12-01T12:00:00+00:00")
    controller._source_changed(("first",))
    assert not shown
    assert [job for job, _ in source.calls] == ["first", "second"]
    view.close()


def test_background_errors_are_cached_but_manual_loading_can_retry(monkeypatch):
    app = QApplication.instance() or QApplication([])
    source = _Source()
    source.release.set()
    attempts = []

    def flaky(job_id):
        attempts.append(job_id)
        if len(attempts) == 1:
            raise ValueError("invalid output")
        return {"ok": job_id}

    source.load_result = flaky
    controller = PersistentJobsController(source)
    view = PersistentJobsWidget(lambda *_: None, auto_load_results=True)
    controller.bind_view(view)
    _spin_until(app, lambda: "Result unavailable:" in view.result_widget._empty_label.text())
    monkeypatch.setattr(
        "ase2sprkkr_gui.gui.controllers.persistent_jobs.run_modal_task",
        lambda _view, operation, **kwargs: (
            kwargs["on_success"](resolve_operation(operation))
            if "on_success" in kwargs else resolve_operation(operation)
        ),
    )
    controller._load_result_requested(view, "first")
    assert controller.load_result("first") == {"ok": "first"}
    assert attempts == ["first", "first"]
    controller.unbind_view(view)
    _spin_until(app, lambda: not controller._loads)
    view.close()


def test_refresh_reparses_files_without_adopting_but_load_opens_cached_result(monkeypatch):
    app = QApplication.instance() or QApplication([])
    source = _Source()
    source.release.set()
    adopted = []
    parsed = []
    source.load_result = lambda job_id: parsed.append(job_id) or {"name": job_id}
    controller = PersistentJobsController(
        source, result_adopter=lambda *args: adopted.append(args)
    )
    view = PersistentJobsWidget(lambda *_: None, auto_load_results=True)
    controller.bind_view(view)
    shown = []
    monkeypatch.setattr(view.result_widget, "set_result", shown.append)
    monkeypatch.setattr(
        "ase2sprkkr_gui.gui.controllers.persistent_jobs.run_modal_task",
        lambda _view, operation, **kwargs: (
            kwargs["on_success"](resolve_operation(operation))
            if "on_success" in kwargs else resolve_operation(operation)
        ),
    )
    opened = []
    controller.resultOpened.connect(opened.append)

    controller._refresh_result_requested(view, "first")
    assert parsed == ["first"]
    assert any(p is not None and p.values[0].value == {"name": "first"} for p in shown)
    assert not adopted and not opened
    controller._load_result_requested(view, "first")
    assert parsed == ["first"]  # Load uses already-parsed result.
    assert adopted == [("first", {"name": "first"}, True)]
    assert opened == ["first"]

    # Refresh rereads after a previous result has been cached.
    controller._refresh_result_requested(view, "first")
    assert parsed == ["first", "first"]
    assert adopted == [("first", {"name": "first"}, True)]
    assert opened == ["first"]
    controller._load_result_requested(view, "first")
    assert parsed == ["first", "first"]  # Load uses the refreshed cache.
    controller.unbind_view(view)
    _spin_until(app, lambda: not controller._loads)
    view.close()


def test_failed_result_parse_is_not_requeued_by_project_reprojection():
    from dataclasses import replace

    app = QApplication.instance() or QApplication([])
    source = _Source()
    source.release.set()
    attempts = []

    def fail_parse(job_id):
        attempts.append(job_id)
        raise EOFError("Unexpected end of output")

    source.load_result = fail_parse
    controller = PersistentJobsController(source)
    view = PersistentJobsWidget(lambda *_: None, auto_load_results=True)
    controller.bind_view(view)
    _spin_until(app, lambda: "Result unavailable:" in view.result_widget._empty_label.text())
    assert attempts.count("first") == 1

    # Project projection and status timestamps do not change a captured result.
    source.metadata["first"] = replace(
        source.metadata["first"], updated_at="2026-11-13T10:30:00+00:00"
    )
    for _ in range(5):
        controller._source_changed(("first",))
        app.processEvents()
    assert attempts.count("first") == 1
    assert "Unexpected end of output" in view.result_widget._empty_label.text()

    # A result-relevant revision change permits one new attempt.
    source.metadata["first"] = replace(source.metadata["first"], return_code=139)
    controller._source_changed(("first",))
    _spin_until(app, lambda: attempts.count("first") == 2)
    controller.unbind_view(view)
    view.close()


def test_unbinding_browser_stops_followup_reads_and_displays():
    app = QApplication.instance() or QApplication([])
    source = _Source()
    controller = PersistentJobsController(source)
    view = PersistentJobsWidget(lambda *_: None, auto_load_results=True)
    shown = []
    original_set_result = view.result_widget.set_result
    view.result_widget.set_result = lambda result: (
        shown.append(result), original_set_result(result)
    )
    controller.bind_view(view)
    assert source.started.wait(timeout=5)

    controller.unbind_view(view)
    assert not any(bound() is view for bound in controller._views)
    source.release.set()
    _spin_until(app, lambda: not controller._loads)
    assert not any(isinstance(result, ResultPresentation) for result in shown)
    assert [job for job, _ in source.calls] == ["first"]

    view.close()


def test_persistent_load_and_refresh_present_before_working_disappears(monkeypatch):
    app = QApplication.instance() or QApplication([])
    source = _Source()
    source.release.set()
    events = []
    observations = []
    view = PersistentJobsWidget(lambda *_: None, auto_load_results=False)

    def check(label):
        from PyQt6.QtCore import QThread

        # Earlier modal tasks may leave hidden children until Qt destroys them.
        # Observe the currently visible dialog and assert outside Qt slots.
        observations.append((
            QThread.currentThread() is app.thread(),
            any(dialog.isVisible() for dialog in view.findChildren(_ModalTaskDialog)),
        ))
        events.append(label)

    controller = PersistentJobsController(
        source, result_adopter=lambda *_args: check("adopt"),
    )
    controller.bind_view(view)
    controller.resultOpened.connect(lambda _job_id: check("opened"))
    original_set_result = view.set_result

    def set_result(job_id, result):
        check("present")
        return original_set_result(job_id, result)

    monkeypatch.setattr(view, "set_result", set_result)
    controller._load_result_requested(view, "first")
    assert "adopt" in events and "opened" in events and "present" in events
    assert all(on_gui and visible for on_gui, visible in observations)
    assert source.calls[0][1] != get_ident()

    events.clear()
    observations.clear()
    controller._refresh_result_requested(view, "first")
    assert "present" in events
    assert "adopt" not in events
    assert all(on_gui and visible for on_gui, visible in observations)
    assert [job for job, _thread in source.calls].count("first") == 2
    view.close()


def test_failed_refresh_does_not_restore_stale_cached_result(monkeypatch):
    app = QApplication.instance() or QApplication([])
    source = _Source()
    source.release.set()
    controller = PersistentJobsController(source)
    view = PersistentJobsWidget(lambda *_: None, auto_load_results=False)
    controller.bind_view(view)
    controller.load_result("first")
    attempts = []

    def reread(job_id):
        attempts.append(job_id)
        if len(attempts) == 1:
            raise ValueError("file changed")
        return {"new": job_id}

    source.load_result = reread
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: None)
    controller._refresh_result_requested(view, "first")
    assert controller.load_result("first") == {"new": "first"}
    assert attempts == ["first", "first"]
    view.close()


def test_explicit_load_uses_selected_read_without_another_worker(monkeypatch):
    from PyQt6.QtCore import QTimer
    from ase2sprkkr_gui.gui.misc import modal_task

    app = QApplication.instance() or QApplication([])
    source = _Source()
    adopted = []
    controller = PersistentJobsController(source, result_adopter=lambda *args: adopted.append(args))
    view = PersistentJobsWidget(lambda *_: None, auto_load_results=True)
    controller.bind_view(view)
    assert source.started.wait(5)
    monkeypatch.setattr(modal_task, "start_future", lambda *_a, **_kw: pytest.fail("extra modal worker"))
    QTimer.singleShot(0, source.release.set)
    controller._load_result_requested(view, "first")
    assert [job for job, _ in source.calls] == ["first"]
    assert adopted == [("first", {"name": "first"}, True)]
    view.close()

