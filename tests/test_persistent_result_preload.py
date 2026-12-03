"""The browser loads selected results without changing the live workspace."""
from __future__ import annotations

from threading import Event, get_ident


from PyQt6.QtCore import Qt, QThread, QTimer
from ase2sprkkr_gui.gui.misc.background_task import resolve_operation
from ase2sprkkr_gui.gui.misc.modal_task import _ModalTaskDialog
from ase2sprkkr_gui.gui.misc import modal_task
from PyQt6.QtWidgets import QApplication, QMessageBox

import pytest

from ase2sprkkr_gui.gui.application.result_presentation import ResultPresentation, ResultValuePresentation


@pytest.fixture(autouse=True)
def _fail_on_warning(monkeypatch):
    """Turn unexpected modal errors into test failures, not blocked dialogs."""
    def fail(_parent, title, message, *_args, **_kwargs):
        pytest.fail(f"{title}: {message}")

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(fail))
    monkeypatch.setattr("ase2sprkkr_gui.gui.controllers.persistent_jobs.present_result",
                        lambda result: ResultPresentation(None, (ResultValuePresentation(result, "Result", "", ""),)))


def _job(job_id: str, updated="2026-11-13T10:00:00+00:00"):
    return job(job_id, state="finished", file_state="done", created_at=updated,
               finished_at=updated, task="DOS", directory="/tmp", dataset=job_id, return_code=0)


from gui_test_support import JobSource, job, wait_until, jobs_browser


class _Source(JobSource):
    def __init__(self):
        super().__init__((_job("first"), _job("second", "2026-11-12T10:00:00+00:00")))
        self.metadata = self._jobs
        self.started = Event()
        self.release = Event()
        self.calls = []
    def load_result(self, job_id):
        self.calls.append((job_id, get_ident()))
        self.started.set()
        assert self.release.wait(timeout=5)
        return {"name": job_id}


def test_selected_preview_reuses_reads_invalidates_revisions_and_stops_when_closed(monkeypatch):
    app = QApplication.instance()
    source = _Source()
    adopted, events = [], []
    def check(label):
        events.append((label, QThread.currentThread() is app.thread(),
                       any(d.isVisible() for d in view.findChildren(_ModalTaskDialog))))
    def adopt(*args):
        adopted.append(args)
        check("adopt")
    controller, view = jobs_browser(source, auto_load_results=True, bind=False, result_adopter=adopt)
    shown = []
    monkeypatch.setattr(view.result_widget, "set_result", shown.append)
    controller.bind_view(view)
    assert source.started.wait(timeout=5)
    assert source.calls[0][1] != get_ident()
    assert not adopted
    assert [job for job, _ in source.calls] == ["first"]

    # Switching away and back while the first read is running must not queue another parse.
    items = {
        child.data(0, int(Qt.ItemDataRole.UserRole)): child
        for i in range(view.tree.topLevelItemCount())
        for group in (view.tree.topLevelItem(i),)
        for j in range(group.childCount())
        for child in (group.child(j),)
    }
    first, second = items["first"], items["second"]
    view.tree.setCurrentItem(second)
    view.tree.setCurrentItem(first)
    source.release.set()
    wait_until(lambda: shown and shown[-1] is not None and shown[-1].values[0].value == {"name": "first"})
    assert [name for name, _thread in source.calls] == ["first"]
    assert adopted == []
    # Explicitly load the second result while its preview is already reading.
    source.started.clear()
    source.release.clear()
    view.tree.setCurrentItem(second)
    assert source.started.wait(5)
    controller.resultOpened.connect(lambda _: check("opened"))
    original_set_result = view.set_result
    def present(job_id, result):
        check("present")
        return original_set_result(job_id, result)

    with monkeypatch.context() as patch:
        patch.setattr(view, "set_result", present)
        patch.setattr(modal_task, "start_future", lambda *_a, **_kw: pytest.fail("extra modal worker"))
        QTimer.singleShot(0, source.release.set)
        controller._load_result_requested(view, "second")
        assert {label for label, _, _ in events} == {"adopt", "opened", "present"}
        assert all(on_gui and visible for _, on_gui, visible in events)
        assert adopted == [("second", {"name": "second"}, True)]
        assert [name for name, _ in source.calls] == ["first", "second"]
        events.clear()
        controller._load_result_requested(view, "second", refresh=True)
        assert events and all(label == "present" and on_gui and visible for label, on_gui, visible in events)
        assert len(adopted) == 1
        assert source.calls[-1][1] != get_ident()

    view.tree.setCurrentItem(first)
    assert shown[-1].values[0].value == {"name": "first"}
    reads = ["first", "second", "second"]
    assert [name for name, _thread in source.calls] == reads

    from dataclasses import replace
    shown.clear()
    source.metadata["first"] = replace(source.metadata["first"], updated_at="2026-12-01T12:00:00+00:00")
    controller._source_changed(("first",))
    assert not shown

    # A new result revision clears the old presentation and reads once.
    source.metadata["first"] = replace(source.metadata["first"], return_code=7)
    controller._source_changed(("first",))
    assert shown and shown[0] is None
    wait_until(lambda: not controller._loads and shown[-1] is not None)
    assert [name for name, _ in source.calls] == reads + ["first"]

    # A complete snapshot uses the same invalidation path. Closing the
    # browser during that read must suppress further display and reads.
    shown.clear()
    source.started.clear()
    source.release.clear()
    source.metadata["first"] = replace(source.metadata["first"], return_code=8)
    try:
        view.set_jobs(source.jobs())
        assert shown and shown[0] is None
        assert source.started.wait(timeout=5)
        controller.unbind_view(view)
        assert not any(bound() is view for bound in controller._views)
    finally:
        source.release.set()
    wait_until(lambda: not controller._loads)
    assert not any(isinstance(result, ResultPresentation) for result in shown)
    assert [name for name, _ in source.calls] == reads + ["first", "first"]
    view.close()


def test_cached_errors_and_manual_refresh_follow_result_revision(monkeypatch):
    from dataclasses import replace

    app = QApplication.instance()
    source = _Source()
    source.release.set()
    attempts = []

    def flaky(job_id):
        attempts.append(job_id)
        if len(attempts) <= 2:
            raise ValueError("invalid output")
        return {"ok": job_id}

    source.load_result = flaky
    adopted = []
    controller, view = jobs_browser(source, auto_load_results=True,
                                    result_adopter=lambda *args: adopted.append(args))
    wait_until(lambda: "invalid output" in view.result_widget._empty_label.text())
    source.metadata["first"] = replace(source.metadata["first"], updated_at="2026-11-13T10:30:00+00:00")
    controller._source_changed(("first",))
    controller._resume_previews()
    assert attempts == ["first"]
    assert "invalid output" in view.result_widget._empty_label.text()

    source.metadata["first"] = replace(source.metadata["first"], return_code=139)
    controller._source_changed(("first",))
    wait_until(lambda: len(attempts) == 2 and not controller._loads)
    evict = False

    def modal(_view, operation, **kwargs):
        result = resolve_operation(operation)
        if evict:
            wait_until(lambda: not controller._loads)
            controller._result_cache.clear()
        return kwargs["on_success"](result)

    monkeypatch.setattr("ase2sprkkr_gui.gui.controllers.persistent_jobs.run_modal_task", modal)
    opened = []
    controller.resultOpened.connect(opened.append)

    controller._load_result_requested(view, "first")
    assert adopted == [("first", {"ok": "first"}, True)]
    assert controller.load_result("first") == {"ok": "first"}
    assert attempts == ["first", "first", "first"]
    assert adopted == [("first", {"ok": "first"}, True)] * 2
    adopted.clear()
    opened.clear()
    parsed = []
    source.load_result = lambda job_id: parsed.append(job_id) or {"name": job_id}
    shown = []
    monkeypatch.setattr(view.result_widget, "set_result", shown.append)
    controller._load_result_requested(view, "first", refresh=True)
    assert parsed == ["first"]
    assert any(p is not None and p.values[0].value == {"name": "first"} for p in shown)
    assert not adopted and not opened
    controller._load_result_requested(view, "first")
    assert parsed == ["first"]  # Load uses already-parsed result.
    assert adopted == [("first", {"name": "first"}, True)]
    assert opened == ["first"]

    controller._result_cache.clear()
    evict = True
    controller._load_result_requested(view, "first")
    assert parsed == ["first", "first"] and len(adopted) == 2

    def fail_read(_job_id):
        raise ValueError("file changed")

    source.load_result = fail_read
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: None)
    evict = False
    controller._load_result_requested(view, "first", refresh=True)
    source.load_result = lambda job_id: {"new": job_id}
    assert controller.load_result("first") == {"new": "first"}
    controller.unbind_view(view)
    wait_until(lambda: not controller._loads)
    view.close()
