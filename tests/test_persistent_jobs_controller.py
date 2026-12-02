"""Behavioral tests for the application-shared persistent-jobs controller."""
from __future__ import annotations

import os
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from ase2sprkkr import TaskResult
from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication, QEvent, Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication, QLabel, QWidget

import ase2sprkkr_gui.gui.controllers.persistent_jobs as controller_module
from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJob
from ase2sprkkr_gui.gui.application.result_presentation import ResultPresentation
from kkrunner.runs import RunState, RunFileState
from kkrunner.runs.records import RunRecord
from kkrunner.runs.conflicts import FileReference
from ase2sprkkr_gui.gui.application.run_file_deletion import (
    FileDeletionPlan, plan_file_deletion,
)
from ase2sprkkr_gui.gui.controllers.persistent_jobs import PersistentJobsController
from ase2sprkkr_gui.gui.dialogs.delete_run_record import DeleteRunRecordDialog
from ase2sprkkr_gui.gui.widgets.persistent_jobs import PersistentJobsWidget


def _job(
    job_id: str,
    *,
    state: str = "running",
    file_state: str | None = None,
    updated_at: str = "2026-10-14T08:00:00+00:00",
) -> PersistentJob:
    if file_state is None:
        file_state = "failed" if state == "failed" else "done" if state in {"finished", "cancelled"} else "waiting"
    return PersistentJob(
        id=job_id,
        state="finished" if state == "failed" else state,
        file_state=file_state,
        created_at="2026-10-14T08:00:00+00:00",
        updated_at=updated_at,
        task="SCF",
        directory=f"/tmp/{job_id}",
        dataset="Fe-SCF",
        target="Local",
        message=None,
        attachable=file_state in {"waiting", "discovering", "collecting"},
        file_failure_phase=("download" if file_state == "failed" else None),
        can_delete_files=state in {"finished", "failed", "cancelled"} and file_state in {"done", "failed", "postprocessed"},
        return_code=0 if state == "failed" else None,
    )


class _Source:
    history_warning = None

    def __init__(self, jobs: tuple[PersistentJob, ...]) -> None:
        self._jobs = {job.id: job for job in jobs}
        self.listeners = []
        self.subscribe_calls = 0
        self.job_changed_calls = []

    def subscribe(self, listener):
        self.subscribe_calls += 1
        self.listeners.append(listener)
        return lambda: self.listeners.remove(listener) if listener in self.listeners else None

    def jobs(self):
        return tuple(self._jobs.values())

    def job(self, job_id):
        return self._jobs.get(job_id)

    def referenced_file_deletion(self, job_id):
        return FileDeletionPlan()

    def publish(self, job: PersistentJob) -> None:
        self._jobs[job.id] = job
        for listener in tuple(self.listeners):
            listener((job.id,))

    def job_changed(self, job_id):
        self.job_changed_calls.append(job_id)
        job = self.job(job_id)
        if job is not None:
            for listener in tuple(self.listeners):
                listener((job_id,))
        return job

    def refresh(self):
        return self.jobs()

    def load_result(self, job_id):
        raise OSError(f"No result fixture for {job_id}")


class _MonitorWindow(QWidget):
    workerSettled = pyqtSignal()
    result_pending = False

    def __init__(self) -> None:
        super().__init__()
        self.show_calls = 0
        self.start_calls = 0
        self.raise_calls = 0
        self.activate_calls = 0
        self.close_calls = 0

    def show(self) -> None:
        self.show_calls += 1

    def start(self, *, hidden=False) -> None:
        self.start_calls += 1
        self.started_hidden = hidden

    def raise_(self) -> None:
        self.raise_calls += 1

    def activateWindow(self) -> None:
        self.activate_calls += 1

    def close(self) -> bool:
        self.close_calls += 1
        return True


class _LaunchWindow(_MonitorWindow):
    persistentJobChanged = pyqtSignal(str)

    def __init__(self, runner=None) -> None:
        super().__init__()
        self._runner = runner

    @property
    def runner(self):
        return self._runner


def _view() -> PersistentJobsWidget:
    return PersistentJobsWidget(lambda _value, _action: None)


def test_two_views_share_one_attached_monitor_window(monkeypatch):
    _application = QApplication.instance() or QApplication([])
    job = _job("run-17")
    source = _Source((job,))
    controller = PersistentJobsController(source)
    first = _view()
    second = _view()
    controller.bind_view(first)
    controller.bind_view(second)

    created = []

    def create_monitor_window(
        _job,
        _source,
        parent=None,
        *,
        on_finished=None,
        autostart=True,
    ):
        assert _job is job
        assert _source is source
        assert parent is None
        assert autostart is False
        window = _MonitorWindow()
        created.append((window, on_finished))
        return window

    monkeypatch.setattr(
        controller_module,
        "create_attached_run_monitor_window",
        create_monitor_window,
    )

    first.monitorRequested.emit(job.id)
    second.monitorRequested.emit(job.id)

    assert source.subscribe_calls == 1
    assert len(created) == 1
    monitor_window = created[0][0]
    assert controller.monitor_windows() == (monitor_window,)
    assert monitor_window.start_calls == 1
    assert monitor_window.show_calls == 2
    assert monitor_window.raise_calls == 1
    assert monitor_window.activate_calls == 1


def test_finalization_retry_uses_attached_monitor_without_marking_job_active(monkeypatch):
    _application = QApplication.instance() or QApplication([])
    job = _job("run-17", state="failed")
    source = _Source((job,))
    controller = PersistentJobsController(source)
    view = _view()
    controller.bind_view(view)
    created = []

    def create_monitor_window(
        _job,
        _source,
        parent=None,
        *,
        on_finished=None,
        autostart=True,
    ):
        assert _job is job
        assert _source is source
        assert parent is None
        assert autostart is False
        window = _MonitorWindow()
        created.append(window)
        return window

    monkeypatch.setattr(
        controller_module,
        "create_attached_run_monitor_window",
        create_monitor_window,
    )

    assert job.is_final
    assert not job.attachable
    assert job.can_retry_download
    assert view.retry_download_button.isVisible() is False
    # The parent-less test widget is itself hidden, so inspect hidden state rather
    # than QWidget.isVisible(), which includes ancestor visibility.
    assert not view.retry_download_button.isHidden()

    view.retryDownloadRequested.emit(job.id)

    assert len(created) == 1
    assert controller.monitor_windows() == (created[0],)
    assert created[0].start_calls == 1
    assert created[0].show_calls == 1


def test_pending_launch_runner_is_reused_before_lifecycle_signal(monkeypatch):
    job = _job("run-17")
    source = _Source((job,))
    controller = PersistentJobsController(source)
    launch_window = _LaunchWindow(SimpleNamespace(record=SimpleNamespace(id=job.id, store=None)))
    controller.track_launch_window(launch_window)

    def fail_create(*_args, **_kwargs):
        raise AssertionError("pending launch must be promoted instead of attaching")

    monkeypatch.setattr(
        controller_module,
        "create_attached_run_monitor_window",
        fail_create,
    )

    controller.open_monitor_window(job.id)

    assert controller.monitor_windows() == (launch_window,)
    assert source.job_changed_calls == [job.id]
    assert launch_window.show_calls == 1
    assert launch_window.raise_calls == 1
    assert launch_window.activate_calls == 1


def _completed_record(tmp_path):
    record = RunRecord.new(directory=str(tmp_path), metadata={"ase2sprkkr": {"task": "SCF"}})
    output = tmp_path / "run.out"
    output.write_text("completed OUT")
    files = FileManifest(outputs=OutputFiles(
        declarations=None, members=(FileEntry(local_path=str(output), version=FileVersion.capture(output),
                                             availability_state="available"),),
        stdout_index=0, captured_at=record.updated_at,
    ))
    return replace(record, files=files, state=RunState.FINISHED,
                   file_state=RunFileState.POSTPROCESSED, return_code=0)


def test_launch_owns_lifecycle_and_supplies_result_without_reparsing(monkeypatch, tmp_path):
    record = _completed_record(tmp_path)
    completed = PersistentJob.from_run_record(record)
    job = replace(completed, state="running", file_state="waiting")
    source = _Source((job,))
    controller = PersistentJobsController(source)
    monitor = _LaunchWindow()
    controller.track_launch_window(monitor)
    updates = []
    controller.launchUpdated.connect(lambda *args: updates.append(args))
    original_reload = source.job_changed

    def unavailable(_):
        raise OSError("unavailable")

    monkeypatch.setattr(source, "job_changed", unavailable)
    monitor.persistentJobChanged.emit(job.id)
    assert controller.monitor_windows() == (monitor,)
    assert not updates
    monkeypatch.setattr(source, "job_changed", original_reload)
    monitor.persistentJobChanged.emit(job.id)
    monitor.persistentJobChanged.emit(job.id)
    assert updates == [(job.id, monitor)] * 2

    monitor.result_pending = True
    view = PersistentJobsWidget(lambda *_: None, auto_load_results=True)
    controller.bind_view(view)
    monkeypatch.setattr(controller_module, "start_future", lambda *a, **k: pytest.fail("redundant parse"))
    source.publish(completed)
    result = TaskResult(None, None, record.execution.directory.local,
                        output_file=record.files.outputs.stdout.local_path, task_name="SCF")._bind_run_record(record)
    result.return_code = record.return_code
    late = tmp_path / "late.dos"
    value = result.files.add_file("dos", str(late), "dos")
    monkeypatch.setattr(PersistentJob, "from_run_record",
                        lambda *_: pytest.fail("Publication must not rebuild the job"))
    assert monitor.accept_result(result)
    assert not monitor.accept_result(TaskResult(None, None, None, task_name="SCF")._bind_run_record(
        replace(record, state=RunState.CANCELLED, return_code=None)))
    monitor.result_pending = False
    monitor.workerSettled.emit()
    assert controller.load_result(job.id) is result
    late.write_text("new calculation")
    source.publish(replace(completed, result_files_state="failed"))
    shown = next(item for item in view.result_widget._current_presentation.values if item.value is value)
    assert shown.actions == ("open_unverified", "open_directory", "plot_unverified")
    assert "separately" in shown.warning and not value.is_current()
    (tmp_path / "run.out").write_text("different calculation")
    controller._refresh_cached_presentations((job.id,))
    assert view.result_widget._current_presentation is None
    assert controller._result_cache.lookup(job.id, completed.result_version) == (False, None)
    view.close()


@pytest.mark.parametrize("attached", [False, True])
def test_launch_cannot_replace_existing_monitor(monkeypatch, attached):
    job = _job("run-17")
    controller = PersistentJobsController(_Source((job,)))
    first, second = _LaunchWindow(), _LaunchWindow()
    if attached:
        monkeypatch.setattr(controller_module, "create_attached_run_monitor_window", lambda *a, **k: first)
        controller.open_monitor_window(job.id)
    else:
        controller.track_launch_window(first)
        first.persistentJobChanged.emit(job.id)
    controller.track_launch_window(second)
    with pytest.raises(ValueError, match="another monitor window"):
        controller.register_launch_job(job.id, second)
    controller.open_monitor_window(job.id)
    assert controller.monitor_windows() == (first, second)
    assert first.raise_calls == 1
    assert second.show_calls == 0


def test_source_batch_updates_all_bound_views():
    source = _Source((_job("first"), _job("second")))
    controller = PersistentJobsController(source)
    views = (_view(), _view())
    changes = []
    for view in views:
        controller.bind_view(view)
        view.membershipChanged.connect(lambda: changes.append(True))

    source._jobs = {job.id: job for job in (_job("second", state="finished"), _job("third"))}
    for listener in source.listeners:
        listener(("first", "second", "third"))

    for view in views:
        assert {job.id: job.state for job in view.all_jobs} == {"second": "finished", "third": "running"}
    assert changes == [True, True]


def test_destroyed_view_is_removed_from_controller_registry():
    source = _Source((_job("run-17"),))
    controller = PersistentJobsController(source)
    view = _view()
    view.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    controller.bind_view(view)

    assert len(controller._views) == 1
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert len(controller._views) == 0


def test_untracked_launch_without_id_does_not_break_monitoring_other_run(monkeypatch):
    _application = QApplication.instance() or QApplication([])
    job = _job("project-run")
    controller = PersistentJobsController(_Source((job,)))
    untracked = _LaunchWindow(SimpleNamespace(record=None))
    controller.track_launch_window(untracked)
    created = []

    def create_monitor(*args, **kwargs):
        window = _MonitorWindow()
        created.append(window)
        return window

    monkeypatch.setattr(
        controller_module, "create_attached_run_monitor_window", create_monitor
    )
    controller.open_monitor_window(job.id)

    assert len(created) == 1
    assert controller.monitor_windows() == (untracked, created[0])


def test_postprocessing_retry_button_runs_worker_and_adopts_result(monkeypatch, tmp_path):
    _application = QApplication.instance() or QApplication([])
    record = _completed_record(tmp_path)
    completed = PersistentJob.from_run_record(record)
    job = replace(completed, file_state="failed", file_failure_phase="postprocessing")
    source = _Source((job,))
    result = TaskResult(None, None, record.execution.directory.local,
                        output_file=record.files.outputs.stdout.local_path, task_name="SCF")._bind_run_record(record)
    result.return_code = record.return_code
    calls = []

    def retry(job_id):
        calls.append(job_id)
        source.publish(completed)
        return result

    source.retry_postprocessing = retry
    adopted = []
    controller = PersistentJobsController(source, result_adopter=lambda *args: adopted.append(args))
    view = _view()
    controller.bind_view(view)
    monkeypatch.setattr(controller_module, 'run_modal_task', lambda parent, operation, **kwargs: operation())
    view.show()
    view.tree.setCurrentItem(view.tree.topLevelItem(0).child(0))
    assert view.retry_postprocessing_button.isVisible()
    view.retry_postprocessing_button.click()
    assert calls == [job.id]
    assert adopted == [(job.id, result, False)]
    assert not view.retry_postprocessing_button.isVisible()
    source.publish(PersistentJob.from_run_record(replace(record, return_code=139)))
    source.load_result = lambda _: result
    with pytest.raises(RuntimeError, match="changed while loading"):
        controller.load_result(job.id)
    assert len(adopted) == 1
    view.close()

def test_reconnect_action_is_visible_with_explanation_for_unknown_direct_run():
    _application = QApplication.instance() or QApplication([])
    job = replace(
        _job("direct-run", state="unknown"),
        attachable=False,
        reattach_unavailable_reason="Direct backend cannot reattach.",
    )
    view = _view()
    view.set_jobs(
        (job,),
    )
    assert not view.monitor_button.isHidden()
    assert not view.monitor_button.isEnabled()
    assert not view.reattach_notice.isHidden()
    assert "Direct backend" in view.reattach_notice.text()
    assert "status unverified" in view.status_value.text()


def test_reconnect_action_is_enabled_for_unknown_supervised_run():
    _application = QApplication.instance() or QApplication([])
    view = _view()
    view.set_jobs(
        (_job("supervised-run", state="unknown"),),
    )
    assert not view.monitor_button.isHidden()
    assert view.monitor_button.isEnabled()
    assert view.reattach_notice.isHidden()


def test_unknown_run_can_be_forgotten_only_after_dangerous_confirmation(monkeypatch):
    _app = QApplication.instance() or QApplication([])
    job = _job("unresolved", state="unknown")
    source = _Source((job,))
    calls = []

    def forget(job_id, *, force=False):
        calls.append((job_id, force))
        source._jobs.pop(job_id)
        for listener in tuple(source.listeners):
            listener((job_id,))

    source.forget = forget
    controller = PersistentJobsController(source)
    view = _view()
    controller.bind_view(view)
    monkeypatch.setattr(controller_module, "run_modal_task", lambda _view, fn, **_kwargs: fn())
    confirmations = []

    def prompt(dialog):
        confirmations.extend(label.text() for label in dialog.findChildren(QLabel))
        assert _selected_paths(dialog) == ()
        assert not dialog.select_all_button.isEnabled()
        dialog._confirm_selection()
        return dialog.result()

    monkeypatch.setattr(DeleteRunRecordDialog, "exec", prompt)
    view.forgetRequested.emit(job.id)
    assert calls == [(job.id, True)]
    assert any("might still be running" in item for item in confirmations)
    assert view.all_jobs == ()


def test_cancel_uses_native_backend_and_keeps_history(monkeypatch):
    _app = QApplication.instance() or QApplication([])
    job = replace(_job("active"), cancelable=True)
    source = _Source((job,))
    calls = []
    source.cancel = lambda job_id: calls.append(job_id)
    controller = PersistentJobsController(source)
    view = _view()
    controller.bind_view(view)
    monkeypatch.setattr(controller_module, "run_modal_task", lambda _view, fn, **_kwargs: fn())
    from PyQt6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    view.cancelRequested.emit(job.id)
    assert calls == [job.id]
    assert view.all_jobs == (job,)


def _selected_paths(dialog, *, remote=False, shared=False):
    plan = dialog.selection()[1 if remote else 0]
    return tuple(sorted(item["path"] for item in plan.observations
                        if not shared or item["path"] in plan.shared_referrers))


def test_delete_file_selection_is_explicit_and_displays_shared_references(monkeypatch, tmp_path):
    _app = QApplication.instance() or QApplication([])
    from datetime import datetime
    from PyQt6.QtCore import Qt
    import os

    job = _job("completed", state="finished")
    source = _Source((job,))
    own = tmp_path / "output.dos"
    shared = tmp_path / "shared.pot"
    own.write_text("output")
    shared.write_text("shared")
    os.utime(own, (1_700_000_000, 1_700_000_000))
    source.referenced_file_deletion = lambda _job_id: plan_file_deletion(
        {str(own): "file", str(shared): "file"}, references={FileReference(str(shared)): {"other": "Run other (Fe-SCF, project 123)"}},
        host="cluster",
    )
    calls = []
    source.forget = lambda job_id, **kwargs: calls.append((job_id, kwargs))
    source.remote_file_review = lambda _id: FileDeletionPlan(host="cluster")
    monkeypatch.setattr(controller_module, "start_future", lambda *_args, **_kwargs: None)
    controller = PersistentJobsController(source)
    view = _view()
    controller.bind_view(view)
    monkeypatch.setattr(controller_module, "run_modal_task", lambda _view, fn, **_kwargs: fn())

    def prompt_record_only(dialog):
        assert _selected_paths(dialog) == ()
        assert dialog.select_all_button.isEnabled()
        assert dialog.select_unshared_button.isEnabled()
        tree = dialog.file_table
        assert tree.topLevelItemCount() == 3
        first = tree.topLevelItem(0)
        assert first.text(0) == str(own)
        assert first.text(1) == datetime.fromtimestamp(
            own.stat().st_mtime
        ).strftime("%Y-%m-%d %H:%M:%S")
        assert first.checkState(0) == Qt.CheckState.Unchecked
        shared_row = tree.topLevelItem(1)
        assert shared_row.text(0) == str(shared)
        assert "Shared" in shared_row.text(2)
        assert "Run other" in shared_row.toolTip(2)
        assert tree.topLevelItem(2).text(0) == "SSH — checking"
        dialog._confirm_selection()
        return dialog.result()

    monkeypatch.setattr(DeleteRunRecordDialog, "exec", prompt_record_only)
    view.forgetRequested.emit(job.id)
    assert calls == [(job.id, {"force": False})]

    def prompt_select_unshared(dialog):
        dialog.select_unshared_button.click()
        assert _selected_paths(dialog) == (str(own),)
        assert _selected_paths(dialog, shared=True) == ()
        assert dialog.confirm_button.text() == "Delete run record and 1 file(s)"
        dialog._confirm_selection()
        return dialog.result()

    monkeypatch.setattr(DeleteRunRecordDialog, "exec", prompt_select_unshared)
    view.forgetRequested.emit(job.id)
    assert calls[-1] == (
        job.id, {
            "force": False,
            "confirmed": plan_file_deletion(
                {str(own): "file"}, references={}
            ).confirmed((str(own),)),
        },
    )

    def prompt_select_shared(dialog):
        dialog.select_all_button.click()
        assert _selected_paths(dialog) == tuple(sorted((str(own), str(shared))))
        assert _selected_paths(dialog, shared=True) == (str(shared),)
        assert "WARNING" in dialog.selection_summary.text()
        dialog.select_none_button.click()
        assert _selected_paths(dialog) == ()
        dialog._confirm_selection()
        return dialog.result()

    monkeypatch.setattr(DeleteRunRecordDialog, "exec", prompt_select_shared)
    view.forgetRequested.emit(job.id)
    assert calls[-1] == (job.id, {"force": False})


def test_shared_file_requires_second_confirmation(monkeypatch, tmp_path):
    _app = QApplication.instance() or QApplication([])
    from PyQt6.QtWidgets import QMessageBox

    path = tmp_path / "shared.out"
    path.write_text("important")
    plan = plan_file_deletion({str(path): "file"},
        references={FileReference(str(path)): {"another-job": "Run another-job (DOS, project B)"}})
    dialog = DeleteRunRecordDialog(_job("done", state="finished"), plan)
    dialog.select_all_files()
    prompts = []

    def cancel_first(_parent, title, question, *_buttons):
        prompts.append((title, question))
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "warning", cancel_first)
    dialog._confirm_selection()
    assert dialog.result() != dialog.DialogCode.Accepted
    assert "Run another-job" in prompts[0][1]

    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda *_args: QMessageBox.StandardButton.Yes,
    )
    dialog._confirm_selection()
    assert dialog.result() == dialog.DialogCode.Accepted
    confirmed, _ = dialog.confirmed
    dialog.select_none()
    assert confirmed is dialog.confirmed[0]
    assert confirmed.observations[0]["path"] == str(path)
    dialog.close()


def test_deletion_dialog_cancel_has_no_effect(monkeypatch):
    _app = QApplication.instance() or QApplication([])
    job = _job("finished", state="finished")
    source = _Source((job,))
    source.forget = lambda *_args, **_kwargs: pytest.fail("must not forget")
    controller = PersistentJobsController(source)
    view = _view()
    controller.bind_view(view)
    monkeypatch.setattr(
        DeleteRunRecordDialog, "exec",
        lambda dialog: dialog.DialogCode.Rejected,
    )
    view.forgetRequested.emit(job.id)
    assert source.job(job.id) is job


def test_deletion_dialog_lists_all_files_and_last_modified_dates(tmp_path):
    _app = QApplication.instance() or QApplication([])
    from datetime import datetime
    from PyQt6.QtCore import Qt
    import os

    paths = tuple(tmp_path / f"result_{index:02d}.dos" for index in range(24))
    for index, path in enumerate(paths):
        path.write_text(f"result {index}")
        os.utime(path, (1_700_000_000 + index * 60,) * 2)
    plan = plan_file_deletion({str(path): "file" for path in paths}, references={})
    dialog = DeleteRunRecordDialog(_job("complete", state="finished"), plan)
    assert dialog.file_table.topLevelItemCount() == 24
    assert not any(plan.observations for plan in dialog.selection())

    first = dialog.file_table.topLevelItem(0)
    last = dialog.file_table.topLevelItem(23)
    assert first.text(0) == str(paths[0])
    assert first.text(1) == datetime.fromtimestamp(
        paths[0].stat().st_mtime
    ).strftime("%Y-%m-%d %H:%M:%S")
    assert last.text(0) == str(paths[-1])
    assert last.text(1) == datetime.fromtimestamp(
        paths[-1].stat().st_mtime
    ).strftime("%Y-%m-%d %H:%M:%S")

    dialog.select_all_button.click()
    assert any(plan.observations for plan in dialog.selection())
    assert len(_selected_paths(dialog)) == 24
    assert all(
        dialog.file_table.topLevelItem(i).checkState(0) == Qt.CheckState.Checked
        for i in range(24)
    )
    dialog.select_none_button.click()
    assert _selected_paths(dialog) == ()
    # Each individual checkbox can be changed independently.
    dialog.file_table.topLevelItem(5).setCheckState(0, Qt.CheckState.Checked)
    assert _selected_paths(dialog) == (str(paths[5]),)
    dialog.close()



def test_ssh_preview_does_not_disable_local_selection(tmp_path):
    _app = QApplication.instance() or QApplication([])
    from PyQt6.QtCore import Qt

    local = tmp_path / "local.out"
    local.write_text("local")
    remote = "/remote/run/output.out"
    missing = "/remote/run/missing.out"
    shared = "/remote/run/shared.out"
    plan = plan_file_deletion({str(local): "file"}, references={}, host="cluster")
    dialog = DeleteRunRecordDialog(_job("done", state="finished"), plan)
    assert _selected_paths(dialog, remote=True) == ()
    assert dialog.select_all_button.isEnabled()
    dialog.select_unshared_button.click()
    assert _selected_paths(dialog) == (str(local),)
    assert _selected_paths(dialog, remote=True) == ()
    review = FileDeletionPlan(
        tuple({"path": path, "status": "ok", "kind": "file", "fingerprint": [1, inode, 0o100644, 8, 1_700_000_000_000_000_000, 1_700_000_000_000_000_000], "contents": []}
              for inode, path in enumerate((remote, shared), 3)) + ({"path": missing, "status": "missing"},),
        shared_referrers={shared: {"second": "Run second (DOS, project B)"}}, host="cluster",
    )
    dialog.set_remote_preview(review)
    assert dialog.file_table.topLevelItem(1).text(1).startswith("2023")
    dialog.select_unshared_button.click()
    assert _selected_paths(dialog) == (str(local),)
    assert _selected_paths(dialog, remote=True) == (remote,)
    checkable = Qt.ItemFlag.ItemIsUserCheckable
    assert dialog.file_table.topLevelItem(0).flags() & checkable
    assert dialog.file_table.topLevelItem(1).flags() & checkable
    assert dialog.file_table.topLevelItem(2).flags() & checkable
    assert not (dialog.file_table.topLevelItem(3).flags() & checkable)
    assert "Run second" in dialog.file_table.topLevelItem(2).toolTip(2)
    dialog.select_all_files()
    assert _selected_paths(dialog, remote=True, shared=True) == (shared,)
    dialog.select_none()
    assert _selected_paths(dialog) == _selected_paths(dialog, remote=True) == ()
    dialog.close()


def test_ssh_cleanup_starts_only_after_local_record_removal(monkeypatch, tmp_path):
    _app = QApplication.instance() or QApplication([])
    job = _job("finished", state="finished")
    source = _Source((job,))
    own = tmp_path / "output.out"
    own.write_text("local")
    remote = "/remote/output.out"
    source.referenced_file_deletion = lambda _id: plan_file_deletion({str(own): "file"}, references={}, host="cluster")
    remote_review = FileDeletionPlan(
        ({"path": remote, "status": "ok", "kind": "file", "fingerprint": [2, 3, 0o100644, 5, 1_700_000_000_000_000_000, 1_700_000_000_000_000_000], "contents": []},), host="cluster",
    )
    events = []
    pending = []

    class FakeThread:
        def __init__(self, *, target, **kwargs):
            self.target = target

        def start(self):
            pending.append(self.target)

    source.remote_file_review = lambda _id: remote_review
    removed_record = object()

    def forget(_id, **kwargs):
        assert own.exists()
        own.unlink()
        events.append(("local", kwargs))
        return removed_record

    def cleanup(*args):
        assert not own.exists()
        assert args[0] is removed_record
        events.append(("remote", args))
        raise OSError("SSH disconnected")

    source.forget = forget
    source.cleanup_remote_files = cleanup
    controller = PersistentJobsController(source)
    view = _view()
    controller.bind_view(view)
    monkeypatch.setattr(controller_module, "Thread", FakeThread)
    monkeypatch.setattr(controller_module, "run_modal_task", lambda _view, fn, **kw: fn())

    def prompt(dialog):
        dialog.set_remote_preview(remote_review)
        dialog.select_all_files()
        assert _selected_paths(dialog) == (str(own),)
        assert _selected_paths(dialog, remote=True) == (remote,)
        dialog._confirm_selection()
        return dialog.result()

    monkeypatch.setattr(DeleteRunRecordDialog, "exec", prompt)
    view.forgetRequested.emit(job.id)
    assert len(pending) == 2  # inspection and deferred deletion
    assert not own.exists()
    assert [event[0] for event in events] == ["local"]
    pending[-1]()  # Failure is reported asynchronously, not raised by local cleanup.
    assert [event[0] for event in events] == ["local", "remote"]



def test_local_directory_shows_children_and_requires_recursive_confirmation(
    monkeypatch, tmp_path,
):
    _app = QApplication.instance() or QApplication([])
    from PyQt6.QtWidgets import QMessageBox
    from ase2sprkkr_gui.gui.application.run_file_deletion import plan_file_deletion

    taudir = tmp_path / "tau"
    (taudir / "nested").mkdir(parents=True)
    (taudir / "nested" / "Fe.tau").write_text("tau")
    plan = plan_file_deletion({str(taudir): "directory"}, references={})
    dialog = DeleteRunRecordDialog(_job("done", state="finished"), plan)
    root = dialog.file_table.topLevelItem(0)
    assert root.text(0) == str(taudir)
    assert root.childCount() == 2
    assert root.child(1).text(1)  # Children's modification dates are displayed.
    dialog.select_unshared_files()
    assert _selected_paths(dialog) == (str(taudir),)
    prompts = []

    def warning(*args):
        prompts.append((args[1], args[2]))
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "warning", warning)
    dialog._confirm_selection()
    assert prompts[0][0] == "Delete entire directories?"
    assert dialog.result() != dialog.DialogCode.Accepted
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *_args: QMessageBox.StandardButton.Yes,
    )
    dialog._confirm_selection()
    assert dialog.result() == dialog.DialogCode.Accepted
    dialog.close()


def test_remote_directory_tree_preview_is_not_confused_with_local_file(tmp_path):
    _app = QApplication.instance() or QApplication([])
    from PyQt6.QtCore import Qt

    path = "/scratch/TAUDIR"
    child = path + "/Fe.tau"
    review = FileDeletionPlan(
        ({"path": path, "status": "ok", "kind": "directory",
            "fingerprint": [1, 10, 0o40755, 64, 1_700_000_000_000_000_000, 0],
            "contents": [{"path": child, "kind": "file",
                          "fingerprint": [1, 11, 0o100644, 6, 1_700_000_000_000_000_001, 0]}]},), host="cluster",
    )
    dialog = DeleteRunRecordDialog(
        _job("done", state="finished"),
        FileDeletionPlan(host="cluster"),
    )
    dialog.set_remote_preview(review)
    directory = dialog.file_table.topLevelItem(0)
    assert directory.childCount() == 1
    assert directory.child(0).text(0) == child
    assert not (directory.child(0).flags() & Qt.ItemFlag.ItemIsUserCheckable)
    dialog.select_unshared_files()
    assert _selected_paths(dialog, remote=True) == (path,)
    assert dialog.selection()[1].observations[0]["kind"] == "directory"
    assert "recursively" in dialog.selection_summary.text()
    dialog.close()


def test_open_job_by_id_follows_unfinished_run(monkeypatch):
    _application = QApplication.instance() or QApplication([])
    job = _job("run-17")
    source = _Source((job,))
    controller = PersistentJobsController(source)
    opened = []
    monkeypatch.setattr(controller, "open_monitor_window", opened.append)
    parent = QWidget()

    assert controller.open_job(job.id, parent)
    assert opened == [job.id]
    assert source.job_changed_calls == [job.id]
    parent.close()


def test_open_job_by_id_loads_completed_result(monkeypatch):
    _application = QApplication.instance() or QApplication([])
    job = _job("run-17", state="finished")
    source = _Source((job,))
    controller = PersistentJobsController(source)
    loaded = []
    monkeypatch.setattr(
        controller, "_load_result_requested",
        lambda parent, job_id: loaded.append((parent, job_id)),
    )
    parent = QWidget()

    assert controller.open_job(job.id, parent)
    assert loaded == [(parent, job.id)]
    parent.close()


def test_open_job_by_id_missing_or_unattachable_warns(monkeypatch):
    _application = QApplication.instance() or QApplication([])
    job = _job("run-17", state="running")
    source = _Source((job,))
    controller = PersistentJobsController(source)
    parent = QWidget()
    warnings = []
    monkeypatch.setattr(
        controller_module.QMessageBox, "warning",
        lambda _parent, title, message: warnings.append((title, message)),
    )
    assert not controller.open_job("no-such-id", parent)
    assert "not found" in warnings[-1][1]
    source.publish(replace(job, attachable=False,
                           reattach_unavailable_reason="No saved backend identity"))
    assert not controller.open_job(job.id, parent)
    assert warnings[-1] == ("Cannot Follow Job", "No saved backend identity")
    parent.close()


def test_open_job_download_failure_explains_retry(monkeypatch):
    _application = QApplication.instance() or QApplication([])
    job = _job("run-17", state="failed")
    source = _Source((job,))
    controller = PersistentJobsController(source)
    parent = QWidget()
    warnings = []
    monkeypatch.setattr(
        controller_module.QMessageBox, "warning",
        lambda _parent, title, message: warnings.append((title, message)),
    )
    assert job.can_retry_download
    assert not controller.open_job(job.id, parent)
    assert "Retry download" in warnings[-1][1]
    parent.close()


def test_completed_job_can_reopen_result_window_without_restart(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    job = _job("finished-run", state="finished")
    source = _Source((job,))
    output = tmp_path / "Fe_SCF.out"
    output.write_text("native SCF stdout\n", encoding="utf-8")
    result = SimpleNamespace(output_values={}, result_values={}, output_file=output,
                             files={}, require_current_file=lambda path: FileVersion.capture(path, digest=False).fingerprint)
    loads = []
    source.load_result = lambda job_id: (loads.append(job_id), result)[1]
    controller = PersistentJobsController(source)
    view = _view()
    controller.bind_view(view)
    view._show_job(job)
    assert not view.open_result_window_button.isHidden()

    created = []

    class ResultWindow(_MonitorWindow):
        def __init__(self, value, *, title, record=None, saved_output=None, task_name=None):
            super().__init__()
            assert value is result
            assert title == ("Results — Fe-SCF" if record is None else "Results — SCF")
            assert task_name == "SCF"
            assert saved_output.warning is None
            assert saved_output.text == "native SCF stdout\n"
            created.append(self)

    def modal_task(_parent, operation, *, on_success, **_kwargs):
        return on_success(operation.result())

    monkeypatch.setattr(controller_module, "CompletedResultWindow", ResultWindow)
    monkeypatch.setattr(controller_module, "run_modal_task", modal_task)

    view.open_result_window_button.click()
    view.showResultWindowRequested.emit(job.id)

    assert loads == [job.id]
    assert len(created) == 1
    assert created[0].show_calls == 2
    assert created[0].raise_calls == 2
    assert controller._result_windows[job.id] is created[0]
    assert controller._monitor_windows == {}
    record = SimpleNamespace(id=1, result=result, task_name="SCF", output_path=output, output_version=None)
    controller.open_result_window(record.id, view, record=record)
    controller.open_result_window(record.id, view, record=record)
    assert loads == [job.id]
    assert len(created) == 2
    assert created[-1].show_calls == 2
    app.processEvents()


def test_completed_job_reuses_original_monitor_instead_of_reloading(monkeypatch):
    _app = QApplication.instance() or QApplication([])
    job = _job("finished-run", state="finished")
    source = _Source((job,))
    controller = PersistentJobsController(source)
    view = _view()
    controller.bind_view(view)
    monitor = _MonitorWindow()
    controller._monitor_windows[monitor] = job.id

    def unexpected_load(_job_id):
        raise AssertionError("Result must not be parsed again with a live monitor")

    source.load_result = unexpected_load
    controller.open_result_window(job.id, view)

    assert monitor.show_calls == 1
    assert monitor.raise_calls == 1
    assert controller._result_windows == {}


def test_result_window_distinguishes_verified_partial_output(monkeypatch):
    _app = QApplication.instance() or QApplication([])
    running = _job("running")
    finished = _job("finished", state="finished")
    download_failed = _job("download-failed", state="failed")
    source = _Source((running, finished, download_failed))
    controller = PersistentJobsController(source)
    view = _view()
    controller.bind_view(view)

    view._show_job(running)
    assert view.open_result_window_button.isHidden()
    view._show_job(download_failed)
    assert view.open_result_window_button.isHidden()
    partial = replace(download_failed, can_inspect_output=True)
    source.publish(partial)
    view._show_job(partial)
    assert not view.open_result_window_button.isHidden()
    assert view.open_result_window_button.text() == "Inspect saved OUT"
    assert view.load_result_button.isHidden()
    from ase2sprkkr_gui.gui.application.saved_output import SavedOutput
    output = SavedOutput(text="verified text")
    source.read_partial_output = lambda job_id: output
    monkeypatch.setattr(controller_module, "run_modal_task", lambda parent, operation, **kwargs: operation())
    opened = []
    def raw_window(result, parent, **kwargs):
        assert result is None and kwargs["saved_output"] is output
        return SimpleNamespace(exec=lambda: opened.append(kwargs["title"]))
    monkeypatch.setattr(controller_module, "CompletedResultWindow", raw_window)
    controller.open_result_window(partial.id, view)
    assert opened == ["Saved OUT — collection incomplete"]
    assert not controller._result_windows
    view._show_job(finished)
    assert not view.open_result_window_button.isHidden()
    assert view.open_result_window_button.text() == "Open result window"


def test_closed_result_window_can_be_created_again(monkeypatch):
    app = QApplication.instance() or QApplication([])
    job = _job("finished-run", state="finished")
    source = _Source((job,))
    result = SimpleNamespace(output_values={}, result_values={}, files={}, output_file=None)
    source.load_result = lambda _job_id: result
    controller = PersistentJobsController(source)
    parent = _view()
    controller.bind_view(parent)

    created = []

    class ResultWindow(QWidget):
        def __init__(self, value, *, title, record=None, saved_output=None, task_name=None):
            super().__init__()
            assert value is result
            assert task_name == "SCF"
            assert saved_output.warning is not None
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            created.append(self)

    monkeypatch.setattr(controller_module, "CompletedResultWindow", ResultWindow)
    monkeypatch.setattr(
        controller_module, "run_modal_task",
        lambda _parent, operation, *, on_success, **kwargs: on_success(operation.result()),
    )

    controller.open_result_window(job.id, parent)
    assert len(created) == 1
    created[-1].close()
    app.processEvents()
    assert job.id not in controller._result_windows

    controller.open_result_window(job.id, parent)
    assert len(created) == 2
    assert controller._result_windows[job.id] is created[-1]
    created[-1].close()
    app.processEvents()



def test_one_controller_owns_both_stores_without_session_history_rows(monkeypatch, tmp_path, make_job_source):
    from kkrunner import MemoryRunStore, RunManager, RunStore, RunState, RunFileState
    from kkrunner.runs import RunRecord
    from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJobSource

    app = QApplication.instance() or QApplication([])
    disk, memory = RunManager(RunStore(tmp_path / "runs")), RunManager(MemoryRunStore())
    same = RunRecord.new(directory=tmp_path).id
    for manager in (disk, memory):
        manager.store.save(replace(RunRecord.new(run_id=same, directory=tmp_path,
                           metadata={"ase2sprkkr": {"task": "SCF"}}), state=RunState.RUNNING, file_state=RunFileState.WAITING))
    source = make_job_source(disk, session_manager=memory)
    controller = PersistentJobsController(source)
    view = _view()
    controller.bind_view(view)
    assert {job.id for job in view.all_jobs} == {same}

    first = _LaunchWindow(SimpleNamespace(id=same, record=disk.store.get(same)))
    second = _LaunchWindow(SimpleNamespace(id=same, record=memory.store.get(same)))
    controller.track_launch_window(first)
    controller.track_launch_window(second)
    # The pending monitor must be reused even before its queued launch signal.
    monkeypatch.setattr(controller_module, "create_attached_run_monitor_window",
                        lambda *a, **k: pytest.fail("unexpected second monitor"))
    controller.open_monitor_window(same)
    controller.open_monitor_window(f"session/{same}")
    assert set(controller.monitor_windows()) == {first, second}

    updated = memory.store._update(memory.store.get(same), lambda current: replace(
        current, state=RunState.FAILED, updated_at=datetime.now(timezone.utc).isoformat(),
    ))
    source.job_changed(updated)
    app.processEvents()
    assert {job.id for job in view.all_jobs} == {same}
    assert view.all_jobs[0].state == "running"
    assert source.job(f"session/{same}").state == "failed"
    controller.refresh_views(view)
    assert {job.id for job in view.all_jobs} == {same}
    view.close()


@pytest.mark.parametrize("file_state", ["discovering", "collecting"])
def test_recovery_reuses_normal_monitor_registry_and_skips_live_launches(monkeypatch, file_state):
    app = QApplication.instance() or QApplication([])
    interrupted = _job("interrupted", state="finished", file_state=file_state)
    ready = _job("ready", state="finished", file_state="ready")
    live = _job("live", state="finished", file_state=file_state)
    running = _job("running")
    session = _job("session/hidden")
    failed = _job("failed", state="failed")
    source = _Source((interrupted, live, running, session, failed, ready))
    controller = PersistentJobsController(source)
    launch = _LaunchWindow(SimpleNamespace(record=SimpleNamespace(id=live.id, store=None)))
    controller.track_launch_window(launch)
    created = []

    def create_monitor(job, *args, **kwargs):
        window = _MonitorWindow()
        created.append((job.id, window))
        return window

    monkeypatch.setattr(controller_module, "create_attached_run_monitor_window", create_monitor)
    controller.recover_incomplete()
    controller.recover_incomplete()

    assert len(created) == 1
    job_id, window = created[0]
    assert job_id == interrupted.id
    assert window.started_hidden
    assert window.show_calls == 0
    assert set(controller.monitor_windows()) == {launch, window}

    controller.open_monitor_window(interrupted.id)
    assert len(created) == 1
    assert window.show_calls == 1
    assert window.start_calls == 1
    assert app is QApplication.instance()


def test_restoring_windows_does_not_retry_terminal_download(monkeypatch):
    failed = _job("failed-download", state="failed")
    running = _job("running")
    source = _Source((failed, running))
    controller = PersistentJobsController(source)
    calls = []
    monkeypatch.setattr(controller, "retry_download", lambda job_id: calls.append(("retry", job_id)))
    monkeypatch.setattr(controller, "open_result_window", lambda job_id, parent: calls.append(("result", job_id)))
    monkeypatch.setattr(controller, "open_monitor_window", lambda job_id: calls.append(("monitor", job_id)))

    controller.restore_window(failed.id, None)
    controller.restore_window(running.id, None)
    assert calls == [("monitor", running.id)]


def test_restore_ready_window_uses_local_processing(monkeypatch):
    ready = _job("ready", state="finished", file_state="ready")
    controller = PersistentJobsController(_Source((ready,)))
    calls = []

    def process(parent, job_id):
        calls.append(("process", job_id))
        return True

    monkeypatch.setattr(controller, "_retry_postprocessing_requested", process)
    monkeypatch.setattr(controller, "open_result_window", lambda job_id, parent: calls.append(("result", job_id)))
    monkeypatch.setattr(controller, "open_monitor_window", lambda job_id: pytest.fail("No backend attachment"))
    controller.restore_window(ready.id, None)
    assert calls == [("process", ready.id), ("result", ready.id)]


def test_selected_result_is_invalidated_by_result_revision_not_metadata_refresh(monkeypatch):
    app = QApplication.instance() or QApplication([])
    job = _job("finished", state="finished")
    view = _view()
    view.set_jobs((job,))
    displayed = []
    monkeypatch.setattr(view.result_widget, "set_result", displayed.append)
    result = ResultPresentation(result_id=None)
    view.set_result(job.id, result)
    view.update_jobs({job.id: replace(job, updated_at="2026-12-01T10:00:00+00:00")})
    assert displayed == [result]
    view.update_jobs({job.id: replace(job, return_code=7)})
    assert displayed == [result, None]
    view.set_result(job.id, result)
    view.set_jobs((job,))
    assert displayed == [result, None, result, None]
    view.close()
