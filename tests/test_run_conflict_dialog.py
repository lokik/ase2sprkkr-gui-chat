"""Regression tests for the persistent file-conflict resolution workflow."""
from __future__ import annotations

import os
import pytest
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ase import Atoms
from ase2sprkkr import InputParameters
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox
from kkrunner import RunFileState, RunManager, RunState, RunStore
from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs import DuplicateSubmissionError, RunRecord
from kkrunner.runs.conflicts import conflicting_files

from ase2sprkkr_gui.gui.application.execution_cancellation import RunCancellation
from ase2sprkkr_gui.gui.application.workspace_controller import CalculationRequest
from ase2sprkkr_gui.gui.dialogs import run_calculation as calculation
from ase2sprkkr_gui.gui.dialogs.run_conflict import SubmissionConflictDialog


def _conflict(tmp_path, *, count=1):
    manager = RunManager(RunStore(tmp_path / "history"))
    files = FileManifest.from_declarations(output_file=tmp_path / "same.out")
    proposed = RunRecord.new(directory=tmp_path, files=files)
    for index in range(count):
        record = RunRecord.new(
            directory=tmp_path,
            files=files,
            project_id="old-project",
            metadata={
                "ase2sprkkr": {"dataset": f"Fe_SCF_{index}", "task": "SCF"}
            },
        )
        manager.store.save(replace(record, state=RunState.RUNNING, file_state=RunFileState.WAITING))
    return manager, DuplicateSubmissionError(proposed, manager.conflicts(proposed, all_details=True))


def _request(tmp_path):
    return CalculationRequest(
        atoms=Atoms("Fe"), input_parameters=InputParameters.for_task("DOS"),
        directory=str(tmp_path), structure_id=None, state_id=None,
    )


def _window(tmp_path, manager, conflict):
    window = calculation.SprkkrRunWindow(
        _request(tmp_path)
    )
    window._execution_manager = manager
    dialog = SubmissionConflictDialog(conflict, parent=window)
    window._conflict_dialog = dialog
    dialog.actionRequested.connect(window._on_conflict_action)

    class ImmediateThread:
        def __init__(self, *, target, **_kwargs):
            self._target = target

        def start(self):
            self._target()

    window._background_thread_factory = ImmediateThread
    return window, dialog


def _select(dialog, index=0):
    dialog.details.topLevelItem(index).setCheckState(
        0, Qt.CheckState.Checked
    )


def test_conflict_list_has_job_ids_file_paths_and_disabled_calculate(tmp_path):
    app = QApplication.instance() or QApplication([])
    _manager, conflict = _conflict(tmp_path)
    dialog = SubmissionConflictDialog(conflict)

    assert dialog.details.topLevelItemCount() == 1
    item = dialog.details.topLevelItem(0)
    assert "Fe_SCF_0" in item.text(0)
    assert conflict.conflicts[0].id in item.toolTip(0)
    assert item.childCount() >= 1
    assert str(tmp_path / "same.out") in item.child(0).text(0)
    assert "writes" in item.child(0).text(1)
    assert not dialog.calculate_button.isEnabled()
    assert not dialog.delete_button.isEnabled()
    assert dialog.cancel_button.isDefault()

    requests = []
    dialog.actionRequested.connect(lambda action, ids: requests.append((action, ids)))
    _select(dialog)
    assert dialog.delete_button.isEnabled()
    dialog.stop_button.click()
    assert requests == [("stop", (conflict.conflicts[0].key,))]
    assert not dialog.calculate_button.isEnabled()
    assert app is QApplication.instance()


def test_temporary_file_reservation_can_be_forcibly_forgotten(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    manager = RunManager(RunStore(tmp_path / "history"))
    path = str(tmp_path / "same.out")
    proposed = RunRecord.new(directory=tmp_path, files=FileManifest.from_declarations(output_file=path))
    with manager.file_mutation((FileEntry(path),)):
        conflict = DuplicateSubmissionError(proposed, manager.conflicts(proposed, all_details=True))
        window, dialog = _window(tmp_path, manager, conflict)
        item = dialog.details.topLevelItem(0)
        assert item.text(0) == "Active file operation"
        assert path in item.child(0).text(0)
        assert not dialog.calculate_button.isEnabled()
        _select(dialog)
        assert not dialog.stop_button.isEnabled()
        assert dialog.delete_button.isEnabled()
        monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.StandardButton.Yes)
        dialog.delete_button.click()
        assert dialog.calculate_button.isEnabled()
        assert not manager.conflicts(proposed)
    assert dialog.calculate_button.isEnabled()
    assert app is QApplication.instance()


def test_worker_routes_duplicate_submission_to_conflict_not_error(monkeypatch, tmp_path):
    _manager, conflict = _conflict(tmp_path)

    class FakeExecution:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            raise conflict

    monkeypatch.setattr(calculation, "SprkkrExecution", FakeExecution)
    worker = calculation._SprkkrRunWorker(object(), RunCancellation())
    seen, errors, ended = [], [], []
    worker.conflict.connect(seen.append)
    worker.error.connect(errors.append)
    worker.cancelled.connect(lambda: ended.append(True))
    worker.run()

    assert seen == [conflict]
    assert errors == []
    assert ended == [True]


def test_delete_only_selected_job_preserves_other_conflicts(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path, count=2)
    _window_obj, dialog = _window(tmp_path, manager, conflict)
    first, second = (r.id for r in conflict.conflicts)
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda *_args: QMessageBox.StandardButton.Yes,
    )

    _select(dialog, 0)
    dialog.delete_button.click()

    try:
        manager.store.get(first)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("selected record must be removed")
    assert manager.store.get(second).state == RunState.RUNNING
    assert dialog.details.topLevelItemCount() == 1
    assert not dialog.calculate_button.isEnabled()
    assert dialog.result() == QDialog.DialogCode.Rejected

    _select(dialog)
    dialog.delete_button.click()
    assert not dialog._conflict.conflicts
    assert dialog.calculate_button.isEnabled()
    assert dialog.result() == QDialog.DialogCode.Rejected
    assert app is QApplication.instance()


def test_failed_cancellation_remains_selectable_for_other_actions(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    _window_obj, dialog = _window(tmp_path, manager, conflict)
    old_id = conflict.conflicts[0].id

    def cannot_cancel(record):
        assert record.id == old_id
        raise NotImplementedError("No verified PID")

    monkeypatch.setattr(manager, "cancel", cannot_cancel)
    _select(dialog)
    dialog.stop_button.click()

    assert not dialog.calculate_button.isEnabled()
    assert dialog.details.topLevelItemCount() == 1
    assert "No verified PID" in dialog.details.topLevelItem(0).child(0).text(1)
    assert dialog.delete_button.isEnabled()
    assert manager.store.get(old_id).state == RunState.RUNNING
    assert app is QApplication.instance()


def test_confirmed_cancellation_enables_calculate_but_does_not_autostart(
    monkeypatch, tmp_path
):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    _window_obj, dialog = _window(tmp_path, manager, conflict)
    old_id = conflict.conflicts[0].id

    def confirmed_cancel(record):
        assert record.id == old_id
        now = datetime.now(timezone.utc).isoformat()
        return manager.store.update(record, lambda current: replace(
            current, state=RunState.CANCELLED, file_state=RunFileState.DONE, updated_at=now, finished_at=now,
        ))

    monkeypatch.setattr(manager, "cancel", confirmed_cancel)
    _select(dialog)
    dialog.stop_button.click()

    assert manager.store.get(old_id).state == RunState.CANCELLED
    assert dialog.calculate_button.isEnabled()
    assert dialog.result() == QDialog.DialogCode.Rejected
    # Confirmed cancellation did not manually override job history.
    assert not dialog._manual_override
    dialog.calculate_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert app is QApplication.instance()


def test_manual_clear_requires_second_confirmation_before_calculate(
    monkeypatch, tmp_path
):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    window, dialog = _window(tmp_path, manager, conflict)
    responses = [QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.Cancel,
                 QMessageBox.StandardButton.Yes]
    warnings = []

    def warn(_parent, _title, message, *_args):
        warnings.append(message)
        return responses.pop(0)

    monkeypatch.setattr(QMessageBox, "warning", warn)
    _select(dialog)
    dialog.delete_button.click()
    assert dialog.calculate_button.isEnabled()
    dialog.calculate_button.click()
    assert dialog.result() == QDialog.DialogCode.Rejected
    dialog.calculate_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert all("still" in warning and "processes" in warning for warning in warnings[1:])
    assert app is QApplication.instance()


def test_refresh_rechecks_new_conflicts_not_only_initial_ids(tmp_path):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    window, dialog = _window(tmp_path, manager, conflict)
    first = conflict.conflicts[0]
    # A separate process reserves the same files after opening the dialog.
    second = RunRecord.new(
        directory=tmp_path, files=first.files,
        metadata={"ase2sprkkr": {"dataset": "Other", "task": "SCF"}},
    )
    second = manager.store.save(replace(second, state=RunState.RUNNING,
                                        file_state=RunFileState.WAITING))
    dialog.refresh_button.click()
    ids = {record.id for record in dialog._conflict.conflicts}

    assert ids == {first.id, second.id}
    assert not dialog.calculate_button.isEnabled()
    assert not window._background_operations
    assert app is QApplication.instance()


def test_failed_conflict_recheck_never_enables_calculate(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    window, dialog = _window(tmp_path, manager, conflict)
    dialog.set_conflicts(DuplicateSubmissionError(conflict.record, ()))
    assert dialog.calculate_button.isEnabled()

    def unreadable(*_args, **_kwargs):
        raise OSError("history unavailable")

    monkeypatch.setattr(manager.store, "runs", unreadable)
    dialog.refresh_button.click()

    assert "history unavailable" in dialog.status_label.text()
    assert not dialog.calculate_button.isEnabled()
    assert not window._background_operations
    assert app is QApplication.instance()


def test_destructive_action_cancel_confirmation_changes_nothing(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    dialog = SubmissionConflictDialog(conflict)
    _select(dialog)
    calls = []
    dialog.actionRequested.connect(lambda *args: calls.append(args))
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda *_args: QMessageBox.StandardButton.Cancel,
    )
    dialog.delete_button.click()
    assert calls == []
    assert manager.store.get(conflict.conflicts[0].id).state == RunState.RUNNING
    assert app is QApplication.instance()


def test_cancel_from_conflict_dialog_returns_to_run_setup(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    _manager, conflict = _conflict(tmp_path)
    window = calculation.SprkkrRunWindow(_request(tmp_path))
    returned = []
    monkeypatch.setattr(window, "_return_to_setup", lambda: returned.append(True))
    monkeypatch.setattr(
        SubmissionConflictDialog, "exec",
        lambda dialog: (dialog.cancel_button.click() or dialog.result()),
    )
    window._on_conflict(conflict)

    assert returned == [True]
    assert app is QApplication.instance()


def test_calculate_action_launches_only_after_resolution(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    _manager, conflict = _conflict(tmp_path)
    window = calculation.SprkkrRunWindow(_request(tmp_path))
    started = []
    monkeypatch.setattr(window, "_retry_after_conflict", lambda: started.append(True))

    def user_resolves_and_calculates(dialog):
        assert not dialog.calculate_button.isEnabled()
        dialog.set_conflicts(DuplicateSubmissionError(conflict.record, ()))
        dialog.calculate_button.click()
        return dialog.result()

    monkeypatch.setattr(SubmissionConflictDialog, "exec", user_resolves_and_calculates)
    window._on_conflict(conflict)

    assert started == [True]
    assert app is QApplication.instance()



def test_pending_backend_stop_does_not_close_dialog_or_allow_calculation(
    monkeypatch, tmp_path
):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    _window_obj, dialog = _window(tmp_path, manager, conflict)
    original = conflict.conflicts[0]

    def pending_cancel(record):
        assert record.id == original.id
        return manager.store.get(record.id)

    monkeypatch.setattr(manager, "cancel", pending_cancel)
    _select(dialog)
    dialog.stop_button.click()

    assert manager.store.get(original.id).state == RunState.RUNNING
    assert dialog.details.topLevelItemCount() == 1
    assert not dialog.calculate_button.isEnabled()
    assert dialog.result() == QDialog.DialogCode.Rejected
    assert app is QApplication.instance()


def test_conflict_actions_use_foreign_store(tmp_path, monkeypatch):
    from kkrunner import MemoryRunStore
    app = QApplication.instance() or QApplication([])
    disk, original = _conflict(tmp_path)
    memory = RunManager(MemoryRunStore(), conflict_stores=(disk.store,))
    disk.conflict_stores = (memory.store,)
    memory_record = RunRecord.new(directory=tmp_path, files=original.record.files)
    memory_record = memory.store.save(replace(memory_record, state=RunState.RUNNING,
                                               file_state=RunFileState.WAITING))
    conflict = DuplicateSubmissionError(original.record, ((memory_record, conflicting_files(original.record, memory_record)),))
    window, dialog = _window(tmp_path, disk, conflict)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: QMessageBox.StandardButton.Yes)
    _select(dialog)
    dialog.delete_button.click()
    with pytest.raises(FileNotFoundError):
        memory.store.get(memory_record.id)
    assert disk.store.get(original.conflicts[0].id).state == RunState.RUNNING
    assert dialog.details.topLevelItemCount() == 1
    assert app is QApplication.instance()


def test_same_id_conflicts_select_independently(tmp_path, monkeypatch):
    from kkrunner import MemoryRunStore
    app = QApplication.instance() or QApplication([])
    disk, original = _conflict(tmp_path)
    old = original.conflicts[0]
    memory = RunManager(MemoryRunStore(), conflict_stores=(disk.store,))
    disk.conflict_stores = (memory.store,)
    other = memory.store.save(replace(RunRecord.new(directory=tmp_path, files=old.files, run_id=old.id),
                                     state=RunState.RUNNING, file_state=RunFileState.WAITING))
    window, dialog = _window(tmp_path, disk, DuplicateSubmissionError(original.record, disk.conflicts(original.record, all_details=True)))
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: QMessageBox.StandardButton.Yes)
    _select(dialog, 1)
    dialog.delete_button.click()
    assert disk.store.get(old.id).state == RunState.RUNNING
    with pytest.raises(FileNotFoundError):
        memory.store.get(other.id)
    assert dialog.details.topLevelItemCount() == 1
    assert app is QApplication.instance()


def test_submission_thread_end_cannot_destroy_open_conflict_dialog(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    _manager, conflict = _conflict(tmp_path)
    window = calculation.SprkkrRunWindow(_request(tmp_path))
    window.show()
    window._close_requested = True
    restarted = []
    monkeypatch.setattr(window, "_retry_after_conflict", lambda: restarted.append(True))

    def resolve(dialog):
        # The old submission thread can finish while the conflict dialog is
        # nested in its modal event loop, even if a close was already latched.
        window._thread_finished()
        assert window.isVisible()
        assert not window.close()
        assert not window.shutdown_blocked
        dialog.set_busy(True)
        window._on_conflict_action_finished((conflict, {}), None)
        assert dialog.cancel_button.isEnabled()
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(SubmissionConflictDialog, "exec", resolve)
    window._on_conflict(conflict)

    assert not restarted
    assert not window.isVisible()
    assert not window.shutdown_blocked
    assert app is QApplication.instance()


def test_shutdown_closes_idle_conflict_dialog_without_reopening_setup(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    _manager, conflict = _conflict(tmp_path)
    window = calculation.SprkkrRunWindow(_request(tmp_path))
    returned = []
    monkeypatch.setattr(window, "_return_to_setup", lambda: returned.append(True))

    def resolve(dialog):
        assert not window.shutdown_blocked
        assert window.request_shutdown() == ()
        assert dialog.result() == QDialog.DialogCode.Rejected
        return dialog.result()

    monkeypatch.setattr(SubmissionConflictDialog, "exec", resolve)
    window._on_conflict(conflict)
    assert not returned
    window.close()
    assert app is QApplication.instance()


def test_shutdown_waits_for_current_conflict_action_and_closes_dialog(monkeypatch, tmp_path):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QWidget
    from ase2sprkkr_gui.main import GuiApplication

    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    parent = QWidget()
    window = calculation.SprkkrRunWindow(_request(tmp_path))
    window._execution_manager = manager
    calls = []

    class DeferredThread:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            QTimer.singleShot(0, self.target)

    window._background_thread_factory = DeferredThread
    monkeypatch.setattr(window, "_return_to_setup", lambda: calls.append("setup"))
    monkeypatch.setattr(window, "_retry_after_conflict", lambda: calls.append("retry"))
    original_refresh = manager.refresh

    def refresh(records):
        calls.append("refresh")
        return original_refresh(records)

    monkeypatch.setattr(manager, "refresh", refresh)
    gui = SimpleNamespace(
        persistent_jobs_controller=SimpleNamespace(monitor_windows=lambda: (window,)),
        _workflow_window=parent,
    )

    def resolve(dialog):
        dialog.refresh_button.click()
        assert window._background_operations
        assert calls == []
        assert GuiApplication._stop_run_monitors_for_exit(gui)
        assert calls == ["refresh"]
        assert dialog.result() == QDialog.DialogCode.Rejected
        assert not window._background_operations
        return dialog.result()

    monkeypatch.setattr(SubmissionConflictDialog, "exec", resolve)
    window._on_conflict(conflict)
    assert calls == ["refresh"]
    window.close()
    parent.close()
    assert app is QApplication.instance()


def test_conflict_action_failure_releases_dialog_and_prevents_calculate(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    window, dialog = _window(tmp_path, manager, conflict)
    dialog.set_conflicts(DuplicateSubmissionError(conflict.record, ()))
    assert dialog.calculate_button.isEnabled()

    def fail(*_args):
        raise RuntimeError("unexpected worker failure")

    monkeypatch.setattr(window, "_resolve_conflict_action", fail)
    dialog.refresh_button.click()
    assert "unexpected worker failure" in dialog.status_label.text()
    assert dialog.cancel_button.isEnabled()
    assert not dialog.calculate_button.isEnabled()
    assert not window._background_operations
    assert window.request_shutdown() == ()
    window._conflict_dialog = None
    window.close()
    assert app is QApplication.instance()


def test_force_forget_does_not_wait_for_pending_refresh_or_reapply_its_result(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    window, dialog = _window(tmp_path, manager, conflict)
    pending = []

    class DeferredRemote:
        def __init__(self, *, target, name, **kwargs):
            self.target, self.name = target, name

        def start(self):
            if self.name.endswith("/False"):
                pending.append(self.target)
            else:
                self.target()

    window._background_thread_factory = DeferredRemote
    original = window._resolve_conflict_action

    def resolve(action, *args):
        if action == "refresh":
            return conflict, {}
        return original(action, *args)

    monkeypatch.setattr(window, "_resolve_conflict_action", resolve)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.StandardButton.Yes)
    _select(dialog)
    dialog.refresh_button.click()
    assert pending and not dialog.calculate_button.isEnabled()
    assert dialog.delete_button.isEnabled() and dialog.cancel_button.isEnabled()
    with manager.store.observation_lock(conflict.conflicts[0]):
        dialog.delete_button.click()
        assert dialog.calculate_button.isEnabled()
        assert not manager.conflicts(conflict.record)
    pending.pop()()
    assert dialog.calculate_button.isEnabled()
    assert not dialog.conflicting_records
    assert not window._background_operations
    assert app is QApplication.instance()


def test_corrupt_history_can_be_forgotten_only_after_confirmation(monkeypatch, tmp_path):
    from kkrunner.runs import CorruptRunRecord

    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    record = conflict.conflicts[0]
    path = manager.store._path(record)
    path.write_text("invalid history")
    with pytest.raises(CorruptRunRecord) as caught:
        manager.conflicts(conflict.record)
    window, _dialog = _window(tmp_path, manager, conflict)
    window._conflict_dialog = None
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.StandardButton.Cancel)
    window._on_corrupt_history(caught.value)
    assert path.exists()
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.StandardButton.Yes)
    window._on_corrupt_history(caught.value)
    assert not path.exists()
    assert not manager.conflicts(conflict.record)
    assert app is QApplication.instance()


def test_corrupt_history_during_conflict_recheck_uses_same_local_resolution(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    manager, conflict = _conflict(tmp_path)
    window, dialog = _window(tmp_path, manager, conflict)
    record = conflict.conflicts[0]
    path = manager.store._path(record)
    path.write_text("invalid history")
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.StandardButton.Yes)
    dialog.refresh_button.click()
    assert not dialog.calculate_button.isEnabled()
    app.processEvents()
    assert not path.exists()
    assert dialog.calculate_button.isEnabled()
    assert dialog._manual_override
    assert not window._background_operations
