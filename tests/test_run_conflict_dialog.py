"""Regression tests for the persistent file-conflict resolution workflow."""
from __future__ import annotations

import pytest
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace


from ase import Atoms
from ase2sprkkr import InputParameters
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QMessageBox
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
        directory=str(tmp_path), state_id=None,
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


def test_temporary_file_reservation_can_be_forcibly_forgotten(tmp_path, monkeypatch):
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
        warnings = []
        def confirm(*args):
            warnings.append(args)
            return QMessageBox.StandardButton.Yes
        monkeypatch.setattr(QMessageBox, "warning", confirm)
        dialog.delete_button.click()
        assert dialog.calculate_button.isEnabled()
        assert not manager.conflicts(proposed)
        dialog.calculate_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert len(warnings) == 1


@pytest.mark.parametrize("conflicting", [False, True])
def test_worker_routes_conflicts_and_execution_errors_to_distinct_signals(monkeypatch, tmp_path, conflicting):
    _manager, conflict = _conflict(tmp_path)
    error = RuntimeError("SCF failed after starting")

    class Execution:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            raise conflict if conflicting else error

    monkeypatch.setattr(calculation, "SprkkrExecution", Execution)
    worker = calculation._SprkkrRunWorker(object(), RunCancellation())
    seen, errors, ended, rejected = [], [], [], []
    worker.conflict.connect(seen.append)
    worker.error.connect(errors.append)
    worker.cancelled.connect(lambda: ended.append(True))
    worker.submissionRejected.connect(rejected.append)
    worker.run()

    assert seen == ([conflict] if conflicting else [])
    assert errors == ([] if conflicting else [str(error)])
    assert ended == ([True] if conflicting else [])
    assert not rejected


def test_refresh_and_delete_only_selected_conflicts(monkeypatch, tmp_path):
    manager, conflict = _conflict(tmp_path)
    window, dialog = _window(tmp_path, manager, conflict)
    original = conflict.conflicts[0]
    assert dialog.details.topLevelItemCount() == 1
    item = dialog.details.topLevelItem(0)
    assert "Fe_SCF_0" in item.text(0)
    assert original.id in item.toolTip(0)
    assert str(tmp_path / "same.out") in item.child(0).text(0)
    assert "writes" in item.child(0).text(1)
    assert not dialog.calculate_button.isEnabled() and not dialog.delete_button.isEnabled()
    assert dialog.cancel_button.isDefault()

    added = manager.store.save(replace(RunRecord.new(
        directory=tmp_path, files=original.files,
        metadata={"ase2sprkkr": {"dataset": "Other", "task": "SCF"}},
    ), state=RunState.RUNNING, file_state=RunFileState.WAITING))
    dialog.refresh_button.click()
    assert {record.id for record in dialog._conflict.conflicts} == {original.id, added.id}
    assert not dialog.calculate_button.isEnabled() and not window._background_operations
    first, second = (r.id for r in dialog._conflict.conflicts)
    _select(dialog, 0)
    assert dialog.delete_button.isEnabled()
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: QMessageBox.StandardButton.Cancel)
    dialog.delete_button.click()
    assert manager.store.get(first).state == RunState.RUNNING
    assert len(dialog._conflict.conflicts) == 2
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: QMessageBox.StandardButton.Yes)
    dialog.delete_button.click()

    with pytest.raises(FileNotFoundError):
        manager.store.get(first)
    assert manager.store.get(second).state == RunState.RUNNING
    assert dialog.details.topLevelItemCount() == 1
    assert not dialog.calculate_button.isEnabled()
    assert dialog.result() == QDialog.DialogCode.Rejected

    _select(dialog)
    dialog.delete_button.click()
    assert not dialog._conflict.conflicts
    assert dialog.calculate_button.isEnabled()
    assert dialog.result() == QDialog.DialogCode.Rejected


@pytest.mark.parametrize("outcome", ["failed", "confirmed", "pending"])
def test_backend_stop_only_enables_calculation_when_confirmed(monkeypatch, tmp_path, outcome):
    manager, conflict = _conflict(tmp_path)
    _window_obj, dialog = _window(tmp_path, manager, conflict)
    original = conflict.conflicts[0]

    def cancel(record):
        assert record.id == original.id
        if outcome == "failed":
            raise NotImplementedError("No verified PID")
        if outcome == "confirmed":
            now = datetime.now(timezone.utc).isoformat()
            return manager.store._update(record, lambda current: replace(
                current, state=RunState.CANCELLED, file_state=RunFileState.DONE,
                updated_at=now, finished_at=now,
            ))
        return manager.store.get(record.id)

    monkeypatch.setattr(manager, "cancel", cancel)
    requests = []
    dialog.actionRequested.connect(requests.append)
    _select(dialog)
    dialog.stop_button.click()
    assert requests == [("stop", (original,))]

    assert dialog.result() == QDialog.DialogCode.Rejected
    if outcome == "confirmed":
        assert manager.store.get(original.id).state == RunState.CANCELLED
        assert dialog.calculate_button.isEnabled()
        dialog.calculate_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted
    else:
        assert manager.store.get(original.id).state == RunState.RUNNING
        assert dialog.details.topLevelItemCount() == 1
        assert not dialog.calculate_button.isEnabled()
        if outcome == "failed":
            assert "No verified PID" in dialog.details.topLevelItem(0).child(0).text(1)
            assert dialog.delete_button.isEnabled()


@pytest.mark.parametrize("backend_error", [False, True])
def test_conflict_recheck_failure_releases_dialog_and_prevents_calculate(monkeypatch, tmp_path, backend_error):
    manager, conflict = _conflict(tmp_path)
    window, dialog = _window(tmp_path, manager, conflict)
    dialog.set_conflicts(DuplicateSubmissionError(conflict.record, ()))
    assert dialog.calculate_button.isEnabled()

    def fail(*args, **kwargs):
        if backend_error:
            raise OSError("history unavailable")
        raise RuntimeError("unexpected worker failure")

    if backend_error:
        monkeypatch.setattr(manager.store, "active_records", fail)
    else:
        monkeypatch.setattr(window, "_resolve_conflict_action", fail)
    dialog.refresh_button.click()
    assert ("history unavailable" if backend_error else "unexpected worker failure") in dialog.status_label.text()
    assert dialog.cancel_button.isEnabled()
    assert not dialog.calculate_button.isEnabled()
    assert not window._background_operations
    assert window.request_shutdown() == ()
    window._conflict_dialog = None
    window.close()


@pytest.mark.parametrize("decision", ["cancel", "calculate", "shutdown"])
def test_conflict_dialog_returns_to_setup_or_retries_only_on_explicit_action(monkeypatch, tmp_path, decision):
    _manager, conflict = _conflict(tmp_path)
    window = calculation.SprkkrRunWindow(_request(tmp_path))
    actions = []
    monkeypatch.setattr(window, "_return_to_setup", lambda: actions.append("setup"))
    monkeypatch.setattr(window, "_retry_after_conflict", lambda: actions.append("retry"))

    def resolve(dialog):
        assert not dialog.calculate_button.isEnabled()
        if decision == "calculate":
            dialog.set_conflicts(DuplicateSubmissionError(conflict.record, ()))
            dialog.calculate_button.click()
        elif decision == "cancel":
            dialog.cancel_button.click()
        else:
            assert not window.shutdown_blocked
            assert window.request_shutdown() == ()
            assert dialog.result() == QDialog.DialogCode.Rejected
        return dialog.result()

    monkeypatch.setattr(SubmissionConflictDialog, "exec", resolve)
    window._on_conflict(conflict)
    assert actions == {"cancel": ["setup"], "calculate": ["retry"], "shutdown": []}[decision]
    window.close()


@pytest.mark.parametrize("same_id", [False, True])
def test_foreign_store_conflicts_select_independently(tmp_path, monkeypatch, same_id):
    from kkrunner import MemoryRunStore
    disk, original = _conflict(tmp_path)
    old = original.conflicts[0]
    memory = RunManager(MemoryRunStore(), conflict_stores=(disk.store,))
    disk.conflict_stores = (memory.store,)
    other = memory.store.save(replace(RunRecord.new(directory=tmp_path, files=old.files, run_id=old.id if same_id else None),
                                     state=RunState.RUNNING, file_state=RunFileState.WAITING))
    window, dialog = _window(tmp_path, disk, DuplicateSubmissionError(original.record, disk.conflicts(original.record, all_details=True)))
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: QMessageBox.StandardButton.Yes)
    _select(dialog, next(i for i, record in enumerate(dialog._conflict.conflicts) if record.store is memory.store))
    dialog.delete_button.click()
    assert disk.store.get(old.id).state == RunState.RUNNING
    with pytest.raises(FileNotFoundError):
        memory.store.get(other.id)
    assert dialog.details.topLevelItemCount() == 1


def test_submission_thread_end_cannot_destroy_open_conflict_dialog(monkeypatch, tmp_path):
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
        dialog.set_operation(("refresh", ()))
        window._on_conflict_action_finished((conflict, {}), None)
        assert dialog.cancel_button.isEnabled()
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(SubmissionConflictDialog, "exec", resolve)
    window._on_conflict(conflict)

    assert not restarted
    assert not window.isVisible()
    assert not window.shutdown_blocked


def test_shutdown_waits_for_current_conflict_action_and_closes_dialog(monkeypatch, tmp_path):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QWidget
    from ase2sprkkr_gui.main import GuiApplication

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


def test_force_forget_supersedes_pending_refresh(monkeypatch, tmp_path):
    manager, conflict = _conflict(tmp_path)
    window, dialog = _window(tmp_path, manager, conflict)
    pending = []
    original = window._resolve_conflict_action

    class DeferredRefresh:
        def __init__(self, *, target, name, **kwargs):
            self.target, self.name = target, name

        def start(self):
            if "/refresh/" in self.name:
                pending.append(self.target)
            else:
                self.target()

    window._background_thread_factory = DeferredRefresh
    monkeypatch.setattr(window, "_resolve_conflict_action",
                        lambda action, *args: (conflict, {}) if action == "refresh" else original(action, *args))
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.StandardButton.Yes)
    _select(dialog)
    dialog.refresh_button.click()
    assert pending and dialog.delete_button.isEnabled()
    with manager.store.observation_lock(conflict.conflicts[0]):
        dialog.delete_button.click()
        assert dialog.calculate_button.isEnabled()
    pending.pop()()
    assert dialog.calculate_button.isEnabled() and not window._background_operations


def test_corrupt_history_uses_same_conflict_action(monkeypatch, tmp_path):
    manager, conflict = _conflict(tmp_path)
    path = manager.store._path(conflict.conflicts[0])
    path.write_text("invalid history")
    conflict = DuplicateSubmissionError(conflict.record, manager.conflicts(conflict.record, all_details=True))
    window, dialog = _window(tmp_path, manager, conflict)
    _select(dialog)
    assert not dialog.stop_button.isEnabled()
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.StandardButton.Yes)
    dialog.delete_button.click()
    assert not path.exists()
    assert dialog.calculate_button.isEnabled()
