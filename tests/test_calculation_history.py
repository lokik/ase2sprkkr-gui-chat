"""Qt tests for reusable persistent calculation-job browsing."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJob
from ase2sprkkr_gui.gui.controllers.persistent_jobs import PersistentJobsController
from ase2sprkkr_gui.gui.dialogs.calculation_history import CalculationHistoryDialog


def _local_timestamp(value: str) -> str:
    return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _job(
    job_id: str,
    *,
    state: str,
    task: str,
    dataset: str,
    created_at: str,
    finished_at: str | None = None,
    target: str = "SSH · cluster",
    attachable: bool | None = None,
    result_files_state: str | None = None,
) -> PersistentJob:
    if attachable is None:
        attachable = state not in {"finished", "failed", "cancelled"}
    if result_files_state is None and state == "finished":
        result_files_state = "current"
    return PersistentJob(
        id=job_id,
        state=state,
        file_state="done" if state in {"finished", "failed", "cancelled"} else "waiting",
        created_at=created_at,
        updated_at=created_at,
        finished_at=finished_at,
        task=task,
        directory=f"/tmp/{job_id}",
        dataset=dataset,
        target=target,
        return_code=0 if state == "finished" else None,
        message=None,
        result_files_state=result_files_state,
        attachable=attachable,
    )


from gui_test_support import JobSource


class _Source(JobSource):
    def __init__(self, jobs):
        super().__init__(jobs)
        self.loaded = []
        self.attach_calls = []

    def attach(self, job_id, **kwargs):
        self.attach_calls.append(job_id)
        return object()

    def load_result(self, job_id):
        self.loaded.append(job_id)
        return type("Result", (), {"output_values": {}})()


def _dialog(source):
    return CalculationHistoryDialog(PersistentJobsController(source))


def _view(dialog):
    return dialog.jobs


def test_history_groups_jobs_and_shows_selected_metadata():
    application = QApplication.instance() or QApplication([])
    source = _Source(())
    dialog = _dialog(source)
    view = _view(dialog)
    assert not view.backend_notice.isHidden()
    assert view.backend_notice.text() == "No persistent calculation jobs have been recorded yet."
    assert view.tree.topLevelItemCount() == 0
    running = _job("newer-running", state="running", task="SCF", dataset="Fe-SCF",
                   created_at="2026-10-13T08:00:00+00:00")
    older = _job("older-dos", state="finished", task="DOS", dataset="Fe-DOS",
                 created_at="2026-10-12T08:00:00+00:00", finished_at="2026-10-12T08:45:00+00:00")
    source._jobs = {job.id: job for job in (running, older)}
    for listener in tuple(source.listeners):
        listener((running.id, older.id))
    application.processEvents()

    assert dialog.windowTitle() == "Calculation Jobs"
    # Grouping is controlled by clicking the tree's column headers, not by
    # the removed group-by combobox.
    header = view.tree.header()
    assert header.sectionsClickable()
    assert [view.tree.headerItem().text(i) for i in range(view.tree.columnCount())] == [
        "Job", "Status", "Started", "Finished", "Task", "Target", "Profile",
    ]
    assert "(current grouping)" in view.tree.headerItem().toolTip(2)
    assert view.tree.headerItem().text(2) == "Started"
    assert view.tree.headerItem().text(3) == "Finished"
    assert view.tree.topLevelItem(0).text(0) == "2026-10-13"
    assert view.detail_title.text() == "Fe-SCF"
    assert view.status_value.text() == "Running"
    assert view.started_value.text() == _local_timestamp("2026-10-13T08:00:00+00:00")
    assert view.finished_value.text() == "—"
    assert view.result_files_value.text() == "—"
    assert view.result_widget._history_button is None
    assert not view.monitor_button.isHidden()
    assert view.load_result_button.isHidden()

    header.sectionClicked.emit(3)  # Finished
    assert "(current grouping)" in view.tree.headerItem().toolTip(3)
    assert view.tree.topLevelItem(0).text(0) == "Not finished"
    assert view.tree.topLevelItem(1).text(0) == "2026-10-12"
    header.sectionClicked.emit(4)  # Task
    assert view.tree.topLevelItem(0).text(0) == "SCF"
    source.publish(replace(source.job("newer-running"), attachable=False))
    application.processEvents()
    assert not view.monitor_button.isHidden()
    assert not view.monitor_button.isEnabled()
    assert view.monitor_button.toolTip() == "Reattachment is not available for this calculation."
    finished = replace(running, state="finished", file_state="done", return_code=0,
                       finished_at="2026-10-13T08:45:00+00:00", attachable=False,
                       result_files_state="current")
    source.publish(finished)
    application.processEvents()

    assert view.all_jobs == (finished, older)
    timestamp = _local_timestamp(finished.finished_at)
    assert view.finished_value.text() == timestamp
    assert view.tree.currentItem().text(3) == timestamp
    assert view.result_files_value.text() == "Current (stored, not checked)"
    assert view.monitor_button.isHidden()
    assert not view.load_result_button.isHidden()
    view.load_result_button.click()
    assert source.loaded == [finished.id]

    # Warning changes must be delivered even without a changed job.
    source.history_warning = "Unreadable run record"
    for listener in source.listeners:
        listener(())
    application.processEvents()
    assert view.backend_notice.text() == source.history_warning
    source.history_warning = None
    for listener in source.listeners:
        listener(())
    application.processEvents()
    assert view.backend_notice.isHidden()
    assert not source.attach_calls
    dialog.close()
