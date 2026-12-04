"""Unsupported execution stays visible; corrupt history is reported and skipped."""

import json
from dataclasses import replace

import pytest
from kkrunner import RunFileState, RunManager, RunState, RunStore
from kkrunner.execution import FailurePhase
from kkrunner.runs import RunRecord

@pytest.mark.parametrize("component, state", [
    (component, state)
    for component in ("backend", "transport")
    for state in (RunState.NEW, RunState.RUNNING, RunState.SUBMITTING)
] + [("both", RunState.RUNNING)])
def test_gui_distinguishes_unsupported_execution_from_corrupt_history(tmp_path, caplog, component, state, make_job_source):
    store = RunStore(tmp_path / "history")
    manager = RunManager(store)
    day = RunRecord.new(directory=tmp_path).id.split("-", 1)[0]
    good, obsolete = day + "-good", day + "-obsolete"
    for run_id in (good, obsolete):
        record = RunRecord.new(
            directory=tmp_path / run_id,
            run_id=run_id,
            metadata={"ase2sprkkr": {"task": "SCF"}},
        )
        if run_id == obsolete:
            record = replace(record, state=state,
                             file_state=RunFileState.PREPROCESSING if state == RunState.NEW else RunFileState.WAITING)
            if component == "both":
                record = replace(record, execution=replace(record.execution, backend_id="saved-id"))
        store.save(record)

    path = store._path(store.get(obsolete))
    data = json.loads(path.read_text())
    if component in ("backend", "both"):
        data["execution"]["backend"]["name"] = "process"
    if component in ("transport", "both"):
        data["execution"]["transport"] = {"kind": "legacy", "host": "cluster"}
    path.write_text(json.dumps(data))
    unchanged = path.read_bytes()

    source = make_job_source(manager)
    assert sorted(job.id for job in source.jobs()) == [good, obsolete]
    job = source.job_changed(obsolete)
    assert job is not None
    assert job.state == state.value
    assert "unavailable" in job.target
    assert not job.attachable
    assert not job.cancelable
    assert "unavailable" in job.reattach_unavailable_reason
    assert "unavailable" in job.cancel_unavailable_reason

    assert sorted(job.id for job in source.reload()) == [good, obsolete]
    assert path.read_bytes() == unchanged
    assert sorted(job.id for job in source.refresh()) == [good, obsolete]
    assert source.history_warning is None
    assert "Skipping unreadable persistent run" not in caplog.text
    if state == RunState.NEW:
        # Interrupted preprocessing is settled even without a usable execution target.
        recovered = store.get(obsolete)
        assert recovered.state == RunState.NEW
        assert recovered.file_state == RunFileState.FAILED
        assert recovered.file_failure_phase == FailurePhase.FILES
        assert "interrupted" in recovered.file_message
        assert not recovered.execution.available
        saved = json.loads(store._path(recovered).read_text())
        assert saved["execution"] == data["execution"]
    else:
        assert path.read_bytes() == unchanged

    if component != "both":
        return

    # Unsupported execution is not corruption. Only an invalid native record
    # must disappear from the history, and repairing it restores the same row.
    original_state = data["state"]
    data["state"] = "invalid-state"
    path.write_text(json.dumps(data))
    unchanged = path.read_bytes()
    assert [job.id for job in source.reload()] == [good]
    assert "1 stored run record" in source.history_warning
    assert "not a valid RunState" in caplog.text and str(path) in caplog.text
    assert source.job_changed(obsolete) is None
    assert source.history_warning
    assert [job.id for job in source.refresh()] == [good]
    assert path.read_bytes() == unchanged
    data["state"] = original_state
    path.write_text(json.dumps(data))
    assert sorted(job.id for job in source.reload()) == [good, obsolete]
    assert source.history_warning is None


@pytest.mark.parametrize("old_contents", ['{"old-result": "project-id"}', '{invalid json'])
def test_unreadable_import_history_can_be_explicitly_discarded(
    tmp_path, make_job_source, caplog, old_contents, monkeypatch,
):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QMessageBox
    from kkrunner.projects import ProjectRepository
    from ase2sprkkr_gui.main import _offer_discard_import_history
    from ase2sprkkr_gui.gui.application.imported_project_results import (
        assignment_path, discard_unreadable_assignments,
    )

    projects = ProjectRepository(tmp_path / "projects")
    path = assignment_path(projects)
    path.write_text(old_contents)
    store = RunStore(tmp_path / "history")
    record = RunRecord.new(directory=tmp_path, metadata={"ase2sprkkr": {"task": "SCF"}})
    store.save(record)
    source = make_job_source(RunManager(store), projects=projects)
    assert [job.id for job in source.jobs()] == [record.id]
    assert str(path) in source.history_warning
    assert str(path) in caplog.text
    assert path.read_text() == old_contents
    gui = SimpleNamespace(persistent_jobs=source, projects=projects)
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.No)
    _offer_discard_import_history(gui)
    source.reload_imports()
    assert path.read_text() == old_contents

    # A different GUI may have repaired the file while confirmation was open.
    path.write_text("{}")
    assert not discard_unreadable_assignments(projects)
    assert path.read_text() == "{}"
    path.write_text(old_contents)

    notifications = []
    source.subscribe(notifications.append)
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Yes)
    _offer_discard_import_history(gui)
    assert not path.exists()
    assert source.history_warning is None
    assert source.import_warning is None
    assert [job.id for job in source.jobs()] == [record.id]
    assert notifications == [()]
