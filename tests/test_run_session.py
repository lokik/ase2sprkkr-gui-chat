"""Normal-exit snapshots contain no project history and are consumed once."""
from dataclasses import replace
import json

import pytest

from kkrunner import MemoryRunStore, RunFileState, RunManager, RunState
from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles
from kkrunner.runs import RunRecord

from ase2sprkkr_gui.gui.application.run_session import (
    WindowReference, output_reference, save_session, take_session,
)


def test_session_restores_record_owner_and_consumes_snapshot(tmp_path):
    path = tmp_path / "runstore.json"
    old = MemoryRunStore()
    manager = RunManager(old)
    def running(detached):
        item = RunRecord.new(directory=tmp_path, detached=detached)
        return manager.store.save(replace(item, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                                          execution=item.execution.submitted("native-" + item.id)))

    record, hidden, attached = running(True), running(True), running(False)
    old.save(RunRecord.new(directory=tmp_path, detached=True))
    out = tmp_path / "out"
    out.write_text("original")
    version = FileVersion.capture(out, strict=True)
    captured = replace(record, files=FileManifest(outputs=OutputFiles(
        declarations=None, members=(FileEntry(out, version=version),), stdout_index=0,
        captured_at=record.updated_at,
    )))
    output_ref = output_reference(captured)
    assert output_ref == WindowReference.output(out, version)
    refs = (WindowReference("memory", record.id), WindowReference("persistent", "project-42"), output_ref)
    save_session(path, old.runs(), refs)
    snapshot = json.loads(path.read_text())
    snapshot["runs"].append({"invalid": True})
    path.write_text(json.dumps(snapshot))
    out.write_text("overwritten")
    assert output_reference(captured) is None
    assert output_reference(replace(captured, files=FileManifest.from_declarations(output_file=out))) is None
    new = MemoryRunStore()
    restored = take_session(path, new)
    assert restored == refs
    assert not restored[-1].version.is_current(restored[-1].value)
    assert new.get(record.id) == record
    assert new.get(record.id).store is new
    assert {item.id for item in new.runs()} == {record.id, hidden.id}
    assert take_session(path, MemoryRunStore()) == ()
    assert not path.exists()

    # A later clean exit retains independent runs even without open monitors.
    save_session(path, new.runs(), ())
    again = MemoryRunStore()
    assert take_session(path, again) == ()
    assert {item.id for item in again.runs()} == {record.id, hidden.id}
    assert all(item.store is again for item in again.runs())


@pytest.mark.parametrize("finalizing", [False, True])
def test_startup_only_reopens_visible_independent_run_windows(tmp_path, finalizing):
    from types import SimpleNamespace
    from ase2sprkkr_gui.main import GuiApplication

    path = tmp_path / "session.json"
    old = RunManager(MemoryRunStore())

    def running(state, file_state):
        record = RunRecord.new(directory=tmp_path, detached=True)
        return old.store.save(replace(record, state=state, file_state=file_state,
                                       execution=record.execution.submitted("native-" + record.id),
                                       return_code=0 if state.is_terminal else None))

    visible = running(RunState.FINISHED if finalizing else RunState.RUNNING,
                      RunFileState.FINALIZING if finalizing else RunFileState.WAITING)
    hidden = running(RunState.RUNNING, RunFileState.WAITING)
    GuiApplication._save_run_session(SimpleNamespace(
        session_store=old.store, _run_session_path=path,
        persistent_jobs_controller=SimpleNamespace(visible_window_ids=lambda: ("session/" + visible.id,)),
        persistent_jobs=SimpleNamespace(record=lambda key: visible),
    ))
    opened = []
    recovered = []
    restored = MemoryRunStore()
    gui = SimpleNamespace(
        create_workflow_window=lambda: None,
        _run_session_path=path,
        session_store=restored,
        persistent_jobs=SimpleNamespace(reload=lambda: None),
        persistent_jobs_controller=SimpleNamespace(
            restore_window=lambda job_id, _parent: opened.append(job_id),
            recover_incomplete=lambda: recovered.extend(restored.runs()),
        ),
    )
    GuiApplication.restore_result_windows(gui)
    assert opened == ["session/" + visible.id]
    assert {record.id for record in recovered} == {visible.id, hidden.id}
    assert restored.get(visible.id) == visible
    assert not path.exists()
