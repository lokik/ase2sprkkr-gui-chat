"""Normal-exit snapshots contain no project history and are consumed once."""
from dataclasses import replace
import json
from types import SimpleNamespace

from ase2sprkkr_gui.main import GuiApplication

from kkrunner import MemoryRunStore, RunFileState, RunManager, RunState
from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles
from kkrunner.runs import RunRecord

from ase2sprkkr_gui.gui.application.run_session import (
    WindowReference, output_reference, save_session, take_session,
)


def _submitted(store, directory, *, detached=True, state=RunState.RUNNING, file_state=RunFileState.WAITING):
    record = RunRecord.new(directory=directory, detached=detached)
    return store.save(replace(record, state=state, file_state=file_state,
                              execution=record.execution.submitted("native-" + record.id),
                              return_code=0 if state.is_terminal else None))


def test_session_restores_record_owner_and_consumes_snapshot(tmp_path):
    path = tmp_path / "runstore.json"
    manager = RunManager(MemoryRunStore())
    old = manager.store
    record, hidden, attached = (_submitted(old, tmp_path, detached=detached)
                                for detached in (True, True, False))
    finalizing = _submitted(old, tmp_path, state=RunState.FINISHED, file_state=RunFileState.FINALIZING)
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
    keys = ("session/" + record.id, "session/" + finalizing.id, "project-42", 1)
    GuiApplication._save_run_session(SimpleNamespace(
        session_store=old, _run_session_path=path,
        persistent_jobs_controller=SimpleNamespace(visible_window_ids=lambda: keys),
        persistent_jobs=SimpleNamespace(record=lambda key: old.get(key.split("/", 1)[1])),
        controller=SimpleNamespace(result_store=SimpleNamespace(result=lambda _id:
            SimpleNamespace(persistent_ref=None, output_version=version, output_path=out))),
    ))
    refs = (WindowReference("memory", record.id), WindowReference("memory", finalizing.id),
            WindowReference("persistent", "project-42"), output_ref)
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
    expected = {record.id, hidden.id, finalizing.id}
    assert {item.id for item in new.runs()} == expected
    assert new.get(finalizing.id) == finalizing
    assert take_session(path, MemoryRunStore()) == ()
    assert not path.exists()

    # Restore the same snapshot through the application's startup path.
    save_session(path, new.runs(), refs)
    opened, recovered = [], []
    restored = MemoryRunStore()
    gui = SimpleNamespace(
        create_workflow_window=lambda: None, _run_session_path=path, session_store=restored,
        persistent_jobs=SimpleNamespace(reload=lambda: None),
        persistent_jobs_controller=SimpleNamespace(
            restore_window=lambda job_id, _parent: opened.append(job_id),
            recover_incomplete=lambda: recovered.extend(restored.runs()),
        ),
    )
    GuiApplication.restore_result_windows(gui)
    assert opened == list(keys[:3])
    assert {item.id for item in recovered} == expected
    assert not path.exists()

    # A later clean exit retains independent runs even without open monitors.
    save_session(path, new.runs(), ())
    again = MemoryRunStore()
    assert take_session(path, again) == ()
    assert {item.id for item in again.runs()} == expected
    assert all(item.store is again for item in again.runs())
