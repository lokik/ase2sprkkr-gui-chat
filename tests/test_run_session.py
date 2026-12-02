"""Normal-exit snapshots contain no project history and are consumed once."""
from dataclasses import replace

from kkrunner import MemoryRunStore, RunFileState, RunManager, RunState
from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles
from kkrunner.runs import RunRecord

from ase2sprkkr_gui.gui.application.run_session import (
    WindowReference, save_session, take_session,
)


def test_session_restores_record_owner_and_consumes_snapshot(tmp_path):
    path = tmp_path / "runstore.json"
    old = MemoryRunStore()
    manager = RunManager(old)
    record = RunRecord.new(directory=tmp_path, detached=True)
    record = manager.store.save(replace(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                                        execution=record.execution.submitted("native-42")))
    refs = (WindowReference("memory", record.id), WindowReference("persistent", "project-42"))
    save_session(path, (record,), refs)
    new = MemoryRunStore()
    assert take_session(path, new) == refs
    assert new.get(record.id) == record
    assert new.get(record.id).store is new
    assert take_session(path, MemoryRunStore()) == ()
    assert not path.exists()


def test_session_output_reference_retains_original_version(tmp_path):
    path = tmp_path / "session.json"
    out = tmp_path / "out"
    out.write_text("original")
    ref = WindowReference.output(out, FileVersion.capture(out, require_digest=True))
    save_session(path, (), (ref,))
    out.write_text("overwritten")
    restored, = take_session(path, MemoryRunStore())
    assert restored == ref
    assert not restored.version.is_current(restored.value)


def test_invalid_session_entry_does_not_prevent_other_windows(tmp_path):
    import json
    path = tmp_path / "runstore.json"
    path.write_text(json.dumps({"version": 2, "runs": [{"invalid": True}],
                                "windows": [{"kind": "persistent", "value": "ok"}]}))
    assert take_session(path, MemoryRunStore()) == (WindowReference("persistent", "ok"),)


def test_hidden_independent_runs_roundtrip_without_windows(tmp_path):
    path = tmp_path / "session.json"
    old = MemoryRunStore()
    manager = RunManager(old)

    def running(detached):
        record = RunRecord.new(directory=tmp_path, detached=detached)
        return manager.store.save(replace(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                                           execution=record.execution.submitted("native-" + record.id)))

    independent, attached = running(True), running(False)
    unaccepted = RunRecord.new(directory=tmp_path, detached=True)
    old.save(unaccepted)
    save_session(path, old.runs(), ())
    restored = MemoryRunStore()
    assert take_session(path, restored) == ()
    assert restored.runs() == (independent,)
    # A later clean exit still retains the hidden run even without a monitor.
    save_session(path, restored.runs(), ())
    again = MemoryRunStore()
    assert take_session(path, again) == ()
    assert again.get(independent.id).store is again
    assert len(again.runs()) == 1


def test_startup_only_reopens_visible_independent_run_windows(tmp_path):
    from types import SimpleNamespace
    from ase2sprkkr_gui.main import GuiApplication

    path = tmp_path / "session.json"
    old = RunManager(MemoryRunStore())

    def running():
        record = RunRecord.new(directory=tmp_path, detached=True)
        return old.store.save(replace(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                                       execution=record.execution.submitted("native-" + record.id)))

    visible, hidden = running(), running()
    save_session(path, old.store.runs(), (WindowReference("memory", visible.id),))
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
    assert not path.exists()


def test_save_visible_monitor_while_terminal_execution_still_collects_files(tmp_path):
    from types import SimpleNamespace
    from ase2sprkkr_gui.main import GuiApplication
    from ase2sprkkr_gui.gui.application.persistent_jobs import job_id_for_record

    path = tmp_path / "session.json"
    store = MemoryRunStore()
    manager = RunManager(store)
    output = tmp_path / "run.out"
    # The native computation ended, but OUT has not been collected.
    record = RunRecord.new(
        directory=tmp_path, detached=True,
        files=FileManifest.from_declarations(output_file=output),
    )
    record = store.save(replace(
        record, state=RunState.FINISHED, file_state=RunFileState.COLLECTING,
        execution=record.execution.submitted("native-42"), return_code=0,
    ))
    gui = SimpleNamespace(
        session_store=store,
        _run_session_path=path,
        _result_windows={},
        persistent_jobs_controller=SimpleNamespace(
            visible_run_ids=lambda: (job_id_for_record(record),),
        ),
        persistent_jobs=SimpleNamespace(record=lambda job_id: record),
    )

    GuiApplication._save_run_session(gui)
    restored = MemoryRunStore()
    assert take_session(path, restored) == (WindowReference("memory", record.id),)
    assert restored.get(record.id) == record
    assert restored.get(record.id).file_state == RunFileState.COLLECTING


def test_output_reference_uses_only_current_captured_stdout(tmp_path):
    from ase2sprkkr_gui.gui.application.run_session import output_reference

    output = tmp_path / "run.out"
    output.write_text("original")
    version = FileVersion.capture(output, require_digest=True)
    manager = RunManager(MemoryRunStore())
    record = RunRecord.new(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(declarations=None, members=(FileEntry(output, version=version),), stdout_index=0,
            captured_at="2026-11-30T00:00:00+00:00")),
    )
    assert output_reference(record) == WindowReference.output(output, version)
    output.write_text("different output")
    assert output_reference(record) is None
    assert output_reference(replace(record, files=FileManifest.from_declarations(output_file=output))) is None
