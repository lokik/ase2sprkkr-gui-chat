"""Normal-exit snapshots contain no project history and are consumed once."""
from kkrunner import MemoryRunStore, RunManager, RunState
from kkrunner.files import FileManifest, FileVersion
from kkrunner.runs import RunRecord

from ase2sprkkr_gui.gui.application.run_session import (
    WindowReference, save_session, take_session,
)


def test_session_restores_record_owner_and_consumes_snapshot(tmp_path):
    path = tmp_path / "runstore.json"
    old = MemoryRunStore()
    manager = RunManager(old)
    def running(detached):
        item = manager.new_record(directory=tmp_path, detached=detached)
        return manager.transition(item, state=RunState.RUNNING,
                                  execution=item.execution.submitted("native-" + item.id))

    record, hidden, attached = running(True), running(True), running(False)
    old.save(manager.new_record(directory=tmp_path, detached=True))
    out = tmp_path / "out"
    out.write_text("original")
    output_ref = WindowReference.output(FileVersion.capture(out, require_digest=True))
    refs = (WindowReference("memory", record.id), WindowReference("persistent", "project-42"), output_ref)
    save_session(path, old.runs(), refs)
    out.write_text("overwritten")
    new = MemoryRunStore()
    restored = take_session(path, new)
    assert restored == refs
    assert not restored[-1].version.is_current()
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


def test_invalid_session_entry_does_not_prevent_other_windows(tmp_path):
    import json
    path = tmp_path / "runstore.json"
    path.write_text(json.dumps({"version": 1, "runs": [{"invalid": True}],
                                "windows": [{"kind": "persistent", "value": "ok"}]}))
    assert take_session(path, MemoryRunStore()) == (WindowReference("persistent", "ok"),)


def test_startup_only_reopens_visible_independent_run_windows(tmp_path):
    from types import SimpleNamespace
    from ase2sprkkr_gui.main import GuiApplication

    path = tmp_path / "session.json"
    old = RunManager(MemoryRunStore())

    def running():
        record = old.new_record(directory=tmp_path, detached=True)
        return old.transition(record, state=RunState.RUNNING,
                              execution=record.execution.submitted("native-" + record.id))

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
