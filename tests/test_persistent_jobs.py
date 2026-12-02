"""Persistent history adapters use current project-backed ASE2SPRKKR API."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import os
from types import SimpleNamespace
import pytest
from kkrunner.runs import RunFileState, RunState, FailurePhase, ExecutionMetadata, WorkingDirectory
from kkrunner.runs.records import CorruptRunRecord, RunRecord
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.backends import BackendConfig
from kkrunner.files import FileManifest, FileEntry, FileVersion, OutputFiles
import ase2sprkkr_gui.gui.application.persistent_jobs as module
from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJob, PersistentJobSource


def record(state=RunState.RUNNING, *, backend_id="pid-42", failure_phase=None, return_code=None,
           file_state=None, file_failure_phase=None):
    if file_state is None:
        file_state = RunFileState.DONE if state.is_terminal else RunFileState.WAITING
    return SimpleNamespace(
        id="run-1", key=(None, "run-1"), state=state, file_state=file_state, store=None, project_id=None,
        is_active=not file_state.is_terminal, file_failure_phase=file_failure_phase, file_message=None,
        created_at="2026-10-19T10:00:00+00:00",
        updated_at="2026-10-19T11:00:00+00:00", finished_at=None,
        metadata={"ase2sprkkr": {"task": "DOS", "dataset": "Fe-DOS"}},
        return_code=return_code,
        message=None, failure_phase=failure_phase,
        files=FileManifest(),
        execution=ExecutionMetadata(
            SshTarget(host="cluster"),
            WorkingDirectory("/tmp/calc", "/remote/calc"), backend_id=backend_id,
            backend=BackendConfig(name="psij", options={"executor_name": "slurm"}),
        ),
    )


class Store:
    def __init__(self, value):
        self.current = value
        self.calls = []
    def runs(self, *, on_error=None):
        return (self.current,)
    def get(self, run_id):
        self.calls.append(run_id)
        return self.current


def test_record_metadata_maps_canonical_backend_contract():
    job = PersistentJob.from_run_record(record())
    assert job.target == "SSH · cluster · PSI/J slurm"
    assert job.directory == "/tmp/calc"
    assert job.attachable
    assert not job.is_final
    item = record()
    item.metadata["ase2sprkkr"]["profile"] = "deleted-cluster"
    assert PersistentJob.from_run_record(item).profile == "deleted-cluster"
    item.metadata["ase2sprkkr"]["profile"] = None
    assert PersistentJob.from_run_record(item).profile is None
    item.metadata["ase2sprkkr"].pop("profile")
    assert PersistentJob.from_run_record(item).profile is None
    item.execution = replace(item.execution, backend=BackendConfig("kkrunner"))
    supervised = PersistentJob.from_run_record(item)
    assert supervised.target == "SSH · cluster · supervised"
    assert supervised.attachable and not supervised.is_final


def test_persistent_job_projects_validated_run_record(tmp_path):
    item = RunRecord(
        id="20261019-native-run",
        state=RunState.FINISHED,
        file_state=RunFileState.FAILED,
        created_at="2026-10-19T10:00:00+00:00",
        updated_at="2026-10-19T11:00:00+00:00",
        execution=ExecutionMetadata(
            SshTarget(host="cluster"),
            WorkingDirectory(str(tmp_path), "/remote/calc"),
            backend_id="42",
            backend=BackendConfig(name="psij", options={"executor_name": "slurm"}),
        ),
        files=FileManifest(),
        return_code=0,
        file_failure_phase=FailurePhase.DOWNLOAD,
        metadata={"ase2sprkkr": {"task": "DOS"}},
    )
    job = PersistentJob.from_run_record(item)
    assert job.state == "finished"
    assert job.file_state == "failed"
    assert job.result_files_state == "pending"
    assert job.file_failure_phase == "download"
    assert job.target == "SSH · cluster · PSI/J slurm"
    assert job.can_retry_download


@pytest.mark.parametrize("state", (RunState.FINISHED, RunState.FAILED, RunState.CANCELLED))
def test_terminal_runs_cannot_be_attached(state):
    job = PersistentJob.from_run_record(record(state))
    assert job.is_final
    assert not job.attachable
    assert not job.can_retry_postprocessing


def test_download_retry_is_explicit_and_independent_of_execution():
    job = PersistentJob.from_run_record(record(RunState.FINISHED, file_state=RunFileState.FAILED, file_failure_phase=FailurePhase.DOWNLOAD, return_code=0))
    assert job.can_retry_download
    assert not job.attachable
    failed = PersistentJob.from_run_record(record(RunState.FAILED, failure_phase=FailurePhase.EXECUTION, return_code=1))
    assert not failed.can_retry_download and not failed.can_retry_postprocessing
    ready = PersistentJob.from_run_record(record(RunState.CANCELLED, file_state=RunFileState.FAILED, file_failure_phase=FailurePhase.POSTPROCESSING, return_code=-15))
    assert ready.can_retry_postprocessing


def test_source_tracks_authoritative_changes(make_job_source, tmp_path, monkeypatch):
    def local_record(state, backend_id=None, file_state=RunFileState.WAITING):
        item = record(state, backend_id=backend_id, file_state=file_state)
        item.execution = ExecutionMetadata(LocalTarget(), WorkingDirectory("/tmp/calc"), backend_id,
                                           backend=BackendConfig("kkrunner"))
        return item

    initial = local_record(RunState.SUBMITTING)
    store = Store(initial)
    calls = []

    def refresh(**kwargs):
        calls.append(store.current.state)
        if store.current.state == RunState.SUBMITTING:
            store.current = local_record(RunState.RUNNING, "pid-42")

    def unexpected_recovery(*args, **kwargs):
        pytest.fail("Metadata source must not start or recover a native runner")

    manager = SimpleNamespace(store=store, refresh=refresh, recover_submitting=unexpected_recovery)
    monkeypatch.setattr(module, "attach_project_run", unexpected_recovery)
    source = make_job_source(manager)
    assert source.jobs()[0].state == "submitting"
    assert not source.jobs()[0].attachable
    source.reload()
    assert calls == []
    assert source.refresh()[0].attachable
    assert source.refresh()[0].state == "running"
    assert calls == [RunState.SUBMITTING, RunState.RUNNING]
    store.current = local_record(RunState.FINISHED, "pid-42", RunFileState.POSTPROCESSING)
    source.job_changed(initial.id)
    source.reload()
    assert source.refresh()[0].file_state == "postprocessing"
    assert calls == [RunState.SUBMITTING, RunState.RUNNING, RunState.FINISHED]
    store.calls.clear()
    updates = []
    source.subscribe(updates.append)
    store.current = record(RunState.FINISHED)
    source.job_changed(initial.id)
    assert updates == [(initial.id,)]
    assert store.calls == [initial.id]
    assert source.jobs()[0].state == "finished"

    other = record()
    other.id = "run-2"
    records, errors = [other], []

    def runs(*, on_error):
        for error in errors:
            on_error(error)
        return tuple(records)

    store.runs = runs
    source.reload()
    assert len(updates) == 2 and set(updates[-1]) == {initial.id, other.id}
    assert source.jobs()[0].id == other.id
    errors.append(CorruptRunRecord(tmp_path / "unreadable.json", "invalid"))
    source.reload()
    assert updates[-1] == () and source.history_warning
    source.reload()
    assert len(updates) == 3
    errors.clear()
    source.reload()
    assert updates[-1] == () and source.history_warning is None and len(updates) == 4


def test_attach_and_load_delegate_to_backend_api(monkeypatch, make_job_source):
    item = record(RunState.FINISHED)
    store = Store(item)
    calls = []
    runner = object()
    result = SimpleNamespace(run_record=item)
    manager = SimpleNamespace(
        store=store,
        attach=lambda *args, **kwargs: None,
        retrieve_result_files=lambda *_args: None,
    )
    monkeypatch.setattr(module, "attach_project_run", lambda _manager, ref, **kwargs: calls.append(("attach", ref)) or runner)
    monkeypatch.setattr(module, "load_project_result", lambda _manager, ref, **kwargs: calls.append(("load", kwargs)) or result)
    source = make_job_source(manager)
    assert source.attach(item.id) is runner
    assert source.load_result(item.id) is result
    assert calls == [("attach", item.id), ("load", {"allow_unparsed": True})]

def test_history_excludes_records_from_other_applications(make_job_source):
    foreign = record(RunState.FINISHED)
    foreign.metadata = {"other_application": {"task": "DOS"}}
    source = make_job_source(SimpleNamespace(store=Store(foreign)))
    assert source.jobs() == ()
    assert source.job_changed(foreign.id) is None


def test_explicit_postprocessing_retry_delegates_to_application(monkeypatch, make_job_source):
    item = record(RunState.CANCELLED, file_state=RunFileState.FAILED, file_failure_phase=FailurePhase.POSTPROCESSING, return_code=-15)
    store = Store(item)
    manager = SimpleNamespace(store=store, retry_postprocessing=lambda *_args: None)
    calls = []
    expected = object()

    def retry(received_manager, run_id):
        calls.append((received_manager, run_id))
        return expected

    monkeypatch.setattr(module, "retry_project_postprocessing", retry)
    source = make_job_source(manager)
    assert source.retry_postprocessing(item.id) is expected
    assert calls == [(manager, item.id)]
    assert store.calls == [item.id]

@pytest.mark.parametrize("backend", ["kkrunner", "direct"])
def test_unknown_ssh_run_explains_backend_reattachment_capability(backend):
    item = record(RunState.UNKNOWN)
    item.execution = replace(item.execution, backend=BackendConfig(backend))
    restored = PersistentJob.from_run_record(item)
    assert not restored.is_final
    if backend == "kkrunner":
        assert restored.attachable
        assert restored.reattach_unavailable_reason is None
    else:
        assert not restored.attachable
        assert "no saved output" in restored.reattach_unavailable_reason.lower()
        assert not restored.cancelable
        assert "verified PID" in restored.cancel_unavailable_reason


def test_submitting_run_explains_missing_backend_identity():
    restored = PersistentJob.from_run_record(
        record(RunState.SUBMITTING, backend_id=None)
    )
    assert not restored.attachable
    assert "Refresh statuses" in restored.reattach_unavailable_reason


def test_direct_run_with_saved_output_can_monitor_and_safely_cancel():
    item = record(RunState.UNKNOWN, backend_id="direct:42:137:00000000-0000-0000-0000-000000000000")
    item.execution = replace(item.execution, backend=BackendConfig("direct"))
    item.files = FileManifest(outputs=OutputFiles((FileEntry(
        local_path="/tmp/calc/stdout.txt", remote_path="/remote/calc/stdout.txt",
    ),), stdout_index=0))
    job = PersistentJob.from_run_record(item)
    assert job.attachable
    assert job.cancelable
    assert job.reattach_unavailable_reason is None


def test_source_cancel_and_forget_delegate_to_manager(make_job_source):
    item = record(RunState.UNKNOWN)
    store = Store(item)
    calls = []

    def forget(job_id, *, force=False):
        calls.append(("forget", job_id, force))
        store.current = None
        return item

    store.runs = lambda **kwargs: (() if store.current is None else (store.current,))

    def get(job_id):
        if store.current is None:
            raise FileNotFoundError(job_id)
        return store.current

    store.get = get
    manager = SimpleNamespace(
        store=store,
        cancel=lambda job_id: calls.append(("cancel", job_id)),
        forget=forget,
    )
    source = make_job_source(manager)
    assert source.cancel(item.id) is not None
    source.forget(item.id, force=True)
    assert source.job(item.id) is None
    assert calls == [("cancel", item.id), ("forget", item.id, True)]


def test_file_only_results_join_project_history_without_fake_run(tmp_path, monkeypatch, make_job_source):
    from kkrunner import RunManager
    from kkrunner.projects import ProjectRepository
    from ase2sprkkr_gui.gui.application.imported_project_results import assign, assignments, result_key, remove_reference

    projects = ProjectRepository(tmp_path / "projects")
    first = projects.create("First")
    second = projects.create("Second")
    output = tmp_path / "old::calculation.out"
    output.write_text("external calculation")
    finished = datetime(2025, 7, 18, 13, 42, 25, tzinfo=timezone.utc)
    os.utime(output, (finished.timestamp(), finished.timestamp()))
    from kkrunner.files.availability import capture_local_manifest
    from ase2sprkkr.outputs.task_result import TaskResult

    auxiliary, input_file = tmp_path / "curve.agr", tmp_path / "run.inp"
    auxiliary.write_text("original curve")
    input_file.write_text("original input")
    spec = FileManifest.from_declarations(
        directory=tmp_path, input_file=input_file, output_file=output, output_files=(auxiliary,))
    manifest = capture_local_manifest(spec)
    original = SimpleNamespace(files=manifest)
    assert assign(projects, [original], first.id) == 1

    manager = RunManager(projects.run_store)
    native = manager.store.save(RunRecord.new(directory=tmp_path, project_id=first.id,
                                             metadata={"ase2sprkkr": {"task": "DOS"}}))
    source = make_job_source(manager, projects=projects)
    imported = next(job for job in source.jobs() if job.imported_path is not None)
    assert imported.id.startswith("external:")
    assert imported.dataset == output.name
    assert imported.project_id == first.id
    assert imported.state == "imported"
    assert imported.finished_at == finished.isoformat()
    assert imported.created_at == finished.isoformat()
    assert imported.is_final
    assert imported.return_code is None
    assert not imported.attachable
    assert not imported.cancelable

    def parse(_cls, path, *, file_manifest, input_file):
        assert file_manifest == manifest
        result = TaskResult(None, None, tmp_path, output_file=path, input_file=input_file, task_name="DOS")
        result.file_manifest = file_manifest
        result._imported_manifest = True
        result.files.add_file("curve", auxiliary, "agr")
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    monkeypatch.setattr(module.ResultLoader, "load_file",
                        lambda *_: pytest.fail("Historical import must not rediscover files"))
    auxiliary.write_text("replacement curve")
    newer = SimpleNamespace(files=capture_local_manifest(spec))
    assign(projects, [newer, original], first.id)
    assert len(assignments(projects)) == 2
    assert assignments(projects)[result_key(original)][1] == manifest
    remove_reference(projects, result_key(newer))
    restored = source.load_result(imported.id)
    assert restored.file_manifest == manifest
    assert restored.files["curve"].actions() == ("open_unverified", "open_directory", "plot_unverified")
    from ase2sprkkr_gui.gui.controllers.persistent_jobs import PersistentJobsController
    assert PersistentJobsController._result_current(imported, restored)
    input_file.write_text("replacement input")
    assert not PersistentJobsController._result_current(imported, restored)
    output.write_text("changed calculation")
    from kkrunner.runs.processing import CapturedResultUnavailable
    with pytest.raises(CapturedResultUnavailable, match="historical output"):
        source.load_result(imported.id)

    changes = []
    source.subscribe(changes.append)
    monkeypatch.setattr(manager.store, "runs", lambda **kw: pytest.fail("Unrelated history scan"))
    source.reassign_runs(second.id, expected_project_ids=dict.fromkeys((native.id, imported.id), first.id))
    assert {job.project_id for job in source.jobs()} == {second.id}
    assert len(changes) == 1 and set(changes[0]) == {native.id, imported.id}
    with pytest.raises(ValueError, match="Project assignment changed"):
        source.reassign_runs(first.id, expected_project_ids={native.id: second.id, imported.id: first.id})
    assert source.job(native.id).project_id == first.id
    assert source.job(imported.id).project_id == second.id

    source.forget(imported.id)
    assert source.job(imported.id) is None and output.exists()
    assign(projects, [SimpleNamespace(files=capture_local_manifest(
        FileManifest.from_declarations(directory=tmp_path, output_file=output)))], first.id)
    output.unlink()
    source.reload_imports()
    missing = source.job(changes[-1][0])
    assert len(source.jobs()) == 2 and missing.imported_path == str(output)
    assert missing.result_files_state == "missing" and missing.is_final
    source.forget(missing.id)
    assert source.jobs() == (source.job(native.id),)


def test_one_source_routes_equal_run_ids_to_their_own_store(tmp_path, monkeypatch, make_job_source):
    from kkrunner import MemoryRunStore, RunManager, RunStore
    disk = RunManager(RunStore(tmp_path / "history"))
    session = RunManager(MemoryRunStore())
    same = RunRecord.new(directory=tmp_path).id
    for manager in (disk, session):
        manager.store.save(RunRecord.new(
            run_id=same, directory=tmp_path, metadata={"ase2sprkkr": {"task": "DOS"}},
        ))
    source = make_job_source(disk, session_manager=session)
    assert {job.id for job in source.jobs()} == {same, f"session/{same}"}
    changes = []
    source.subscribe(changes.append)
    record = session.store.get(same)
    record = session.store._update(record, lambda current: replace(current, state=RunState.RUNNING,
                                    updated_at=datetime.now(timezone.utc).isoformat()))
    assert source.job_changed(record).id == f"session/{same}"
    assert changes == [(f"session/{same}",)]
    assert source.job(same).state == "new"
    calls = []
    monkeypatch.setattr(module, "attach_project_run",
                        lambda manager, run_id, **kwargs: calls.append((manager, run_id)))
    source.attach(f"session/{same}")
    source.attach(same)
    assert calls == [(session, same), (disk, same)]
    source.forget(f"session/{same}", force=True)
    assert source.job(f"session/{same}") is None
    assert source.job(same) is not None
    assert disk.store.get(same).state == RunState.NEW


def test_reload_cannot_overwrite_concurrent_record_notification(tmp_path, monkeypatch, make_job_source):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from kkrunner import RunManager, RunStore

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    initial = manager.store.save(replace(RunRecord.new(
        directory=tmp_path, metadata={"ase2sprkkr": {"task": "DOS"}},
    ), state=RunState.RUNNING))
    source = make_job_source(manager)
    entered, release, notified, reading = Event(), Event(), Event(), Event()
    original = store.runs
    original_get = store.get

    def read(run_id):
        reading.set()
        return original_get(run_id)

    def paused_snapshot(**kwargs):
        snapshot = original(**kwargs)
        entered.set()
        assert release.wait(5)
        return snapshot

    def notify():
        notified.set()
        source.job_changed(initial.id)

    monkeypatch.setattr(store, "runs", paused_snapshot)
    with ThreadPoolExecutor(max_workers=2) as pool:
        reload_future = pool.submit(source.reload)
        try:
            assert entered.wait(5)
            manager.store._update(initial, lambda current: replace(current, state=RunState.FAILED,
                                 updated_at=datetime.now(timezone.utc).isoformat()))
            monkeypatch.setattr(store, "get", read)
            notify_future = pool.submit(notify)
            assert notified.wait(5)
            assert not reading.wait(0.1), "notification must wait for the in-flight snapshot"
            # Readers do not block behind a filesystem reload.
            assert source.job(initial.id).state == "running"
        finally:
            release.set()
        reload_future.result(timeout=5)
        notify_future.result(timeout=5)
    assert source.job(initial.id).state == "failed"


def test_result_loading_does_not_restore_stale_record(tmp_path, monkeypatch, make_job_source):
    from kkrunner import RunManager, RunStore
    manager = RunManager(RunStore(tmp_path / "runs"))
    initial = manager.store.save(replace(RunRecord.new(
        directory=tmp_path, metadata={"ase2sprkkr": {"task": "DOS"}},
    ), state=RunState.RUNNING))
    source = make_job_source(manager)
    result = SimpleNamespace(run_record=initial)

    def load(*args, **kwargs):
        manager.store._update(initial, lambda current: replace(current, state=RunState.FAILED,
                                 updated_at=datetime.now(timezone.utc).isoformat()))
        source.job_changed(initial.id)
        return result

    monkeypatch.setattr(module, "load_project_result", load)
    assert source.load_result(initial.id) is result
    assert source.job(initial.id).state == "failed"


@pytest.mark.parametrize("file_state", [RunFileState.FINALIZING, RunFileState.READY])
def test_finalizing_run_can_be_observed_but_not_cancelled(file_state):
    job = PersistentJob.from_run_record(record(RunState.CANCELLED, file_state=file_state, return_code=-15))
    assert job.attachable == file_state.is_finalizing
    assert job.is_finalizing == file_state.is_finalizing
    assert job.can_retry_postprocessing == (file_state == RunFileState.READY)
    assert not job.is_final
    assert not job.cancelable
    assert "Execution has finished" in job.cancel_unavailable_reason


def test_file_collection_does_not_require_backend_reference():
    item = record(RunState.FINISHED, backend_id=None, file_state=RunFileState.FINALIZING)
    item.execution = replace(item.execution, backend=BackendConfig("not-installed"))
    job = PersistentJob.from_run_record(item)
    assert job.attachable
    assert not job.cancelable


def test_finish_files_delegates_to_application_and_refreshes_record(monkeypatch, make_job_source):
    item = record(RunState.FINISHED, file_state=RunFileState.FINALIZING)
    store = Store(item)
    manager = SimpleNamespace(store=store)
    result = object()
    calls = []

    def finish(owner, job_id):
        calls.append((owner, job_id))
        return result

    monkeypatch.setattr(module, "finish_project_files", finish)
    source = make_job_source(manager)
    assert source.finish_files(item.id) is result
    assert calls == [(manager, item.id)]
    assert store.calls == [item.id]

@pytest.mark.parametrize("identity", [
    "direct:0:137:00000000-0000-0000-0000-000000000000",
    "direct:42:bad:00000000-0000-0000-0000-000000000000",
    "direct:42:137:bad",
    "ps:42:time:42",
])
def test_direct_history_disables_cancel_for_backend_rejected_identity(identity):
    item = record(RunState.RUNNING, backend_id=identity)
    item.execution = replace(item.execution, backend=BackendConfig("direct"))
    item.files = FileManifest(outputs=OutputFiles((FileEntry(
        local_path="/tmp/calc/stdout.txt", remote_path="/remote/calc/stdout.txt",
    ),), stdout_index=0))
    job = PersistentJob.from_run_record(item)
    assert job.attachable
    assert not job.cancelable
    assert job.cancel_unavailable_reason


def test_history_projection_uses_capture_identity_without_observing_files(tmp_path, monkeypatch):
    path = tmp_path / "run.out"
    path.write_text("captured result")
    item = record(RunState.FINISHED)
    entry = FileEntry(local_path=str(path), availability_state="available", version=FileVersion.capture(path))
    item.files = FileManifest(outputs=OutputFiles(
        declarations=None, members=(entry,), stdout_index=0, captured_at=item.updated_at))
    monkeypatch.setattr(OutputFiles, "state", property(lambda _: pytest.fail("History must not observe files")))
    first = PersistentJob.from_run_record(item)
    path.unlink()
    assert PersistentJob.from_run_record(item) == first
    item.files = replace(item.files, outputs=item.files.outputs.publish_results({
        str(path): {"availability": ("failed", "transfer diagnostic")},
    }))
    restored = PersistentJob.from_run_record(item)
    assert restored.result_files_state == "failed" and first.result_files_state == "available"
    assert restored.result_version == first.result_version
    item.file_state = RunFileState.POSTPROCESSING
    assert PersistentJob.from_run_record(item).result_version != first.result_version
    item.file_state = RunFileState.POSTPROCESSED
    item.return_code = 7
    assert PersistentJob.from_run_record(item).native_version != first.native_version
