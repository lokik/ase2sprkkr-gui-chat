"""File cleanup must be opt-in, scoped, and independent of run metadata deletion."""
from __future__ import annotations

from types import SimpleNamespace
from threading import RLock
from dataclasses import replace

import pytest
from ase2sprkkr.outputs import TaskResult
from kkrunner.backends import BackendConfig
from kkrunner.client.file_access import deletion_candidates
from kkrunner.targets import SshTarget
from kkrunner.targets.implementations.unavailable import UnavailableTarget
from kkrunner.files import FileEntry, FileManifest, FileMapping, FileVersion, OutputFiles
from kkrunner.projects import ProjectRepository
from kkrunner import RunFileState
from kkrunner.runs import ExecutionMetadata, RunManager, RunRecord, RunState, WorkingDirectory
from kkrunner.runs.conflicts import FileReference, referenced_paths

from ase2sprkkr_gui.gui.application import run_file_cleanup
from ase2sprkkr_gui.gui.application.imported_project_results import assign
from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJobSource
from ase2sprkkr_gui.gui.application.run_file_deletion import (
    FileDeletionPlan, delete_local_files, plan_file_deletion,
)


def _paths(plan, **selection):
    return tuple(item["path"] for item in plan.select(**selection))


class Store:
    def __init__(self, *records):
        self.records = {record.id: record for record in records}
        self.lock_key = (1, id(self))
        self._lock = RLock()

    def submission_lock(self):
        return self._lock

    def runs(self, *, active=None, on_error=None):
        return tuple(record for record in self.records.values()
                     if active is None or record.is_active == active)

    def get(self, ref):
        return self.records[ref]


def _record(ref, directory, files, state=RunState.FINISHED):
    if files.mapping is None:
        files = replace(files, mapping=FileMapping(directory, "/remote"))
    return SimpleNamespace(
        id=ref, store=None, project_id=None, key=(None, ref),
        state=state,
        file_state=RunFileState.DONE if state.is_terminal else RunFileState.WAITING,
        is_active=not state.is_terminal, file_failure_phase=None, file_message=None,
        created_at="2026-11-01T00:00:00+00:00",
        updated_at="2026-11-01T01:00:00+00:00",
        finished_at="2026-11-01T01:00:00+00:00",
        return_code=0,
        failure_phase=None,
        message=None,
        metadata={"ase2sprkkr": {"task": "DOS", "dataset": ref}},
        files=files,
        execution=ExecutionMetadata(
            SshTarget(host="cluster"),
            WorkingDirectory(str(directory), "/remote/directory"),
            backend=BackendConfig("psij", options={"executor_name": "slurm"}),
        ),
    )


def _source(make_job_source, *records, projects=None):
    store = Store(*records)
    def forget(ref, *, force=False):
        return store.records.pop(ref)
    manager = RunManager(store)
    manager.forget = forget
    return make_job_source(manager, projects=projects), store


def test_plan_covers_inputs_outputs_caches_and_streams(tmp_path):
    paths = [tmp_path / name for name in ("in.inp", "out.dos", "cache.pot", "stderr.log", "stdout.log")]
    for path in paths:
        path.write_text("test")
    manifest = FileManifest(input_declarations=(FileEntry(local_path=str(paths[0])),), outputs=OutputFiles((FileEntry(local_path=str(paths[4])), FileEntry(local_path=str(paths[3])), FileEntry(local_path=str(paths[1])),), caches=(FileEntry(local_path=str(paths[2])),), stdout_index=0, stderr_index=1))
    assert set(deletion_candidates(manifest)) == set(map(str, paths))


def test_plan_skips_shared_symlinks_directories_and_missing_files(tmp_path):
    own = tmp_path / "own.out"
    shared = tmp_path / "shared.pot"
    missing = tmp_path / "missing.dos"
    directory = tmp_path / "folder"
    directory.mkdir()
    for path in (own, shared):
        path.write_text("data")
    link = tmp_path / "link.out"
    link.symlink_to(own)
    plan = plan_file_deletion(
        {str(own): "file", str(shared): "file", str(link): "file",
         str(directory): "directory", str(missing): "file"},
        references={FileReference(str(shared)): {"other": "Other run"}},
        host="cluster",
    )
    assert _paths(plan, kind="file", shared=False) == (str(own),)
    assert _paths(plan, kind="file", shared=True) == (str(shared),)
    assert _paths(plan, status="skipped") == (str(link),)
    assert _paths(plan, kind="directory", shared=False) == (str(directory),)
    assert plan.select(kind="directory", shared=False)[0]["kind"] == "directory"
    assert _paths(plan, status="missing") == (str(missing),)
    assert plan.host == "cluster"
    delete_local_files(plan.select(kind="file", shared=False))
    assert not own.exists()
    assert shared.exists() and link.is_symlink() and directory.exists()


def test_run_cleanup_keeps_files_referenced_by_other_runs(tmp_path, make_job_source):
    own = tmp_path / "own.dos"
    shared = tmp_path / "shared.pot"
    own.write_text("own")
    shared.write_text("shared")
    first = _record(
        "first", tmp_path,
        FileManifest(input_declarations=(FileEntry(local_path=str(shared)),), outputs=OutputFiles((FileEntry(local_path=str(own), remote_path="/remote/own.dos"),), stdout_index=0)),
    )
    second = _record(
        "second", tmp_path,
        FileManifest(input_declarations=(FileEntry(local_path=str(shared)),)),
    )
    source, store = _source(make_job_source, first, second)
    plan = source.referenced_file_deletion("first")
    assert _paths(plan, kind="file", shared=False) == (str(own),)
    assert _paths(plan, kind="file", shared=True) == (str(shared),)
    assert plan.host

    source.forget(
        "first",
        confirmed=plan.confirmed(_paths(plan, kind="file", shared=False)),
    )
    assert not own.exists()
    assert shared.exists()
    assert "first" not in store.records
    assert source.job("first") is None


def test_failed_local_file_removal_preserves_history_for_retry(tmp_path, monkeypatch, make_job_source):
    from ase2sprkkr_gui.gui.application import run_file_cleanup

    output = tmp_path / "result.out"
    output.write_text("data")
    run = _record("run", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0)))
    source, store = _source(make_job_source, run)
    plan = source.referenced_file_deletion(run.id)

    def fail_delete(*_args, **_kwargs):
        raise OSError("simulated file deletion failure")

    monkeypatch.setattr(run_file_cleanup, "delete_local_files", fail_delete)
    with pytest.raises(OSError, match="simulated file deletion failure"):
        source.forget(
            run.id,
            confirmed=plan.confirmed(_paths(plan, kind="file", shared=False)),
        )

    assert output.exists()
    assert run.id in store.records
    assert source.job(run.id) is not None


def test_cleanup_requires_confirmed_current_preview(tmp_path, make_job_source):
    output = tmp_path / "one.out"
    output.write_text("data")
    first = _record(
        "first", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0)),
    )
    source, store = _source(make_job_source, first)
    plan = source.referenced_file_deletion(first.id)
    with pytest.raises(ValueError, match="confirmed"):
        source.forget(first.id, confirmed=plan.confirmed(()))
    assert output.exists()

    store.records["second"] = _record(
        "second", tmp_path, FileManifest(input_declarations=(FileEntry(local_path=str(output)),)),
    )
    with pytest.raises(RuntimeError, match="changed since confirmation"):
        source.forget(
            first.id,
            confirmed=plan.confirmed(_paths(plan, kind="file", shared=False)),
        )
    assert output.exists()
    assert "first" in store.records


def test_run_record_only_keeps_referenced_files(tmp_path, make_job_source):
    output = tmp_path / "one.out"
    output.write_text("data")
    first = _record(
        "first", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0)),
    )
    source, store = _source(make_job_source, first)
    source.forget(first.id)
    assert output.exists()
    assert "first" not in store.records


def test_imported_result_can_delete_its_file_but_not_other_references(tmp_path, make_job_source):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Project")
    output = tmp_path / "old.out"
    output.write_text("imported")
    assign(
        projects, [SimpleNamespace(files=TaskResult(None, None, output.parent, output_file=output, task_name="DOS").to_file_manifest())],
        project.id,
    )
    source, _store = _source(make_job_source, projects=projects)
    imported = next(job for job in source.jobs() if job.imported_path is not None)
    plan = source.referenced_file_deletion(imported.id)
    assert _paths(plan, kind="file", shared=False) == (str(output),)
    source.forget(
        imported.id,
        confirmed=plan.confirmed(_paths(plan, kind="file", shared=False)),
    )
    assert not output.exists()
    assert source.job(imported.id) is None


def test_imported_reference_cannot_delete_a_tracked_runs_file(tmp_path, make_job_source):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Project")
    output = tmp_path / "saved.out"
    output.write_text("run")
    assign(
        projects, [SimpleNamespace(files=TaskResult(None, None, output.parent, output_file=output, task_name="DOS").to_file_manifest())],
        project.id,
    )
    run = _record("run", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0)))
    source, _store = _source(make_job_source, run, projects=projects)
    imported = next(job for job in source.jobs() if job.imported_path is not None)
    plan = source.referenced_file_deletion(imported.id)
    assert _paths(plan, kind="file", shared=False) == ()
    assert _paths(plan, kind="file", shared=True) == (str(output),)
    source.forget(imported.id)
    assert output.exists()


def test_file_changed_since_confirmation_cannot_be_deleted(tmp_path, make_job_source):
    output = tmp_path / "important.out"
    output.write_text("before")
    first = _record("run", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0)))
    source, store = _source(make_job_source, first)
    old_plan = source.referenced_file_deletion(first.id)
    output.write_text("contents replaced after dialog opened")
    with pytest.raises(RuntimeError, match="last-modified times"):
        source.forget(
            first.id,
            confirmed=old_plan.confirmed(_paths(old_plan, kind="file", shared=False)),
        )
    assert output.read_text() == "contents replaced after dialog opened"
    assert "run" in store.records



def test_partial_selection_removes_only_checked_files(tmp_path, make_job_source):
    one = tmp_path / "one.dos"
    two = tmp_path / "two.pot"
    for file in (one, two):
        file.write_text(file.name)
    run = _record(
        "run", tmp_path,
        FileManifest(outputs=OutputFiles((
            FileEntry(local_path=str(one)), FileEntry(local_path=str(two)),
        ))),
    )
    source, store = _source(make_job_source, run)
    plan = source.referenced_file_deletion(run.id)
    selected = (str(one),)
    source.forget(
        run.id,
        confirmed=plan.confirmed(selected),
    )
    assert not one.exists()
    assert two.exists()
    assert "run" not in store.records


def test_shared_file_requires_explicit_override_and_matching_references(tmp_path, make_job_source):
    shared = tmp_path / "shared.pot"
    shared.write_text("shared")
    first = _record(
        "first", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(local_path=str(shared)),))),
    )
    second = _record(
        "second", tmp_path, FileManifest(input_declarations=(FileEntry(local_path=str(shared)),)),
    )
    source, store = _source(make_job_source, first, second)
    plan = source.referenced_file_deletion(first.id)
    assert _paths(plan, kind="file", shared=False) == ()
    assert _paths(plan, kind="file", shared=True) == (str(shared),)
    assert plan.referrers(str(shared)) and "second" in plan.referrers(str(shared))[0]

    with pytest.raises(RuntimeError, match="Shared file references changed"):
        source.forget(first.id, confirmed=FileDeletionPlan(plan.select(kind="file", shared=True)))
    assert shared.exists() and "first" in store.records

    confirmed = plan.confirmed((str(shared),))
    store.records["third"] = _record("third", tmp_path, second.files)
    with pytest.raises(RuntimeError, match="Shared file references changed"):
        source.forget(first.id, confirmed=confirmed)
    assert shared.exists()
    del store.records["third"]
    second.metadata["ase2sprkkr"]["dataset"] = "renamed"
    source.forget(first.id, confirmed=confirmed)
    assert not shared.exists()
    assert "first" not in store.records
    assert "second" in store.records


def test_new_other_run_reference_after_preview_forces_review(tmp_path, make_job_source):
    file = tmp_path / "output.dos"
    file.write_text("original")
    first = _record(
        "first", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(local_path=str(file)),), stdout_index=0)),
    )
    source, store = _source(make_job_source, first)
    plan = source.referenced_file_deletion(first.id)
    store.records["another"] = _record(
        "another", tmp_path,
        FileManifest(input_declarations=(FileEntry(local_path=str(file)),)),
    )
    with pytest.raises(RuntimeError, match="Shared file references changed"):
        source.forget(
            first.id,
            confirmed=plan.confirmed(_paths(plan, kind="file", shared=False)),
        )
    assert file.exists() and "first" in store.records


def test_symlink_cannot_be_selected_even_when_other_run_references_it(tmp_path):
    target = tmp_path / "result.dos"
    target.write_text("target")
    link = tmp_path / "alias.dos"
    link.symlink_to(target)
    plan = plan_file_deletion({str(link): "file"}, references={FileReference(str(link)): {"other": "Other run"}})
    assert _paths(plan) == ()
    assert _paths(plan, status="skipped") == (str(link),)



@pytest.mark.parametrize("other_host", ("cluster", "cluster-alias", None))
def test_ssh_preview_uses_manifest_and_detects_shared_remote_references(tmp_path, other_host, make_job_source, monkeypatch):
    from dataclasses import replace

    from kkrunner.files import FileMapping

    mapping = FileMapping(local_root=str(tmp_path), remote_root="/remote/directory",
                          filesystem_id="shared-cluster-storage")
    path = "/remote/directory/shared.pot"
    solo = "/remote/directory/unique.out"
    first = _record(
        "first", tmp_path,
        FileManifest(mapping=mapping, outputs=OutputFiles((
            FileEntry(remote_path=path),
            FileEntry(remote_path=solo),
        ))),
    )
    second = _record(
        "second", tmp_path,
        FileManifest(input_declarations=(FileEntry(remote_path=path),),
                     mapping=mapping if other_host is not None else replace(mapping, filesystem_id=None)),
    )
    target = SshTarget(other_host) if other_host is not None else UnavailableTarget({"kind": "removed"})
    second.execution = replace(second.execution, target=target)
    source, _store = _source(make_job_source, first, second)

    def inspect_remote_files(record):
        return (
            {"path": path, "status": "ok", "kind": "file", "fingerprint": [1, 8, 0o100644, 12, 5, 5], "contents": []},
            {"path": solo, "status": "ok", "kind": "file", "fingerprint": [1, 9, 0o100644, 22, 7, 7], "contents": []},
        )

    monkeypatch.setattr(run_file_cleanup, "inspect_remote_files", inspect_remote_files)
    review = source.remote_file_review(first.id)
    assert {item["path"] for item in review.observations} == {path, solo}
    assert tuple(sorted(review.shared_referrers)) == (path,)
    assert "second" in review.referrers(path)[0]


def test_ssh_cleanup_failure_does_not_prevent_local_or_history_deletion(tmp_path, make_job_source, monkeypatch):
    local = tmp_path / "local.out"
    local.write_text("data")
    remote = "/remote/directory/output.out"
    run = _record(
        "run", tmp_path,
        FileManifest(outputs=OutputFiles((
            FileEntry(local_path=str(local), remote_path=remote),
        ))),
    )
    source, store = _source(make_job_source, run)

    def inspect_remote_files(record):
        return ({"path": remote, "status": "ok", "kind": "file", "fingerprint": [1, 8, 0o100644, 12, 5, 5], "contents": []},)

    def delete_remote_files(record, expected):
        raise ConnectionError("SSH unreachable")

    monkeypatch.setattr(run_file_cleanup, "inspect_remote_files", inspect_remote_files)
    monkeypatch.setattr(run_file_cleanup, "delete_remote_files", delete_remote_files)
    review = source.remote_file_review(run.id)
    plan = source.referenced_file_deletion(run.id)
    record = source.capture_remote_cleanup(run.id)
    source.forget(
        run.id,
        confirmed=plan.confirmed(_paths(plan, kind="file", shared=False)),
    )
    assert not local.exists()
    assert run.id not in store.records

    replies = source.cleanup_remote_files(record, review.confirmed((remote,)))
    assert replies[0]["status"] == "skipped"
    assert "SSH unreachable" in replies[0]["message"]


def test_ssh_cleanup_skips_newly_shared_file_without_affecting_other_files(tmp_path, make_job_source, monkeypatch):
    first_path = "/remote/directory/first.out"
    second_path = "/remote/directory/second.out"
    run = _record(
        "run", tmp_path,
        FileManifest(outputs=OutputFiles((
            FileEntry(remote_path=first_path),
            FileEntry(remote_path=second_path),
        ))),
    )
    source, store = _source(make_job_source, run)
    calls = []

    def inspect_remote_files(record):
        return tuple(
            {"path": path, "status": "ok", "kind": "file", "fingerprint": [1, 8, 0o100644, 12, 5, 5], "contents": []}
            for path in (first_path, second_path)
        )

    def delete_remote_files(record, expected):
        calls.append(expected)
        return tuple(
            {"path": path, "status": "deleted"} for path in expected
        )

    monkeypatch.setattr(run_file_cleanup, "inspect_remote_files", inspect_remote_files)
    monkeypatch.setattr(run_file_cleanup, "delete_remote_files", delete_remote_files)
    review = source.remote_file_review(run.id)
    record = source.capture_remote_cleanup(run.id)
    store.records["later"] = _record(
        "later", tmp_path,
        FileManifest(input_declarations=(FileEntry(remote_path=first_path),)),
    )
    source.forget(run.id)
    results = source.cleanup_remote_files(
        record, review.confirmed((first_path, second_path)),
    )
    assert len(calls) == 1 and tuple(calls[0]) == (second_path,)
    assert {item["status"] for item in results} == {"skipped", "deleted"}



def test_declared_local_directory_is_deleted_recursively(tmp_path, make_job_source):
    taudir = tmp_path / "scratch" / "tau"
    (taudir / "nested").mkdir(parents=True)
    (taudir / "nested" / "Fe.tau").write_text("tau")
    (taudir / "save.dat").write_text("save")
    outside = tmp_path / "scratch" / "other-run.out"
    outside.write_text("keep")
    run = _record(
        "run", tmp_path,
        FileManifest(outputs=OutputFiles((FileEntry(local_path=str(taudir), kind="directory"),))),
    )
    source, store = _source(make_job_source, run)
    plan = source.referenced_file_deletion("run")
    assert _paths(plan, kind="directory", shared=False) == (str(taudir),)
    assert len(plan.select(kind="directory", shared=False)[0]["contents"]) == 3
    source.forget(
        "run",
        confirmed=plan.confirmed(_paths(plan, kind="directory", shared=False)),
    )
    assert not taudir.exists() and outside.exists()
    assert "run" not in store.records


def test_declared_directory_becomes_shared_when_other_run_uses_descendant(tmp_path, make_job_source):
    taudir = tmp_path / "tau"
    taudir.mkdir()
    used = taudir / "used.tau"
    used.write_text("in use")
    first = _record(
        "first", tmp_path,
        FileManifest(outputs=OutputFiles((FileEntry(local_path=str(taudir), kind="directory"),))),
    )
    other = _record(
        "second", tmp_path,
        FileManifest(input_declarations=(FileEntry(local_path=str(used)),)),
    )
    source, store = _source(make_job_source, first, other)
    plan = source.referenced_file_deletion("first")
    assert _paths(plan, kind="directory", shared=False) == ()
    assert _paths(plan, kind="directory", shared=True) == (str(taudir),)
    assert "second" in plan.referrers(str(taudir))[0]
    with pytest.raises(RuntimeError, match="Shared file references changed"):
        source.forget("first", confirmed=FileDeletionPlan(plan.select(kind="directory", shared=True)))
    assert taudir.exists() and "first" in store.records


def test_directory_changed_after_confirmation_is_not_deleted(tmp_path, make_job_source):
    taudir = tmp_path / "tau"
    taudir.mkdir()
    (taudir / "original.tau").write_text("before")
    run = _record(
        "run", tmp_path,
        FileManifest(outputs=OutputFiles((FileEntry(local_path=str(taudir), kind="directory"),))),
    )
    source, store = _source(make_job_source, run)
    plan = source.referenced_file_deletion("run")
    (taudir / "unexpected.tau").write_text("new file")
    with pytest.raises(RuntimeError, match="last-modified times"):
        source.forget(
            "run",
            confirmed=plan.confirmed(_paths(plan, kind="directory", shared=False)),
        )
    assert (taudir / "unexpected.tau").exists()
    assert "run" in store.records


def test_remote_directory_review_and_recursive_delete_identity(tmp_path, make_job_source, monkeypatch):
    taudir = "/remote/path/TAUDIR"
    record = _record(
        "run", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(remote_path=taudir, kind="directory"),))),
    )
    source, store = _source(make_job_source, record)
    children = [{
        "path": taudir + "/Fe.tau", "kind": "file",
        "fingerprint": [1, 2, 0o100644, 5, 2, 2],
    }]
    recorded = []

    def inspect_remote_files(_record):
        return ({
            "path": taudir, "status": "ok", "kind": "directory",
            "fingerprint": [1, 1, 0o40755, 4, 1, 1],
            "contents": children,
        },)

    def delete_remote_files(_record, expected):
        recorded.append(expected)
        return ({"path": taudir, "status": "deleted"},)

    monkeypatch.setattr(run_file_cleanup, "inspect_remote_files", inspect_remote_files)
    monkeypatch.setattr(run_file_cleanup, "delete_remote_files", delete_remote_files)
    review = source.remote_file_review("run")
    assert review.observations[0]["kind"] == "directory"
    assert len(review.observations[0]["contents"]) == 1
    captured = source.capture_remote_cleanup("run")
    source.forget("run")
    response = source.cleanup_remote_files(captured, review.confirmed((taudir,)))
    assert response[0]["status"] == "deleted"
    assert recorded[0][taudir] is review.observations[0]
    assert recorded[0][taudir]["kind"] == "directory"
    assert recorded[0][taudir]["contents"] == children



def test_cleanup_rejects_declared_kind_mismatch(tmp_path, make_job_source):
    declared_file = tmp_path / "misleading.dir"
    declared_file.mkdir()
    declared_directory = tmp_path / "TAUDIR"
    declared_directory.write_text("ordinary data")
    run = _record(
        "run", tmp_path,
        FileManifest(outputs=OutputFiles((
            FileEntry(local_path=str(declared_file), kind="file"),
            FileEntry(local_path=str(declared_directory), kind="directory"),
        ))),
    )
    source, _store = _source(make_job_source, run)
    plan = source.referenced_file_deletion(run.id)
    assert _paths(plan) == ()
    assert set(_paths(plan, status="skipped")) == {str(declared_file), str(declared_directory)}
    assert declared_file.is_dir() and declared_directory.is_file()


@pytest.mark.parametrize("state", [RunState.RUNNING, RunState.UNKNOWN])
def test_abandoned_reservation_does_not_authorize_file_deletion(tmp_path, make_job_source, state):
    output = tmp_path / "still-writing.out"
    output.write_text("partial")
    record = _record("run", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output), remote_path="/remote/still-writing.out"),), stdout_index=0)), state=state)
    record.file_state = RunFileState.FAILED
    record.is_active = False
    source, _ = _source(make_job_source, record)
    assert source.job(record.id).is_final
    assert not source.job(record.id).can_delete_files
    for operation in (source.referenced_file_deletion, source.remote_file_review,
                      source.capture_remote_cleanup):
        with pytest.raises(RuntimeError, match="active or unknown"):
            operation(record.id)
    assert output.read_text() == "partial"


def test_remote_cleanup_does_not_require_original_backend(tmp_path, make_job_source, monkeypatch):
    from dataclasses import replace

    remote = "/remote/directory/result.out"
    record = _record("run", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(remote_path=remote),))))
    record.execution = replace(record.execution, backend=BackendConfig("removed-backend"))
    assert not record.execution.available
    source, _ = _source(make_job_source, record)

    def inspect_remote_files(run):
        assert run is record
        return ({"path": remote, "status": "ok", "kind": "file", "fingerprint": [1, 8, 0o100644, 12, 5, 5], "contents": []},)

    def delete_remote_files(run, expected):
        assert run is record
        assert tuple(expected) == (remote,)
        return ({"path": remote, "status": "deleted"},)

    monkeypatch.setattr(run_file_cleanup, "inspect_remote_files", inspect_remote_files)
    monkeypatch.setattr(run_file_cleanup, "delete_remote_files", delete_remote_files)
    review = source.remote_file_review(record.id)
    captured = source.capture_remote_cleanup(record.id)
    source.forget(record.id)
    assert source.cleanup_remote_files(captured, review.confirmed((remote,)))[0]["status"] == "deleted"


def test_shared_filesystem_has_no_independent_remote_cleanup(tmp_path, make_job_source):
    from kkrunner.files import FileMapping

    local = tmp_path / "out"
    local.write_text("shared result")
    record = _record("run", tmp_path, FileManifest(mapping=FileMapping(tmp_path, "/remote/directory", shared_filesystem=True), outputs=OutputFiles((FileEntry(local, "/remote/directory/out"),), stdout_index=0)))
    source, _ = _source(make_job_source, record)
    plan = source.referenced_file_deletion(record.id)
    assert _paths(plan, kind="file", shared=False) == (str(local),)
    assert plan.host is None
    for operation in (source.remote_file_review, source.capture_remote_cleanup):
        with pytest.raises(ValueError, match="no separate remote filesystem"):
            operation(record.id)


def test_confirmed_shared_file_cannot_be_deleted_during_active_run(tmp_path, make_job_source):
    from kkrunner.runs import DuplicateSubmissionError

    output = tmp_path / "shared.out"
    output.write_text("still in use")
    old = _record("old", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(output),), stdout_index=0)))
    reader = replace(RunRecord.new(directory=tmp_path, files=FileManifest(input_declarations=(FileEntry(output),))),
                     state=RunState.RUNNING, file_state=RunFileState.WAITING)
    source, store = _source(make_job_source, old, reader)
    plan = source.referenced_file_deletion(old.id)
    assert _paths(plan, kind="file", shared=True) == (str(output),)
    with pytest.raises(DuplicateSubmissionError):
        source.forget(
            old.id,
            confirmed=plan.confirmed(_paths(plan, kind="file", shared=True)),
        )
    assert output.read_text() == "still in use"
    assert old.id in store.records


def test_remote_cleanup_rejects_active_reference_even_if_confirmed(tmp_path, make_job_source, monkeypatch):
    remote = "/remote/directory/shared.out"
    old = _record("old", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(remote_path=remote),))))
    reader = replace(RunRecord.new(
        directory=tmp_path, target=SshTarget("cluster"), remote_directory="/remote/directory",
        files=FileManifest(input_declarations=(FileEntry(remote_path=remote),), mapping=FileMapping(tmp_path, "/remote")),
    ), state=RunState.RUNNING, file_state=RunFileState.WAITING)
    source, _ = _source(make_job_source, old, reader)

    def inspect_remote_files(record):
        return ({"path": remote, "status": "ok", "kind": "file", "fingerprint": [1, 8, 0o100644, 12, 5, 5], "contents": []},)

    def delete_remote_files(record, expected):
        pytest.fail("An active reader must prevent remote deletion")

    monkeypatch.setattr(run_file_cleanup, "inspect_remote_files", inspect_remote_files)
    monkeypatch.setattr(run_file_cleanup, "delete_remote_files", delete_remote_files)
    review = source.remote_file_review(old.id)
    assert tuple(sorted(review.shared_referrers)) == (remote,)
    captured = source.capture_remote_cleanup(old.id)
    source.forget(old.id)
    result = source.cleanup_remote_files(captured, review.confirmed((remote,)))
    assert result[0]["status"] == "skipped"

def test_cleanup_includes_separate_primary_input(tmp_path):
    primary = tmp_path / "input.inp"
    aux = tmp_path / "data.dat"
    manifest = FileManifest(
        input_declarations=(FileEntry(str(primary), "/remote/input.inp"), FileEntry(str(aux), "/remote/data.dat")),
        input_path=str(primary),
    )
    assert {ref.path for ref in referenced_paths(_record("example", tmp_path, manifest), remote=False)} == {
        str(primary), str(aux),
    }
    record = _record("example", tmp_path, manifest)
    assert deletion_candidates(record.files) == {
        str(primary): "file", str(aux): "file",
    }
    assert set(deletion_candidates(record.files, remote=True)) == {"/remote/data.dat", "/remote/input.inp"}


def test_glob_declarations_are_references_not_deletion_candidates(tmp_path):
    pattern = FileEntry(str(tmp_path / "result*.dat"), "/remote/result*.dat", kind="pattern")
    member = FileEntry(str(tmp_path / "result[1].dat"), "/remote/result[1].dat")
    manifest = FileManifest(outputs=OutputFiles((pattern, member)))
    assert referenced_paths(_record("example", tmp_path, manifest), remote=False) == {
        FileReference(pattern.local_path, pattern=True, pattern_root=str(tmp_path)),
        FileReference(member.local_path),
    }
    record = _record("example", tmp_path, manifest)
    assert deletion_candidates(record.files) == {member.local_path: "file"}
    assert tuple(deletion_candidates(record.files, remote=True)) == (member.remote_path,)


def test_local_cleanup_protects_other_runs_globs(tmp_path, make_job_source):
    member = tmp_path / "result[1].dat"
    unrelated = tmp_path / "stdout1.log"
    member.write_text("shared result")
    unrelated.write_text("not shared")
    first = _record("first", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(str(member)), FileEntry(str(unrelated)),), stdout_index=0)))
    second = _record("second", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(str(tmp_path / "stdout[1].log")), FileEntry(str(tmp_path / "result*.dat"), kind="pattern"),), stdout_index=0)))
    source, _ = _source(make_job_source, first, second)
    plan = source.referenced_file_deletion("first")
    assert _paths(plan, kind="file", shared=True) == (str(member),)
    assert _paths(plan, kind="file", shared=False) == (str(unrelated),)
    assert any("second" in label for label in plan.referrers(str(member)))


def test_cleanup_candidates_use_entry_owned_versions_and_tree_roots(tmp_path):
    primary = tmp_path / "input.inp"
    primary.write_text("input")
    output = tmp_path / "output[1].dat"
    output.write_text("output")
    tree = tmp_path / "tau"
    manifest = FileManifest(outputs=OutputFiles((FileEntry(output, version=FileVersion.capture(output)),
                 FileEntry(tree, kind="tree"),
                 FileEntry(str(tmp_path / "*.dat"), kind="pattern"))), input_path=primary, input_members=(FileEntry(primary, version=FileVersion.capture(primary)),), input_declarations=None)
    assert deletion_candidates(manifest) == {
        str(primary): "file",
        str(output): "file",
        str(tree): "directory",
    }


def test_cleanup_candidates_do_not_include_resolved_aliases(tmp_path):
    original = tmp_path / "original.dat"
    original.write_text("data")
    alias = tmp_path / "alias.dat"
    alias.symlink_to(original)
    record = _record("example", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(alias),))))
    assert deletion_candidates(record.files) == {str(alias): "file"}
    assert {ref.path for ref in referenced_paths(record, remote=False)} == {str(alias), str(original)}


def test_confirmed_cleanup_does_not_repeat_preview_or_observe_unselected_files(
    tmp_path, make_job_source, monkeypatch,
):
    from ase2sprkkr_gui.gui.application import run_file_deletion

    one, two = tmp_path / "one", tmp_path / "two"
    for path in (one, two):
        path.write_text("data")
    record = _record("run", tmp_path, FileManifest(outputs=OutputFiles((
        FileEntry(local_path=str(one)), FileEntry(local_path=str(two)),
    ))))
    source, _ = _source(make_job_source, record)
    plan = source.referenced_file_deletion("run")
    confirmed = next(item for item in plan.select(kind="file", shared=False) if item["path"] == str(one))
    original = run_file_deletion.remote_file_cleanup
    calls = []

    def observe(kinds, **kwargs):
        calls.append((kinds, kwargs))
        return original(kinds, **kwargs)

    monkeypatch.setattr(run_file_deletion, "remote_file_cleanup", observe)
    selection = plan.confirmed((confirmed["path"],))
    original_manifest = record.files
    record.files = replace(original_manifest, outputs=OutputFiles((FileEntry(local_path=str(two)),)))
    with pytest.raises(RuntimeError, match="Referenced files changed since confirmation"):
        source.forget("run", confirmed=selection)
    assert not calls and one.exists() and two.exists()
    record.files = replace(original_manifest, outputs=OutputFiles((FileEntry(local_path=str(one)),)))
    source.forget("run", confirmed=selection)
    assert len(calls) == 1
    assert calls[0][0] == {str(one): "file"}
    assert calls[0][1]["expected"][str(one)] is confirmed
    assert calls[0][1]["require_all"] is True
    assert not one.exists() and two.exists()
