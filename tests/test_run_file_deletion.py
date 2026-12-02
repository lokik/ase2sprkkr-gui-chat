"""File cleanup must be opt-in, scoped, and independent of run metadata deletion."""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace

import pytest
from kkrunner.backends import BackendConfig
from kkrunner.targets import SshTarget
from kkrunner.targets.implementations.unavailable import UnavailableTarget
from kkrunner.files import FileEntry, FileManifest, FileMapping, OutputFiles
from kkrunner.projects import ProjectRepository
from kkrunner import RunFileState, RunStore
from kkrunner.runs import FailurePhase, RunManager, RunRecord, RunState
from kkrunner.runs.conflicts import FileReference

from ase2sprkkr_gui.gui.application import run_file_cleanup
from ase2sprkkr_gui.gui.application.imported_project_results import assign
from ase2sprkkr_gui.gui.application.run_file_deletion import (
    FileDeletionPlan, delete_local_files, plan_file_deletion,
)


def _observations(plan, *, status="ok", kind=None, shared=None):
    return tuple(item for item in plan.observations
                 if item["status"] == status and (kind is None or item.get("kind") == kind)
                 and (shared is None or (item["path"] in plan.shared_referrers) == shared))


def _paths(plan, **selection):
    return tuple(item["path"] for item in _observations(plan, **selection))


def _record(ref, directory, files):
    if files.mapping is None:
        files = replace(files, mapping=FileMapping(directory, "/remote"))
    record = RunRecord.new(
        directory=directory, remote_directory="/remote/directory",
        target=SshTarget(host="cluster"),
        backend=BackendConfig("psij", options={"executor_name": "slurm"}),
        files=files, metadata={"ase2sprkkr": {"task": "DOS", "dataset": ref}},
    )
    return replace(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                   finished_at=record.updated_at, return_code=0)


def _source(make_job_source, *records, projects=None):
    store = RunStore(Path(records[0].execution.directory.local) / "run-store")
    for record in records:
        store.save(record)
    return make_job_source(RunManager(store), projects=projects), store


def _update(store, record, **changes):
    return store._update(record, lambda current: replace(current, **changes))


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
    wrong_file = tmp_path / "misleading.dir"
    wrong_file.mkdir()
    wrong_dir = tmp_path / "TAUDIR"
    wrong_dir.write_text("ordinary data")
    plan = plan_file_deletion(
        {str(own): "file", str(shared): "file", str(link): "file",
         str(directory): "directory", str(missing): "file",
         str(wrong_file): "file", str(wrong_dir): "directory"},
        references={FileReference(str(path)): {"other": "Other run"} for path in (shared, link)},
        host="cluster",
    )
    assert _paths(plan, kind="file", shared=False) == (str(own),)
    assert _paths(plan, kind="file", shared=True) == (str(shared),)
    assert set(_paths(plan, status="skipped")) == {str(link), str(wrong_file), str(wrong_dir)}
    assert _paths(plan, kind="directory", shared=False) == (str(directory),)
    assert not plan.confirmed(tuple(map(str, (link, missing, wrong_file, wrong_dir)))).observations
    assert _paths(plan, status="missing") == (str(missing),)
    assert plan.host == "cluster"
    delete_local_files({item["path"]: item for item in _observations(plan, kind="file", shared=False)})
    assert not own.exists()
    assert shared.exists() and link.is_symlink() and directory.exists()
    assert wrong_file.is_dir() and wrong_dir.is_file()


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
    assert store.get(run.id).id == run.id
    assert source.job(run.id) is not None


def test_cleanup_requires_confirmed_current_preview(tmp_path, make_job_source):
    output = tmp_path / "one.out"
    output.write_text("data")
    first = _record(
        "first", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0)),
    )
    source, store = _source(make_job_source, first)
    plan = source.referenced_file_deletion(first.id)
    assert source.job(first.id).can_delete_files
    with pytest.raises(ValueError, match="confirmed"):
        source.forget(first.id, confirmed=plan.confirmed(()))
    _update(store, first, state=RunState.UNKNOWN)
    for operation in (source.referenced_file_deletion, source.remote_file_review):
        with pytest.raises(RuntimeError, match="active or unknown"):
            operation(first.id)
    with pytest.raises(RuntimeError, match="active or unknown"):
        source.forget(first.id, confirmed=plan.confirmed((str(output),)))
    source.reload()
    assert not source.job(first.id).can_delete_files
    _update(store, first, state=RunState.FINISHED)

    store.save(_record("second", tmp_path, FileManifest(input_declarations=(FileEntry(local_path=str(output)),))))
    with pytest.raises(RuntimeError, match="changed since confirmation"):
        source.forget(
            first.id,
            confirmed=plan.confirmed(_paths(plan, kind="file", shared=False)),
        )
    assert output.exists()
    assert store.get(first.id).id == first.id


def test_imported_and_tracked_results_share_the_same_file_reference(tmp_path, make_job_source):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Project")
    output = tmp_path / "saved::result.out"
    output.write_text("run")
    auxiliary = tmp_path / "saved.agr"
    auxiliary.write_text("curve")
    from kkrunner.files.availability import capture_local_manifest
    spec = FileManifest.from_declarations(directory=tmp_path, output_file=output, output_files=(auxiliary,))
    assign(projects, [SimpleNamespace(files=capture_local_manifest(spec))], project.id)
    run = _record("run", tmp_path, spec)
    source, _ = _source(make_job_source, run, projects=projects)
    imported = next(job for job in source.jobs() if job.imported_path is not None)

    tracked_plan = source.referenced_file_deletion(run.id)
    imported_plan = source.referenced_file_deletion(imported.id)
    assert tracked_plan.referrers(str(output)) == tracked_plan.referrers(str(auxiliary)) == (f"Imported result (project {project.id})",)
    assert _paths(imported_plan, shared=True) == (str(output),)
    source.forget(run.id)
    assert output.exists()
    plan = source.referenced_file_deletion(imported.id)
    assert _paths(plan, shared=False) == (str(output),)
    source.forget(imported.id, confirmed=plan.confirmed((str(output),)))
    assert not output.exists()
    assert source.job(imported.id) is None


@pytest.mark.parametrize("directory", [False, True])
def test_changed_file_or_directory_requires_new_confirmation(tmp_path, make_job_source, directory):
    path = tmp_path / "output"
    if directory:
        path.mkdir()
        (path / "original.tau").write_text("before")
    else:
        path.write_text("before")
    run = _record("run", tmp_path, FileManifest(outputs=OutputFiles((
        FileEntry(local_path=str(path), kind="directory" if directory else "file"),
    ))))
    source, store = _source(make_job_source, run)
    plan = source.referenced_file_deletion(run.id)
    changed = path / "unexpected.tau" if directory else path
    changed.write_text("contents replaced after dialog opened")
    with pytest.raises(RuntimeError, match="last-modified times"):
        source.forget(run.id, confirmed=plan.confirmed((str(path),)))
    assert changed.read_text() == "contents replaced after dialog opened"
    assert store.get(run.id).id == run.id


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
        source.forget(first.id, confirmed=FileDeletionPlan(_observations(plan, kind="file", shared=True)))
    assert shared.exists() and store.get(first.id).id == first.id

    confirmed = plan.confirmed((str(shared),))
    third = store.save(_record("third", tmp_path, second.files))
    with pytest.raises(RuntimeError, match="Shared file references changed"):
        source.forget(first.id, confirmed=confirmed)
    assert shared.exists()
    store.forget(third.id)
    _update(store, second, metadata={"ase2sprkkr": {"task": "DOS", "dataset": "renamed"}})
    source.forget(first.id, confirmed=confirmed)
    assert not shared.exists()
    with pytest.raises(FileNotFoundError):
        store.get(first.id)
    assert store.get(second.id).id == second.id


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
    second = replace(second, execution=replace(second.execution, target=target))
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
    record = source.forget(
        run.id,
        confirmed=plan.confirmed(_paths(plan, kind="file", shared=False)),
    )
    assert not local.exists()
    with pytest.raises(FileNotFoundError):
        store.get(run.id)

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
    store.save(_record("later", tmp_path,
                       FileManifest(input_declarations=(FileEntry(remote_path=first_path),))))
    record = source.forget(run.id)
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
    other = _record("second", tmp_path, FileManifest(input_declarations=(FileEntry(local_path=str(taudir / "nested" / "Fe.tau")),)))
    source, store = _source(make_job_source, run, other)
    shared = source.referenced_file_deletion(run.id)
    assert _paths(shared, kind="directory", shared=False) == ()
    assert _paths(shared, kind="directory", shared=True) == (str(taudir),)
    assert "second" in shared.referrers(str(taudir))[0]
    with pytest.raises(RuntimeError, match="Shared file references changed"):
        source.forget(run.id, confirmed=FileDeletionPlan(_observations(shared, kind="directory", shared=True)))
    assert taudir.exists() and store.get(run.id).id == run.id
    source.forget(other.id)
    plan = source.referenced_file_deletion(run.id)
    assert _paths(plan, kind="directory", shared=False) == (str(taudir),)
    assert len(_observations(plan, kind="directory", shared=False)[0]["contents"]) == 3
    source.forget(
        run.id,
        confirmed=plan.confirmed(_paths(plan, kind="directory", shared=False)),
    )
    assert not taudir.exists() and outside.exists()
    with pytest.raises(FileNotFoundError):
        store.get(run.id)


def test_remote_directory_review_and_recursive_delete_identity(tmp_path, make_job_source, monkeypatch):
    taudir = "/remote/path/TAUDIR"
    record = _record(
        "run", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(remote_path=taudir, kind="directory"),))),
    )
    record = replace(record, execution=replace(record.execution, backend=BackendConfig("removed-backend")))
    assert not record.execution.available
    source, _ = _source(make_job_source, record)
    children = [{
        "path": taudir + "/Fe.tau", "kind": "file",
        "fingerprint": [1, 2, 0o100644, 5, 2, 2],
    }]
    recorded = []

    def inspect_remote_files(_record):
        assert _record == record
        return ({
            "path": taudir, "status": "ok", "kind": "directory",
            "fingerprint": [1, 1, 0o40755, 4, 1, 1],
            "contents": children,
        },)

    def delete_remote_files(_record, expected):
        assert _record == record
        recorded.append(expected)
        return ({"path": taudir, "status": "deleted"},)

    monkeypatch.setattr(run_file_cleanup, "inspect_remote_files", inspect_remote_files)
    monkeypatch.setattr(run_file_cleanup, "delete_remote_files", delete_remote_files)
    review = source.remote_file_review(record.id)
    assert review.observations[0]["kind"] == "directory"
    assert len(review.observations[0]["contents"]) == 1
    captured = source.forget(record.id)
    response = source.cleanup_remote_files(captured, review.confirmed((taudir,)))
    assert response[0]["status"] == "deleted"
    assert recorded[0][taudir] is review.observations[0]
    assert recorded[0][taudir]["kind"] == "directory"
    assert recorded[0][taudir]["contents"] == children


@pytest.mark.parametrize("state,phase,backend_id,active,allowed", [
    (RunState.RUNNING, None, None, False, False),
    (RunState.UNKNOWN, None, None, False, False),
    (RunState.NEW, FailurePhase.PREPROCESSING, "still-known", False, False),
    (RunState.NEW, FailurePhase.PREPROCESSING, None, False, True),
    (RunState.NEW, None, None, False, False),
    (RunState.FINISHED, None, None, True, False),
    (RunState.FINISHED, None, None, False, True),
])
def test_deletion_eligibility(state, phase, backend_id, active, allowed):
    record = SimpleNamespace(state=state, file_failure_phase=phase, is_active=active,
                             execution=SimpleNamespace(backend_id=backend_id))
    assert run_file_cleanup.can_delete_run_files(record) is allowed


def test_empty_preview_does_not_scan_other_runs(tmp_path, make_job_source, monkeypatch):
    remote = "/remote/missing"
    record = _record("run", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(remote_path=remote),))))
    source, _ = _source(make_job_source, record)
    monkeypatch.setattr(RunManager, "file_reference_records", lambda self: pytest.fail("No selectable files"))
    monkeypatch.setattr(run_file_cleanup, "inspect_remote_files",
                        lambda _: ({"path": remote, "status": "missing"},))
    local = source.referenced_file_deletion(record.id)
    assert not local.observations and local.host == "cluster"
    assert _paths(source.remote_file_review(record.id), status="missing") == (remote,)


def test_shared_filesystem_has_no_independent_remote_cleanup(tmp_path, make_job_source):
    from kkrunner.files import FileMapping

    local = tmp_path / "out"
    local.write_text("shared result")
    record = _record("run", tmp_path, FileManifest(mapping=FileMapping(tmp_path, "/remote/directory", shared_filesystem=True), outputs=OutputFiles((FileEntry(local, "/remote/directory/out"),), stdout_index=0)))
    source, _ = _source(make_job_source, record)
    plan = source.referenced_file_deletion(record.id)
    assert _paths(plan, kind="file", shared=False) == (str(local),)
    assert plan.host is None
    with pytest.raises(ValueError, match="no separate remote filesystem"):
        source.remote_file_review(record.id)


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
    assert store.get(old.id).id == old.id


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
    captured = source.forget(old.id)
    result = source.cleanup_remote_files(captured, review.confirmed((remote,)))
    assert result[0]["status"] == "skipped"

def test_local_cleanup_protects_other_runs_globs(tmp_path, make_job_source):
    member = tmp_path / "result[1].dat"
    unrelated = tmp_path / "stdout1.log"
    member.write_text("shared result")
    unrelated.write_text("not shared")
    first = _record("first", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(str(member)), FileEntry(str(unrelated)),), stdout_index=0)))
    second = _record("second", tmp_path, FileManifest(outputs=OutputFiles((FileEntry(str(tmp_path / "stdout[1].log")), FileEntry(str(tmp_path / "result*.dat"), kind="pattern"),), stdout_index=0)))
    source, _ = _source(make_job_source, first, second)
    plan = source.referenced_file_deletion(first.id)
    assert _paths(plan, kind="file", shared=True) == (str(member),)
    assert _paths(plan, kind="file", shared=False) == (str(unrelated),)
    assert any("second" in label for label in plan.referrers(str(member)))


def test_confirmed_cleanup_does_not_repeat_preview_or_observe_unselected_files(
    tmp_path, make_job_source, monkeypatch,
):
    from ase2sprkkr_gui.gui.application import run_file_deletion

    one, two, three = (tmp_path / name for name in ("one", "two", "three"))
    for path in (one, two, three):
        path.write_text("data")
    record = _record("run", tmp_path, FileManifest(outputs=OutputFiles(
        tuple(FileEntry(local_path=str(path)) for path in (one, two, three)),
    )))
    reader = _record("reader", tmp_path, FileManifest(input_declarations=(FileEntry(three),)))
    source, store = _source(make_job_source, record, reader)
    plan = source.referenced_file_deletion(record.id)
    assert _paths(plan, kind="file", shared=True) == (str(three),)
    assert plan.host == "cluster"
    confirmed = next(item for item in _observations(plan, kind="file", shared=False) if item["path"] == str(one))
    original = run_file_deletion.remote_file_cleanup
    calls = []

    def observe(kinds, **kwargs):
        calls.append((kinds, kwargs))
        return original(kinds, **kwargs)

    monkeypatch.setattr(run_file_deletion, "remote_file_cleanup", observe)
    selection = plan.confirmed((confirmed["path"],))
    original_manifest = record.files
    _update(store, record, files=replace(original_manifest, outputs=OutputFiles((FileEntry(two),))))
    with pytest.raises(RuntimeError, match="Referenced files changed since confirmation"):
        source.forget(record.id, confirmed=selection)
    assert not calls and one.exists() and two.exists()
    _update(store, record, files=replace(original_manifest, outputs=OutputFiles((FileEntry(one), FileEntry(three)))))
    source.forget(record.id, confirmed=selection)
    assert len(calls) == 1
    assert calls[0][0] == {str(one): "file"}
    assert calls[0][1]["expected"][str(one)] is confirmed
    assert calls[0][1]["require_all"] is True
    assert not one.exists() and two.exists() and three.exists()
    assert source.job(record.id) is None
    with pytest.raises(FileNotFoundError):
        store.get(record.id)
