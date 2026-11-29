"""Directory import and project association regressions."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication
from kkrunner.projects import ProjectRepository

from ase2sprkkr_gui.gui.application.imported_project_results import assign, assignments
from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.flows import files as file_flows


def _app():
    return QApplication.instance() or QApplication([])


def test_imported_result_project_assignment_persists(tmp_path):
    repo = ProjectRepository(tmp_path / "projects")
    project = repo.create("Experiment")
    path = tmp_path / "run.out"
    path.write_text("test")
    record = SimpleNamespace(output_path=path, output_version=None)
    assert assign(repo, [record], project.id) == 1
    assert list(assignments(ProjectRepository(tmp_path / "projects")).values()) == [
        project.id
    ]


def test_concurrent_import_assignments_keep_both_references(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ase2sprkkr_gui.gui.application import imported_project_results as refs

    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Concurrent imports")
    records = [SimpleNamespace(output_path=tmp_path / name, output_version=None)
               for name in ("one.out", "two.out")]
    first_read, second_read, release = Event(), Event(), Event()
    read = refs.assignments

    def pause_first_read(repo):
        values = read(repo)
        if not first_read.is_set():
            first_read.set()
            assert release.wait(5)
        else:
            second_read.set()
        return values

    monkeypatch.setattr(refs, "assignments", pause_first_read)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(refs.assign, projects, records[:1], project.id)
        assert first_read.wait(5)
        second = pool.submit(refs.assign, projects, records[1:], project.id)
        try:
            assert not second_read.wait(0.1), "A concurrent writer read an uncommitted snapshot"
        finally:
            release.set()
        assert first.result(timeout=5) == second.result(timeout=5) == 1
    assert len(read(projects)) == 2


def test_stale_import_move_leaves_all_associations_unchanged(tmp_path):
    import pytest

    from ase2sprkkr_gui.gui.application import imported_project_results as refs

    projects = ProjectRepository(tmp_path / "projects")
    first, second = projects.create("First"), projects.create("Second")
    records = [SimpleNamespace(output_path=tmp_path / name, output_version=None)
               for name in ("one.out", "two.out")]
    refs.assign(projects, records, first.id)
    identities = [refs.reference_id(refs.result_key(record)) for record in records]
    refs.reassign_references(projects, identities[:1], second.id,
                             expected_project_ids={identities[0]: first.id})
    before = refs.assignments(projects)
    with pytest.raises(ValueError, match="assignment changed"):
        refs.reassign_references(projects, identities, None,
                                 expected_project_ids=dict.fromkeys(identities, first.id))
    assert refs.assignments(projects) == before


def test_directory_import_skips_unparseable_files_and_keeps_workspace(
    tmp_path, monkeypatch,
):
    _application = _app()
    controller = WorkspaceController()
    history = RecentFiles(tmp_path / "recent.json")
    folder = tmp_path / "results"
    folder.mkdir()
    for name in ("b.out", "a.out", "broken.out", "notes.log"):
        (folder / name).write_text(name)
    seen = []

    def fake_load(path, *, cache=None):
        seen.append(path.name)
        if path.name == "broken.out":
            raise ValueError("not an SPR-KKR output")
        return LoadedResult(
            result=SimpleNamespace(), output_path=path, potential_path=None,
            atoms=None, potential_error=None, directory=str(folder),
        )

    adopted = []
    monkeypatch.setattr(file_flows, "load_result_file", fake_load)
    monkeypatch.setattr(
        file_flows, "run_modal_task",
        lambda parent, task, **kwargs: kwargs["on_success"](task()),
    )

    def adopt(loaded, *, select_result):
        adopted.append((loaded.output_path.name, select_result))
        return SimpleNamespace(potential_path=None, potential_error=None)

    monkeypatch.setattr(controller, "adopt_external_result", adopt)
    warnings = []
    monkeypatch.setattr(file_flows.QMessageBox, "warning",
                        lambda _parent, _title, detail: warnings.append(detail))
    monkeypatch.setattr(file_flows.QMessageBox, "information", lambda *a, **kw: None)
    directory_before = controller.directory

    imported = file_flows.load_output_directory(controller, history, folder, None)

    assert [path.name for path in imported] == ["a.out", "b.out"]
    assert seen == ["a.out", "b.out", "broken.out"]
    assert len(warnings) == 1 and "broken.out" in warnings[0]
    assert "notes.log" not in warnings[0]
    assert adopted == [("a.out", False), ("b.out", True)]
    assert controller.directory == directory_before


def test_assigning_tracked_result_moves_existing_run_without_imported_duplicate(
    tmp_path, monkeypatch,
):
    from PyQt6.QtWidgets import QDialog, QMessageBox
    from ase2sprkkr_gui.gui.dialogs.assign_results import (
        AssignResultsDialog, assign_results_to_project,
    )

    _application = _app()
    projects = ProjectRepository(tmp_path / "projects")
    source_project = projects.create("Old")
    target = projects.create("Target")
    record = SimpleNamespace(persistent_ref="run-1", output_path=tmp_path / "run.out")
    result_store = SimpleNamespace(result=lambda result_id: record)
    job = SimpleNamespace(project_id=source_project.id, imported_path=None)
    calls = []
    run_source = SimpleNamespace(
        job=lambda ref: job if ref == "run-1" else None,
        reassign_runs=lambda *args, **kw: calls.append((args, kw)),
    )

    def choose_target(dialog):
        dialog.project.setCurrentIndex(dialog.project.findData(target.id))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(AssignResultsDialog, "exec", choose_target)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    assert assign_results_to_project(
        projects, result_store, (1,), run_source=run_source
    )
    assert len(calls) == 1
    assert calls[0][0] == (projects, ("run-1",), target.id)
    assert calls[0][1]["expected_project_ids"] == {"run-1": source_project.id}
    assert assignments(projects) == {}


def test_cancelled_assignment_reloads_open_project_browser(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QDialog, QInputDialog
    from ase2sprkkr_gui.gui.dialogs.assign_results import AssignResultsDialog
    from ase2sprkkr_gui.main import GuiApplication

    application = _app()
    projects = ProjectRepository(tmp_path / "projects")
    snapshots = []
    job_reloads = []
    record = SimpleNamespace(persistent_ref=None, output_path=tmp_path / "result.out")
    app = SimpleNamespace(
        projects=projects,
        controller=SimpleNamespace(result_store=SimpleNamespace(result=lambda _: record)),
        persistent_jobs=SimpleNamespace(reload=lambda: job_reloads.append(True)),
        _project_browser=SimpleNamespace(reload_projects=lambda: snapshots.append(projects.projects())),
    )

    def create_and_cancel(dialog):
        dialog._new_project()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QInputDialog, "getText", lambda *args: ("New project", True))
    monkeypatch.setattr(AssignResultsDialog, "exec", create_and_cancel)
    GuiApplication._assign_results_to_project(app, (1,), None)

    assert len(snapshots) == 1
    assert [project.name for project in snapshots[0]] == ["New project"]
    assert job_reloads == []


def test_project_browser_file_import_uses_existing_output_loader(
    tmp_path, monkeypatch,
):
    from PyQt6.QtWidgets import QFileDialog, QWidget
    from ase2sprkkr_gui.main import GuiApplication

    _application = _app()
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Experiment")
    output = tmp_path / "old-output.out"
    output.write_text("stored output")
    record = SimpleNamespace(output_path=output, output_version=None)
    loaded_calls, reloaded = [], []
    browser = QWidget()
    app = SimpleNamespace(
        _project_browser=browser, projects=projects, recent_files=object(),
        controller=SimpleNamespace(
            result_store=SimpleNamespace(results=(record,)),
        ),
        persistent_jobs=SimpleNamespace(reload=lambda: reloaded.append(True)),
    )
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName",
        lambda *args: (str(output), "SPR-KKR Output Files"),
    )
    monkeypatch.setattr(
        file_flows, "load_output",
        lambda controller, recent, filename, parent: loaded_calls.append(filename) or True,
    )
    GuiApplication._add_result_to_project(app, project.id)

    assert loaded_calls == [str(output)]
    assert list(assignments(projects).values()) == [project.id]
    assert reloaded == [True]
    browser.close()


def test_import_assignment_propagates_failed_directory_barrier(tmp_path, monkeypatch):
    import pytest

    from kkrunner.support import durability
    from ase2sprkkr_gui.gui.application import imported_project_results as refs

    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Durable association")
    record = SimpleNamespace(output_path=tmp_path / "run.out", output_version=None)
    syncs = 0
    actual_fsync = durability.fsync_directory

    def fail_second_sync(directory):
        nonlocal syncs
        syncs += 1
        if syncs == 2:
            raise OSError("directory fsync failed")
        return actual_fsync(directory)

    monkeypatch.setattr(durability, "fsync_directory", fail_second_sync)
    with pytest.raises(OSError, match="directory fsync failed"):
        refs.assign(projects, [record], project.id)

    # The rename has happened, but its crash durability was not confirmed.
    assert list(refs.assignments(projects).values()) == [project.id]
    monkeypatch.setattr(durability, "fsync_directory", actual_fsync)
    assert refs.assign(projects, [record], project.id) == 1
