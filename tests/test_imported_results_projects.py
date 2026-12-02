"""Directory import and project association regressions."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication
from kkrunner.projects import ProjectRepository
from kkrunner.files import FileManifest
from kkrunner.files.availability import capture_local_manifest

from ase2sprkkr_gui.gui.application.imported_project_results import assign, assignments
from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.flows import files as file_flows


def _app():
    return QApplication.instance() or QApplication([])


def _record(path):
    if not path.exists():
        path.write_text("external output")
    files = capture_local_manifest(FileManifest.from_declarations(directory=path.parent, output_file=path))
    return SimpleNamespace(output_path=path, files=files, persistent_ref=None)


def test_concurrent_import_assignments_keep_both_references(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ase2sprkkr_gui.gui.application import imported_project_results as refs

    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Concurrent imports")
    records = [_record(tmp_path / name)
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
    assert read(ProjectRepository(tmp_path / "projects")) == {
        refs.result_key(record): (project.id, record.files) for record in records
    }
    import pytest
    destination = projects.create("Second")
    keys = [refs.result_key(record) for record in records]
    refs.reassign_references(projects, destination.id, expected_project_ids={keys[0]: project.id})
    before = read(projects)
    with pytest.raises(ValueError, match="assignment changed"):
        refs.reassign_references(projects, None, expected_project_ids=dict.fromkeys(keys, project.id))
    assert read(projects) == before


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
    output = tmp_path / "imported.out"
    output.touch()
    external = _record(output)
    result_store = SimpleNamespace(result={1: record, 2: external}.__getitem__)
    job = SimpleNamespace(project_id=source_project.id, imported_path=None)
    calls = []
    run_source = SimpleNamespace(
        job=lambda ref: job if ref == "run-1" else None,
        reassign_runs=lambda *args, **kw: calls.append((args, kw)),
        reload_imports=lambda: calls.append("imports"),
    )

    def choose_target(dialog):
        dialog.project.setCurrentIndex(dialog.project.findData(target.id))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(AssignResultsDialog, "exec", choose_target)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    assert assign_results_to_project(
        projects, result_store, (1, 2), run_source=run_source
    )
    assert calls == [((target.id,), {"expected_project_ids": {"run-1": source_project.id}}), "imports"]
    assert list(assignments(projects).values()) == [(target.id, external.files)]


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
    record = _record(output)
    loaded_calls, reloaded = [], []
    browser = QWidget()
    app = SimpleNamespace(
        _project_browser=browser, projects=projects, recent_files=object(),
        controller=SimpleNamespace(
            result_store=SimpleNamespace(results=(record,)),
        ),
        persistent_jobs=SimpleNamespace(reload_imports=lambda: reloaded.append(True)),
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
    assert list(assignments(projects).values()) == [(project.id, record.files)]
    assert reloaded == [True]
    browser.close()

