"""Shared pytest fixtures for GUI tests."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ase2sprkkr_gui-test-matplotlib")

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="session", autouse=True)
def _qt_application() -> QApplication:
    """Keep the process-wide Qt application alive for the whole test session."""
    application = QApplication.instance() or QApplication([])
    return application


@pytest.fixture(autouse=True)
def _isolated_default_project_repository(tmp_path, monkeypatch):
    from kkrunner.projects import ProjectRepository
    from ase2sprkkr_gui import main

    monkeypatch.setattr(main, "default_project_repository",
                        lambda: ProjectRepository(tmp_path / "default-projects"))


@pytest.fixture
def application(_qt_application):
    return _qt_application


@pytest.fixture(autouse=True)
def _cleanup_qt_widgets(_qt_application: QApplication):
    """Destroy top-level widgets deterministically between GUI tests.

    PyQt wrappers can participate in Python reference cycles even though Qt owns
    their underlying QObject tree. Leaving top-level widgets for cyclic GC can
    therefore run Qt destruction at an arbitrary point in a later test. Queue
    deletion while the session QApplication is certainly alive and flush only
    deferred-delete events; dispatching arbitrary queued GUI callbacks here can
    invoke slots on a partially destroyed widget tree.
    """
    yield

    # Cleanup is destruction, not a user-initiated close: closeEvent may
    # open a modal confirmation even on an already rejected, hidden dialog.
    for widget in QApplication.topLevelWidgets():
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def native_embedded_potentials(tmp_path):
    """Independent genuine host/CLUPOT files, freshly copied for each test."""
    from pathlib import Path
    from shutil import copyfile

    import ase2sprkkr

    examples = Path(ase2sprkkr.__file__).parent / "potentials" / "examples"
    host, cluster = tmp_path / "host.pot", tmp_path / "cluster.pot"
    copyfile(examples / "Fe3CoFe3.host.pot", host)
    copyfile(examples / "Fe3CoFe3.clu.pot", cluster)
    return host, cluster



@pytest.fixture
def make_job_source(tmp_path):
    """Supply real session and project dependencies for job source tests."""
    from kkrunner import MemoryRunStore, RunManager
    from kkrunner.projects import ProjectRepository
    from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJobSource

    def make(manager, *, projects=None, session_manager=None):
        return PersistentJobSource(
            manager,
            projects=projects if projects is not None else ProjectRepository(tmp_path / "source-projects"),
            session_manager=session_manager if session_manager is not None else RunManager(MemoryRunStore()),
        )
    return make


@pytest.fixture
def native_output_result():
    """A synthetic parsed native result with a captured OUT manifest, not a GUI operation."""
    from ase2sprkkr import TaskResult
    from kkrunner.files import FileManifest
    from kkrunner.files.availability import capture_local_manifest

    def make(path, task="SCF"):
        result = TaskResult(None, None, path.parent, output_file=path, task_name=task)
        result.produces_potential = task.upper() == "SCF"
        result.file_manifest = capture_local_manifest(FileManifest.from_declarations(output_file=path))
        return result

    return make


@pytest.fixture
def captured_run_windows(monkeypatch):
    from ase2sprkkr_gui.gui.flows import calculation
    calls = []

    class Window:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def show(self):
            self.shown = True

        def start(self):
            assert self.shown
            self.started = True

    monkeypatch.setattr(calculation, "SprkkrRunWindow", Window)
    return calls


@pytest.fixture
def finished_project_run(tmp_path):
    """Persist native input and output with an authoritative completed manifest."""
    from dataclasses import replace
    from kkrunner import RunFileState, RunManager, RunState
    from kkrunner.files import FileManifest
    from kkrunner.files.availability import capture_local_manifest
    from kkrunner.projects import ProjectRepository
    from kkrunner.runs import RunRecord

    def make(parameters, dataset, output_text, metadata, *, output_files=(), **execution):
        parameters.CONTROL.DATASET = dataset
        input_path, output_path = (tmp_path / f"{dataset}{suffix}" for suffix in (".inp", ".out"))
        with input_path.open("w") as stream:
            parameters.save_to_file(stream, validate=False)
        output_path.write_text(output_text)
        projects = ProjectRepository(tmp_path / "projects")
        project = projects.create("Test")
        manager = RunManager(project_repository=projects)
        files = capture_local_manifest(FileManifest.from_declarations(
            directory=tmp_path, input_file=input_path, output_file=output_path,
            output_files=output_files,
        ))
        run = RunRecord.new(directory=tmp_path, project_id=project.id, files=files,
                            metadata={"ase2sprkkr": metadata}, processing_required=True, **execution)
        return manager, projects, manager.store.save(replace(
            run, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSED, return_code=0))
    return make
