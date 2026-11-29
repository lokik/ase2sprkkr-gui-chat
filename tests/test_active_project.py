"""Tests for active-project ownership of newly created persistent runs."""
from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QApplication, QWidget
from kkrunner.projects import ProjectRepository

from ase2sprkkr_gui.gui.controllers.persistent_jobs import PersistentJobsController
from ase2sprkkr_gui.gui.dialogs.project_browser import ProjectBrowserDialog
from ase2sprkkr_gui.main import GuiApplication


class _JobSource:
    history_warning = None

    def __init__(self):
        self.changed = []
        self._listeners = []
        self._jobs = {}

    def subscribe(self, listener):
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def jobs(self):
        return tuple(self._jobs.values())

    def job(self, job_id):
        return self._jobs.get(str(job_id))

    def job_changed(self, job_id):
        self.changed.append(str(job_id))
        return self._jobs.get(str(job_id))

    @staticmethod
    def refresh():
        return ()


class _LaunchWindow(QWidget):
    persistentJobChanged = pyqtSignal(str)
    conflictJobChanged = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.execution_context = None

    def set_execution_context(self, manager, *, project_id=None):
        self.execution_context = (manager, project_id)


def test_active_project_is_explicit_not_current_browser_selection(tmp_path):
    _application = QApplication.instance() or QApplication([])
    repository = ProjectRepository(tmp_path / "projects")
    first = repository.create("First")
    second = repository.create("Second")
    source = _JobSource()
    dialog = ProjectBrowserDialog(repository, PersistentJobsController(source))
    dialog.show()
    deadline = time.monotonic() + 5
    while not dialog._initial_load_complete and time.monotonic() < deadline:
        _application.processEvents()
        time.sleep(0.002)
    assert dialog._initial_load_complete
    requested = []
    dialog.activeProjectRequested.connect(requested.append)

    dialog.set_active_project(first.id)
    assert dialog.active_project_id == first.id
    assert dialog.active_project_label.text() == "First"

    # Browsing another project does not silently change calculation ownership.
    second_item = dialog.project_tree.topLevelItem(1)
    assert second_item.text(0) == "Second"
    dialog.project_tree.setCurrentItem(second_item)
    assert dialog.active_project_id == first.id
    assert requested == []

    dialog.set_active_project_button.click()
    assert requested == [second.id]
    dialog.close()


def test_setting_active_project_does_not_read_repository(tmp_path, monkeypatch):
    _application = QApplication.instance() or QApplication([])
    repository = ProjectRepository(tmp_path / "projects")
    project = repository.create("Project")
    source = _JobSource()
    gui = GuiApplication(
        recent_files_path=tmp_path / "recent.json",
        settings_path=tmp_path / "settings.json",
        persistent_jobs=source,
        project_repository=repository,
    )

    def unexpected_lookup(_project_id):
        raise AssertionError("active-project selection must not read the repository")

    monkeypatch.setattr(repository, "project", unexpected_lookup)
    gui.set_active_project(project.id)

    assert gui.active_project_id == project.id


def test_launch_captures_active_project_before_later_selection_change(tmp_path):
    _application = QApplication.instance() or QApplication([])
    repository = ProjectRepository(tmp_path / "projects")
    launch_project = repository.create("Launch")
    later_project = repository.create("Later")
    source = _JobSource()
    gui = GuiApplication(
        recent_files_path=tmp_path / "recent.json",
        settings_path=tmp_path / "settings.json",
        persistent_jobs=source,
        project_repository=repository,
    )
    gui.set_active_project(launch_project.id)
    monitor_window = _LaunchWindow()
    monitor_window.launch_project_id = launch_project.id

    gui._track_launch_monitor(monitor_window)
    captured_manager, captured_project = monitor_window.execution_context

    gui.set_active_project(later_project.id)

    assert captured_manager is gui.execution_manager
    assert captured_manager.project_repository is repository
    assert captured_manager.store.directory == repository.directory.parent / "projects_runs"
    assert captured_project == launch_project.id
    assert gui.active_project_id == later_project.id
    monitor_window.close()


def test_monitor_uses_project_selected_for_launch_instead_of_active_one(tmp_path):
    _application = QApplication.instance() or QApplication([])
    repository = ProjectRepository(tmp_path / "projects")
    active = repository.create("Active")
    chosen = repository.create("Chosen")
    gui = GuiApplication(
        recent_files_path=tmp_path / "recent.json",
        settings_path=tmp_path / "settings.json",
        persistent_jobs=_JobSource(),
        project_repository=repository,
    )
    gui.set_active_project(active.id)
    monitor = _LaunchWindow()
    monitor.launch_project_id = chosen.id

    gui._track_launch_monitor(monitor)
    assert monitor.execution_context == (gui.execution_manager, chosen.id)
    assert gui.active_project_id == active.id
    monitor.close()


def test_monitor_respects_explicit_unassigned_selection(tmp_path):
    _application = QApplication.instance() or QApplication([])
    repository = ProjectRepository(tmp_path / "projects")
    active = repository.create("Active")
    gui = GuiApplication(
        recent_files_path=tmp_path / "recent.json",
        settings_path=tmp_path / "settings.json",
        persistent_jobs=_JobSource(),
        project_repository=repository,
    )
    gui.set_active_project(active.id)
    monitor = _LaunchWindow()
    monitor.launch_project_id = None
    gui._track_launch_monitor(monitor)
    assert monitor.execution_context == (gui.session_manager, None)
    assert monitor in gui.persistent_jobs_controller.monitor_windows()
    assert gui.active_project_id == active.id
    monitor.close()
