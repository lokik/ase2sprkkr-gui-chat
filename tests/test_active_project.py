"""Tests for active-project ownership of newly created persistent runs."""
from __future__ import annotations

import pytest

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QWidget
from kkrunner.projects import ProjectRepository

from ase2sprkkr_gui.main import GuiApplication


from gui_test_support import JobSource


class _LaunchWindow(QWidget):
    persistentJobChanged = pyqtSignal(str)
    conflictJobChanged = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.execution_context = None

    def set_execution_context(self, manager, *, project_id=None):
        self.execution_context = (manager, project_id)


def test_launch_uses_explicit_project_or_session_and_preserves_captured_context(tmp_path, monkeypatch):
    repository = ProjectRepository(tmp_path / "projects")
    active = repository.create("Active")
    chosen = repository.create("Chosen")
    gui = GuiApplication(
        recent_files_path=tmp_path / "recent.json",
        settings_path=tmp_path / "settings.json",
        persistent_jobs=JobSource(()),
        project_repository=repository,
    )

    def unexpected_lookup(_project_id):
        pytest.fail("active-project selection must not read the repository")

    with monkeypatch.context() as patch:
        patch.setattr(repository, "project", unexpected_lookup)
        gui.set_active_project(active.id)
    assert gui.active_project_id == active.id

    monitor = _LaunchWindow()
    monitor.launch_project_id = chosen.id
    gui._track_launch_monitor(monitor)
    assert monitor.execution_context == (gui.execution_manager, chosen.id)
    assert gui.active_project_id == active.id
    manager, _ = monitor.execution_context
    assert manager.project_repository is repository
    assert manager.store is repository.run_store
    assert manager.store.directory == repository.directory.parent / "projects_runs"

    later = repository.create("Later")
    gui.set_active_project(later.id)
    assert monitor.execution_context == (manager, chosen.id)
    monitor.close()

    session_monitor = _LaunchWindow()
    session_monitor.launch_project_id = None
    gui._track_launch_monitor(session_monitor)
    assert session_monitor.execution_context == (gui.session_manager, None)
    assert session_monitor in gui.persistent_jobs_controller.monitor_windows()
    assert gui.active_project_id == later.id
    session_monitor.close()
