"""Regression tests for the application-owned project browser entry point."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication
from kkrunner.projects import ProjectRepository

import ase2sprkkr_gui.main as main_module
from ase2sprkkr_gui.main import GuiApplication


class _JobSource:
    history_warning = None

    def __init__(self) -> None:
        self._listeners = []

    def subscribe(self, listener):
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    @staticmethod
    def jobs():
        return ()

    @staticmethod
    def job(_job_id):
        return None

    @staticmethod
    def job_changed(_job_id):
        return None

    @staticmethod
    def refresh():
        return ()


def test_project_browser_lifecycle_belongs_to_application(monkeypatch, tmp_path):
    from PyQt6.QtCore import pyqtSignal
    from PyQt6.QtWidgets import QDialog
    from unittest.mock import Mock

    class Browser(QDialog):
        activeProjectRequested = pyqtSignal(object)
        addResultRequested = pyqtSignal(object)

        def __init__(self, repository, persistent_jobs_controller, *, active_project_id=None):
            super().__init__()
            self.repository = repository
            self.persistent_jobs_controller = persistent_jobs_controller
            self.active_project_id = active_project_id
            self.show = Mock()
            self.raise_ = Mock()
            self.activateWindow = Mock()

        def set_active_project(self, project_id):
            self.active_project_id = project_id

    monkeypatch.setattr(main_module, "ProjectBrowserDialog", Browser)
    repository = ProjectRepository(tmp_path / "projects")
    gui = GuiApplication(recent_files_path=tmp_path / "recent.json",
                         settings_path=tmp_path / "settings.json",
                         persistent_jobs=_JobSource(), project_repository=repository)
    workflow = gui.create_workflow_window()
    assert not gui.controller.result_store.results
    assert workflow._project_browser_button.text() == "Project Browser"
    workflow._project_browser_button.click()
    first = gui._project_browser
    workflow._project_browser_button.click()
    assert gui._project_browser is first
    assert first.repository is repository
    assert first.persistent_jobs_controller is gui.persistent_jobs_controller
    assert first.active_project_id is None
    assert first.testAttribute(main_module.Qt.WidgetAttribute.WA_DeleteOnClose)
    assert first.show.call_count == first.raise_.call_count == first.activateWindow.call_count == 2

    from PyQt6.QtCore import QCoreApplication, QEvent
    first.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert gui._project_browser is None
    workflow._project_browser_button.click()
    second = gui._project_browser
    assert second is not first
    assert second.persistent_jobs_controller is gui.persistent_jobs_controller
    assert second.testAttribute(main_module.Qt.WidgetAttribute.WA_DeleteOnClose)
    assert second.show.call_count == second.raise_.call_count == second.activateWindow.call_count == 1
    workflow.close()


