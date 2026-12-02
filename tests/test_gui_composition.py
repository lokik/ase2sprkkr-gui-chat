"""Composition-root and shared GUI-session regressions."""
import json
import os

import pytest

from ase import Atoms
from ase2sprkkr import TaskResult
from ase2sprkkr.input_parameters.input_parameters import InputParameters

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/ase2sprkkr_gui-test-matplotlib')

from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.main import GuiApplication
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState


def test_composition_root_reuses_one_guided_window_and_shared_state(tmp_path):
    application = QApplication.instance() or QApplication([])
    workspace = WorkspaceState()
    history = tmp_path / "recent.json"
    history.write_text(json.dumps({"recent_files": {"structure": ["/tmp/Fe.cif"], "input": [], "output": []}, "last_recent_kind": "structure"}))
    gui = GuiApplication(workspace=workspace, recent_files_path=history)
    assert gui.controller.parent() is gui
    assert gui.recent_files.parent() is gui
    assert gui.recent_files.paths("structure") == ("/tmp/Fe.cif",)
    workflow = gui.create_workflow_window()
    assert gui.create_workflow_window() is workflow
    assert workflow.controller is gui.controller
    assert workflow.recent_history is gui.recent_files
    from ase2sprkkr_gui.gui.controllers.persistent_jobs import PersistentJobsController
    assert gui.findChildren(PersistentJobsController) == [gui.persistent_jobs_controller]

    from ase2sprkkr_gui.gui.workflow.model import CustomTask, WorkflowSection
    assert CustomTask() in (
        action.command for action in workflow.workflow_plan.group(WorkflowSection.CUSTOM).actions
    )
    gui.controller.replace_structure(
        Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True)
    )
    application.processEvents()
    assert workflow.controller.atoms is gui.controller.atoms
    assert workspace.structure.value.atoms is gui.controller.atoms
    from ase2sprkkr_gui.gui.workflow.model import RunTask
    assert RunTask("scf") in [action.command for action in workflow.workflow_plan.group(WorkflowSection.CALCULATE).actions]
    assert workflow._load_input_button.text() == "Load Input File"
    assert "Custom calculation" in [
        action.title for action in workflow.workflow_plan.group(WorkflowSection.CUSTOM).actions
    ]
    workflow.close()


@pytest.mark.parametrize("session", [False, True])
def test_workspace_result_window_routes_to_shared_controller(monkeypatch, tmp_path, session):
    from dataclasses import replace
    from types import SimpleNamespace
    from kkrunner import RunFileState, RunState
    from kkrunner.runs import RunRecord
    from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJob

    gui = GuiApplication(recent_files_path=tmp_path / "recent.json",
                         settings_path=tmp_path / "settings.json")
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    record = SimpleNamespace(result=result, persistent_ref=None)
    opened = []
    looked_up = []
    if session:
        run = RunRecord.new(directory=tmp_path, detached=True,
                            metadata={"ase2sprkkr": {"task": "DOS"}})
        run = gui.session_store.save(replace(
            run, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0,
            execution=run.execution.submitted("native-42"),
        ))
        result.run_record = run
        job = PersistentJob.from_run_record(run)
        monkeypatch.setattr(gui.persistent_jobs, "job", lambda key: looked_up.append(key) or job)
    monkeypatch.setattr(gui.controller.result_store, "result", lambda _id: record)
    monkeypatch.setattr(gui.persistent_jobs_controller, "open_result_window",
                        lambda key, parent, **kwargs: opened.append((key, kwargs)))
    gui._show_result_window(42)
    if session:
        assert looked_up == ["session/" + run.id]
        assert opened == [("session/" + run.id, {})]
    else:
        assert not looked_up
        assert opened == [(42, {"record": record})]
