"""Guided task parameters belong to the calculation, not to the workspace."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from ase import Atoms
from ase2sprkkr import InputParameters

from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedTaskUnavailable
from ase2sprkkr_gui.gui.flows import calculation as calculation_flow


@pytest.mark.parametrize("with_expert_document, task, restart, outcome", [
    (False, "dos", False, "success"), (True, "dos", False, "success"),
    (False, "dos", False, "stale"), (False, "scf", True, "success"),
    (False, "scf", False, "unavailable"), (False, "scf", False, "launch-error"),
    (False, "scf", False, "no-directory"),
])
def test_guided_configuration_preserves_workspace_and_handles_setup_outcomes(
    monkeypatch, tmp_path, with_expert_document, task, restart, outcome,
):
    expert = InputParameters.create("SCF") if with_expert_document else None
    controller = WorkspaceController(WorkspaceState(
        atoms=Atoms("Fe", cell=[2.8, 2.8, 2.8], pbc=True),
        input_parameters=expert, directory=None if outcome == "no-directory" else str(tmp_path),
    ))
    baseline, dirty = controller.input_parameters_generation, controller.has_unsaved_input_parameters
    state_id, generation = controller.state_id, controller.structure_generation
    params = InputParameters.create(task)
    captured, messages = {}, []

    def edit(*_args, **_kwargs):
        if outcome == "unavailable":
            raise GuidedTaskUnavailable("SCF backend task could not be loaded")
        if outcome == "stale":
            controller.replace_structure(Atoms("Cu", cell=[3, 3, 3], pbc=True))
        return params

    def run(*_args, **kwargs):
        if outcome == "launch-error":
            raise ImportError("programming error after task setup")
        captured.update(kwargs)
        return "monitor"

    monkeypatch.setattr(calculation_flow, "select_guided_input_parameters", edit)
    monkeypatch.setattr(calculation_flow, "run_calculation", run)
    for method in ("warning", "critical"):
        monkeypatch.setattr(calculation_flow.QMessageBox, method,
                            lambda _parent, title, text: messages.append((title, text)))
    monkeypatch.setattr(calculation_flow, "choose_working_directory",
                        lambda *a, **kw: pytest.fail("Directory selection must follow input editing"))
    recent = RecentFiles(tmp_path / "recent.json")

    def launch():
        return calculation_flow.configure_and_run_task(
            controller, recent, None, task, dataset_default_mode="auto", restart_scf=restart,
        )

    if outcome == "success" and task == "dos":
        with monkeypatch.context() as patch:
            patch.setattr(calculation_flow, "select_guided_input_parameters", lambda *a, **kw: None)
            assert launch() is None and not captured
            assert controller.input_parameters is expert
            assert controller.input_parameters_generation == baseline
    if outcome == "launch-error":
        with pytest.raises(ImportError, match="programming error after task setup"):
            launch()
        assert not captured and not messages
    elif outcome == "unavailable":
        assert launch() is None and not captured
        assert messages == [("Task Unavailable", "SCF backend task could not be loaded")]
    elif outcome == "stale":
        assert launch() is None and not captured
        assert [title for title, _ in messages] == ["Structure Changed"]
    else:
        assert launch() == "monitor" and not messages
        if outcome == "no-directory":
            assert controller.directory is None
        request = captured["request_override"]
        assert request.atoms is controller.atoms
        assert request.state_id == state_id == controller.state_id
        assert request.input_parameters is params
        assert request.input_parameters.task_name.lower() == task
        assert request.restart_scf is restart
        assert controller.structure_generation == generation
        assert not controller.restarted
    assert controller.input_parameters is expert
    assert controller.input_parameters_generation == baseline
    assert controller.has_unsaved_input_parameters is dirty
