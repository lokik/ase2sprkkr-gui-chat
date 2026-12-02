"""Recompute historical settings without replacing workspace input parameters."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from ase import Atoms
from ase2sprkkr.input_parameters.input_parameters import InputParameters

from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.flows import calculation as calculation_flow


def _controller(monkeypatch, historical, directory=None):
    controller = WorkspaceController(WorkspaceState(
        atoms=Atoms("Fe", cell=(3, 3, 3), pbc=True),
        input_parameters=InputParameters.create("SCF"),
        directory=directory,
    ))
    monkeypatch.setattr(controller.result_store, "result", lambda _: SimpleNamespace(input_parameters=historical))
    monkeypatch.setattr(controller, "replace_input_parameters",
                        lambda *a, **k: pytest.fail("Recompute must not publish workspace inputs"))
    return controller


@pytest.mark.parametrize("definition, task, directory", [
    ("TORQUE", "torque", None), ("ARPES", "spleed", "calculation"),
])
def test_expert_recompute_preserves_workspace_and_effective_task(monkeypatch, definition, task, directory):
    historical = InputParameters.create(definition)
    if definition.lower() != task:
        historical.TASK.TASK = task.upper()
    edited = historical.copy(copy_values=True)
    controller = _controller(monkeypatch, historical, directory)
    workspace_input, generation = controller.input_parameters, controller.input_parameters_generation
    parent, recent_files, project_repository, launched = object(), object(), object(), object()

    def edit(parameters, **kwargs):
        assert parameters is not historical
        assert parameters.definition_name.upper() == definition
        assert parameters.task_name.lower() == task
        assert kwargs == dict(parent=parent, atoms=controller.atoms, directory=directory, recent_files=recent_files)
        return edited

    def run(current, recent, window, **kwargs):
        assert (current, recent, window) == (controller, recent_files, parent)
        assert kwargs["position_like_window"] == "expert-input"
        assert kwargs["project_repository"] is project_repository
        request = kwargs["request_override"]
        assert request.atoms is controller.atoms
        assert request.state_id == controller.state_id
        assert request.directory == (directory or "")
        assert request.input_parameters is not edited
        assert request.input_parameters is not workspace_input
        assert request.input_parameters.definition_name.upper() == definition
        assert request.input_parameters.task_name.lower() == task
        assert not request.restart_scf
        assert request.reusable_potential_version is None
        return launched

    monkeypatch.setattr(calculation_flow, "edit_input_parameters", edit)
    monkeypatch.setattr(calculation_flow, "GuidedInputParametersDialog",
                        lambda *a, **k: pytest.fail("Expected Expert editor"))
    monkeypatch.setattr(calculation_flow, "run_calculation", run)
    assert calculation_flow.recompute_result(controller, recent_files, parent, 17,
                                             project_repository=project_repository) is launched
    assert controller.input_parameters is workspace_input
    assert controller.input_parameters_generation == generation


def test_expert_recompute_rejects_stale_structure_before_launch(monkeypatch):
    historical = InputParameters.create("TORQUE")
    controller = _controller(monkeypatch, historical)
    messages = []

    def edit(*a, **k):
        controller.replace_structure(Atoms("Cu", cell=(3, 3, 3), pbc=True))
        return historical.copy(copy_values=True)

    monkeypatch.setattr(calculation_flow, "edit_input_parameters", edit)
    monkeypatch.setattr(calculation_flow.QMessageBox, "warning",
                        lambda _parent, title, message: messages.append(title))
    monkeypatch.setattr(calculation_flow, "run_calculation",
                        lambda *a, **k: pytest.fail("Stale structure must not be submitted"))
    assert calculation_flow.recompute_result(controller, object(), None, 19) is None
    assert messages == ["Structure Changed"]
