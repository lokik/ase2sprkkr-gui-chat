"""Recompute a historical result as a detached run, never a workspace input edit."""
from __future__ import annotations

import pytest

from types import SimpleNamespace

from ase import Atoms
from ase2sprkkr.input_parameters.input_parameters import InputParameters

from ase2sprkkr_gui.gui.flows import calculation as calculation_flow


def _controller(record, replacements):
    def replace(parameters, **kwargs):
        replacements.append((parameters, kwargs))
        raise AssertionError("Recompute must not publish input parameters to workspace")

    return SimpleNamespace(
        result_store=SimpleNamespace(result=lambda result_id: record),
        directory="calculation",
        structure_generation=object(),
        input_parameters_generation=object(),
        structure_id=13,
        state_id=29,
        restarted=False,
        atoms=Atoms("Fe"),
        input_parameters=InputParameters.create("SCF"),
        replace_input_parameters=replace,
        reusable_potential_version=lambda: None,
    )


def _assert_detached_request(calls, controller, recent_files, parent, edited,
                             *, task, project_repository=None):
    assert len(calls) == 1
    actual_controller, actual_files, actual_parent, options = calls[0]
    assert actual_controller is controller
    assert actual_files is recent_files
    assert actual_parent is parent
    assert options["position_like_window"] == "expert-input"
    assert options["track_launch_monitor"] is None
    assert options["project_repository"] is project_repository
    assert set(options) == {
        "position_like_window", "track_launch_monitor",
        "project_repository", "request_override",
    }

    request = options["request_override"]
    assert request.atoms is controller.atoms
    assert request.structure_id == controller.structure_id
    assert request.state_id == controller.state_id
    assert request.directory == (controller.directory or "")
    assert request.restart_scf == controller.restarted
    assert request.reusable_potential_version is None
    assert request.input_parameters is not edited
    assert request.input_parameters is not controller.input_parameters
    assert request.input_parameters.task_name.lower() == task
    return request


@pytest.mark.parametrize("effective_task", ["torque", "spleed"])
@pytest.mark.parametrize("stale", [False, True])
def test_expert_recompute_uses_effective_task_and_checks_structure_revision(monkeypatch, effective_task, stale):
    definition = "TORQUE" if effective_task == "torque" else "ARPES"
    historical = InputParameters.create(definition)
    if effective_task == "spleed":
        historical.TASK.TASK = "SPLEED"
    assert historical.task_name.lower() == effective_task
    edited = historical.copy(copy_values=True)
    record = SimpleNamespace(task_name=effective_task, input_parameters=historical)
    replacements = []
    controller = _controller(record, replacements)
    controller.directory = None
    generation = controller.input_parameters_generation
    workspace_input = controller.input_parameters
    parent, recent, projects = object(), object(), object()
    editor_calls, launch_calls, messages = [], [], []

    def edit(parameters, *, parent, atoms, directory, recent_files):
        assert directory == controller.directory
        editor_calls.append((parameters, parent, atoms, recent_files))
        if stale:
            controller.structure_generation = object()
        return edited

    launched = object()

    def run(controller_arg, recent_files, parent, **kwargs):
        launch_calls.append((controller_arg, recent_files, parent, kwargs))
        return launched

    monkeypatch.setattr(calculation_flow, "edit_input_parameters", edit)
    monkeypatch.setattr(calculation_flow, "GuidedInputParametersDialog",
                        lambda *a, **kw: pytest.fail("Effective task must use Expert"))
    monkeypatch.setattr(calculation_flow, "run_calculation", run)
    monkeypatch.setattr(calculation_flow.QMessageBox, "warning",
                        lambda _parent, title, message: messages.append((title, message)))
    result = calculation_flow.recompute_result(controller, recent, parent, 17, project_repository=projects)
    assert len(editor_calls) == 1
    parameters, editor_parent, atoms, editor_recent = editor_calls[0]
    assert parameters is not historical
    assert parameters.definition_name.upper() == definition
    assert parameters.task_name.lower() == effective_task
    assert (editor_parent, atoms, editor_recent) == (parent, controller.atoms, recent)
    if stale:
        assert result is None
        assert messages[0][0] == "Structure Changed"
        assert not launch_calls
    else:
        assert result is launched
        request = _assert_detached_request(launch_calls, controller, recent, parent, edited,
                                          task=effective_task, project_repository=projects)
        assert request.input_parameters is not historical
        assert request.input_parameters.definition_name.upper() == definition
    assert replacements == []
    assert controller.input_parameters is workspace_input
    assert controller.input_parameters_generation is generation


