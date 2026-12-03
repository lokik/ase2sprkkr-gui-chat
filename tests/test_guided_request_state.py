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
from ase2sprkkr_gui.gui.flows import calculation as calculation_flow


@pytest.mark.parametrize("with_expert_document, task, restart, stale", [
    (False, "dos", False, False), (True, "dos", False, False),
    (False, "dos", False, True), (False, "scf", True, False),
])
def test_guided_configuration_preserves_workspace_and_rejects_stale_structure(
    monkeypatch, tmp_path, with_expert_document, task, restart, stale,
):
    expert = InputParameters.create("SCF") if with_expert_document else None
    controller = WorkspaceController(WorkspaceState(
        atoms=Atoms("Fe", cell=[2.8, 2.8, 2.8], pbc=True),
        input_parameters=expert, directory=str(tmp_path),
    ))
    baseline, dirty = controller.input_parameters_generation, controller.has_unsaved_input_parameters
    state_id, generation = controller.state_id, controller.structure_generation
    params = InputParameters.create(task)
    captured, messages = {}, []

    def edit(*_args, **_kwargs):
        if stale:
            controller.replace_structure(Atoms("Cu", cell=[3, 3, 3], pbc=True))
        return params

    monkeypatch.setattr(calculation_flow, "select_guided_input_parameters", edit)
    monkeypatch.setattr(calculation_flow, "run_calculation",
                        lambda *a, **kw: captured.update(kw) or "monitor")
    monkeypatch.setattr(calculation_flow.QMessageBox, "warning",
                        lambda _parent, title, text: messages.append(title))
    recent = RecentFiles(tmp_path / "recent.json")

    def launch():
        return calculation_flow.configure_and_run_task(
            controller, recent, None, task, dataset_default_mode="auto", restart_scf=restart,
        )

    with monkeypatch.context() as patch:
        patch.setattr(calculation_flow, "select_guided_input_parameters", lambda *a, **kw: None)
        assert launch() is None and not captured
        assert controller.input_parameters is expert
        assert controller.input_parameters_generation == baseline

    if stale:
        assert launch() is None and not captured
        assert messages == ["Structure Changed"]
    else:
        assert launch() == "monitor"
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


def test_one_off_embedded_task_still_requires_usable_host(monkeypatch, tmp_path):
    """Bypassing the workspace input document must not bypass host checks."""
    from ase.build import bulk
    from ase2sprkkr import SPRKKRAtoms
    from ase2sprkkr_gui.ase.embedding import EmbeddingDraft

    host = SPRKKRAtoms.promote_ase_atoms(
        bulk("Fe", "bcc", a=2.87, cubic=True)
    ).potential
    host.SCF_INFO.SCFSTATUS = "START"
    draft = EmbeddingDraft(host)
    draft.include([draft.center])
    controller = WorkspaceController(WorkspaceState(atoms=draft.to_atoms()))
    request = calculation_flow._one_off_task_request(
        controller, InputParameters.create("SCF"),
        expected_structure_generation=controller.structure_generation,
        parent=None,
    )
    messages = []
    monkeypatch.setattr(
        calculation_flow.QMessageBox, "information",
        lambda _parent, title, message: messages.append((title, message)),
    )
    assert calculation_flow.run_calculation(
        controller, RecentFiles(tmp_path / "recent.json"), None,
        select_profile=False, request_override=request,
    ) is None
    assert messages and messages[0][0] == "Host SCF Required"
    assert controller.input_parameters is None


