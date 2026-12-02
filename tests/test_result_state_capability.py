from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from ase import Atoms

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import (
    CalculationRequest,
    WorkspaceController,
)


def _result(*, produces_potential: bool):
    return SimpleNamespace(
        task_name="scf" if produces_potential else "dos",
        produces_potential=produces_potential,
        output_values={},
    )


def test_controller_delegates_non_potential_state_semantics_to_store(monkeypatch):
    original_atoms = Atoms("Fe")
    controller = WorkspaceController(WorkspaceState(atoms=original_atoms))
    request = CalculationRequest(
        atoms=original_atoms,
        input_parameters=object(),
        directory="run",
        structure_id=controller.structure_id,
        state_id=controller.state_id,
    )
    original_state_id = controller.state_id
    unexpected_atoms = Atoms("Cu")
    unexpected_potential = Path("unexpected.pot")

    captured = {}
    add_result = controller.result_store.add_result

    def capture_add_result(*args, **kwargs):
        captured.update(kwargs)
        return add_result(*args, **kwargs)

    monkeypatch.setattr(controller.result_store, "add_result", capture_add_result)

    adoption = controller.adopt_calculation_result(
        LoadedResult(
            result=_result(produces_potential=False),
            output_path=None,
            potential_path=unexpected_potential,
            atoms=unexpected_atoms,
            potential_error=None,
            directory="run",
        ),
        request=request,
    )

    assert captured["output_atoms"] is unexpected_atoms
    assert captured["output_potential_path"] == str(unexpected_potential)
    assert adoption.record.output_state_id is None
    assert controller.result_store.state_for_result(adoption.record).id == original_state_id
    assert controller.result_store.results_for_state(original_state_id) == (adoption.record,)
    assert adoption.record.potential_path == unexpected_potential
    assert not adoption.workspace_updated
    assert controller.atoms is original_atoms
    assert controller.state_id == original_state_id


def test_controller_fast_forwards_potential_producing_result_with_atoms():
    original_atoms = Atoms("Fe")
    controller = WorkspaceController(WorkspaceState(atoms=original_atoms))
    request = CalculationRequest(
        atoms=original_atoms,
        input_parameters=object(),
        directory="run",
        structure_id=controller.structure_id,
        state_id=controller.state_id,
    )
    output_atoms = Atoms("Cu")

    adoption = controller.adopt_calculation_result(
        LoadedResult(
            result=_result(produces_potential=True),
            output_path=None,
            potential_path=None,
            atoms=output_atoms,
            potential_error=None,
            directory="run",
        ),
        request=request,
    )

    assert adoption.record.output_state_id is not None
    assert adoption.workspace_updated
    assert controller.atoms is output_atoms
    assert controller.state_id == adoption.record.output_state_id
