from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from ase import Atoms

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.result_store import ResultStore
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


def test_result_store_ignores_output_atoms_for_non_potential_result():
    store = ResultStore()
    structure_id, state_id = store.new_structure_state(
        Atoms("Fe"),
        potential_path=None,
    )

    record = store.add_result(
        _result(produces_potential=False),
        structure_id=structure_id,
        input_state_id=state_id,
        input_parameters=None,
        directory=None,
        output_atoms=Atoms("Cu"),
        output_potential_path="unexpected.pot",
    )

    assert record.output_state_id is None
    assert store.state_for_result(record).id == state_id
    assert store.results_for_state(state_id) == (record,)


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
    assert adoption.record.potential_path == unexpected_potential
    assert not adoption.workspace_updated
    assert controller.atoms is original_atoms
    assert controller.state_id == original_state_id


def test_controller_fast_forwards_potential_producing_result_with_atoms(tmp_path):
    from kkrunner.files import FileVersion

    host = tmp_path / "host.pot"
    host.write_text("actual output dependency")
    dependencies = ((host, FileVersion.capture(host)),)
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
    potential = tmp_path / "cluster.pot"
    potential.write_text("unverified output bytes")

    adoption = controller.adopt_calculation_result(
        LoadedResult(
            result=_result(produces_potential=True),
            output_path=None,
            potential_path=potential,
            atoms=output_atoms,
            potential_error=None,
            directory="run",
            source_dependencies=dependencies,
        ),
        request=request,
    )

    state = controller.result_store.state_for_result(adoption.record)
    assert state.source_dependencies == dependencies
    assert state.potential_version is None  # never adopt a later disk version
    assert state.structure_snapshot is not None
    assert adoption.record.output_state_id is not None
    assert adoption.workspace_updated
    assert controller.atoms is output_atoms
    assert controller.state_id == adoption.record.output_state_id
