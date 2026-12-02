import pytest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from ase import Atoms
from ase2sprkkr import Potential, SPRKKRAtoms
from kkrunner.files import FileVersion

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import (
    DocumentChange,
    WorkspaceController,
)


class _Parameters:
    def copy(self, *, copy_values: bool):
        assert copy_values
        return _Parameters()


def _scf_atoms(status="CONVERGED"):
    atoms = SPRKKRAtoms.promote_ase_atoms(
        Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True),
        symmetry=False,
    )
    atoms._potential = Potential.from_atoms(atoms)
    atoms.potential.SCF_INFO.SCFSTATUS = status
    return atoms


def _loaded_result(task, atoms):
    return LoadedResult(
        result=SimpleNamespace(
            task_name=task,
            produces_potential=task.lower() == "scf",
        ),
        potential_path=Path("Fe.pot"),
        atoms=atoms,
        potential_error=None,
    )


def _controller(*, restarted=True):
    return WorkspaceController(
        WorkspaceState(
            atoms=_scf_atoms(),
            input_parameters=_Parameters(),
            directory="calculation",
            restarted=restarted,
        )
    )


@pytest.mark.parametrize("edit", [False, True])
def test_restart_or_structure_edit_overrides_native_convergence(edit):
    atoms = _scf_atoms()
    controller = WorkspaceController(WorkspaceState(atoms=atoms))
    assert controller.scf_status() == "CONVERGED"
    assert controller.is_scf_converged()
    assert controller.structure_change_requires_scf_restart()
    previous_state_id = controller.state_id
    generation = controller.structure_generation
    if edit:
        change = controller.apply_structure_edit(lambda current: current, expected_structure_generation=generation)
    else:
        change = controller.use_for_new_calculation(expected_structure_generation=generation)
        assert controller.atoms is atoms
        assert atoms.sprkkr_is_scf_converged()
    assert change is DocumentChange.APPLIED
    assert controller.restarted
    assert controller.scf_status() == "START"
    assert not controller.is_scf_converged()
    assert not controller.structure_change_requires_scf_restart()
    assert controller.state_id != previous_state_id


def test_only_active_scf_result_with_new_potential_clears_restart_override(tmp_path):
    controller = _controller()
    request = controller.create_calculation_request()
    assert request.restart_scf is True
    new_atoms = _scf_atoms()
    original_atoms = controller.atoms
    original_state = controller.state_id
    host = tmp_path / "host.pot"
    host.write_text("actual output dependency")
    dependencies = ((host, FileVersion.capture(host)),)
    potential = tmp_path / "cluster.pot"
    potential.write_text("unverified output bytes")

    for task, atoms in (("SCF", None), ("DOS", new_atoms)):
        adoption = controller.adopt_result(_loaded_result(task, atoms), request=request)
        assert adoption.record.output_state_id is None
        assert adoption.record.potential_path == Path("Fe.pot")
        assert controller.atoms is original_atoms
        assert controller.state_id == original_state
        assert controller.result_store.latest_result_for_state(original_state) is adoption.record
        assert not adoption.workspace_updated
        assert adoption.record.restart_scf is True
        assert controller.restarted
        assert not controller.is_scf_converged()

    adoption = controller.adopt_result(_loaded_result("DOS", new_atoms))
    assert not adoption.workspace_updated
    assert controller.restarted

    adoption = controller.adopt_result(
        replace(_loaded_result("SCF", new_atoms), potential_path=potential,
                source_dependencies=dependencies), request=request,
    )
    state = controller.result_store.state_for_result(adoption.record)
    assert state.source_dependencies == dependencies
    assert state.potential_version is None
    assert state.structure_snapshot is not None
    assert controller.state_id == adoption.record.output_state_id
    assert adoption.workspace_updated
    assert controller.atoms is new_atoms
    assert not controller.restarted
    assert controller.is_scf_converged()


