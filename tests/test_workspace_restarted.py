from dataclasses import replace
from pathlib import Path

import pytest
from ase import Atoms
from ase2sprkkr import Potential, SPRKKRAtoms
from kkrunner.files import FileVersion

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.workspace import EmptySpheresState, WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import (
    DocumentChange,
    WorkspaceController,
)


from gui_test_support import Parameters as _Parameters, task_result


def _scf_atoms(status="CONVERGED"):
    atoms = SPRKKRAtoms.promote_ase_atoms(
        Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True),
        symmetry=False,
    )
    atoms._potential = Potential.from_atoms(atoms)
    atoms.potential.SCF_INFO.SCFSTATUS = status
    return atoms


def _loaded_result(task, atoms):
    return LoadedResult(task_result(task, produces_potential=task.lower() == "scf"),
                        potential_path=Path("Fe.pot"), atoms=atoms)


@pytest.mark.parametrize("new_calculation", [False, True])
def test_restart_override_cleared_only_by_active_scf(tmp_path, new_calculation):
    atoms = _scf_atoms()
    empty_spheres = EmptySpheresState(3, {"min_radius": .8, "mesh": (20, 20, 20)})
    controller = WorkspaceController(WorkspaceState(
        atoms=atoms, input_parameters=_Parameters(), directory=str(tmp_path),
        potential_path="Fe.pot" if new_calculation else None,
        empty_spheres=empty_spheres if new_calculation else None,
    ))
    assert controller.scf_status() == "CONVERGED"
    assert controller.is_scf_converged()
    assert controller.structure_change_requires_scf_restart()
    previous_state_id = controller.state_id
    generation = controller.structure_generation
    old_request = controller.create_calculation_request()
    store = controller.result_store
    old_branch = store.state(previous_state_id).branch_id
    if new_calculation:
        change = controller.use_for_new_calculation(expected_structure_generation=generation)
        assert controller.atoms is atoms
        assert atoms.potential.SCF_INFO.SCFSTATUS() == "CONVERGED"
        assert atoms.sprkkr_is_scf_converged()
        assert controller.empty_spheres is empty_spheres
        assert controller.empty_spheres_added == 3
        assert controller.potential_path == "Fe.pot"
    else:
        change = controller.apply_structure_edit(lambda current: current, expected_structure_generation=generation)
    assert change is DocumentChange.APPLIED
    assert controller.restarted
    assert controller.scf_status() == "START"
    assert not controller.is_scf_converged()
    assert not controller.structure_change_requires_scf_restart()
    assert controller.state_id != previous_state_id

    from ase2sprkkr_gui.gui.workflow.model import (
        Build2D, Build2DKind, BuildEmbedding, RunTask, StartOver, UseForNewCalculation, WorkflowSection,
    )
    from ase2sprkkr_gui.gui.workflow.planner import WorkflowPlanner
    from ase2sprkkr_gui.gui.input_parameters.tasks import guided_task_definition
    plan = WorkflowPlanner().for_workspace(controller)
    def commands(section):
        return tuple(action.command for action in plan.group(section).actions)
    scf = next(action for action in plan.group(WorkflowSection.CALCULATE).actions
               if action.command == RunTask("scf"))
    assert "SCF status: not converged" in plan.subtitle
    assert scf.command == RunTask("scf")
    assert commands(WorkflowSection.CREATE) == (
        Build2D(Build2DKind.SURFACE), Build2D(Build2DKind.STRUCTURE), BuildEmbedding(),
    )
    assert scf.title == guided_task_definition("scf").workflow.label
    assert UseForNewCalculation() not in commands(WorkflowSection.OTHER)
    assert commands(WorkflowSection.OTHER)[-1] == StartOver()

    assert controller.structure_generation == generation.next()
    restart_state = controller.state_id
    restart_branch = store.state(restart_state).branch_id
    if new_calculation:
        assert store.state(restart_state).parent_id == previous_state_id
        assert restart_branch != old_branch
        late = controller.adopt_result(
            LoadedResult(task_result("scf", produces_potential=True), atoms=Atoms("Fe"),
                         potential_path=tmp_path / "old.pot_new"), request=old_request,
        )
        assert not late.workspace_updated
        assert controller.state_id == restart_state
        assert controller.restarted
        assert controller.potential_path == "Fe.pot"
        assert store.branch_id_for_result(late.record) == old_branch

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
    assert store.branch_id_for_result(adoption.record) == restart_branch
    assert not controller.restarted
    assert controller.is_scf_converged()
