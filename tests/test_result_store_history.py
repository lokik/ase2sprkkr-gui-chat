from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from ase import Atoms
from ase2sprkkr import Potential, SPRKKRAtoms

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.workspace import EmptySpheresState, WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import DocumentChange, WorkspaceController


from gui_test_support import Parameters as _Parameters, task_result, workspace_controller


def _result(task_name):
    return task_result(task_name, produces_potential=task_name.lower() == "scf")


def _controller(tmp_path, atoms=None, potential_path=None):
    return workspace_controller(tmp_path, parameters=_Parameters(0), atoms=atoms, potential_path=potential_path)


def _results(controller: WorkspaceController):
    return tuple(record.result for record in controller.result_store.results)


def test_result_history_is_independent_and_not_bounded_to_ten(tmp_path):
    controller = _controller(tmp_path)
    structure_id, state_id = controller.structure_id, controller.state_id
    results = [_result("dos"), _result("bsf")] + [_result("dos") for _ in range(10)]
    def generations():
        return (controller.structure_generation, controller.input_parameters_generation,
                controller.directory_generation, controller.active_project_generation)

    before = generations()
    requests = [controller.create_calculation_request() for _ in results]
    for result, request in zip(results, requests):
        adoption = controller.adopt_result(LoadedResult(result), request=request)
        assert not adoption.workspace_updated
        assert controller.result is result
    assert generations() == before

    controller.replace_input_parameters(_Parameters(2))
    controller.replace_structure(Atoms("Ni"))
    assert _results(controller) == tuple(reversed(results))
    assert {controller.result_store.state_for_result(record).structure_id
            for record in controller.result_store.results} == {structure_id}
    assert controller.structure_id != structure_id
    assert controller.result is None
    assert controller.result_store.latest_result_for_state(state_id).result is results[-1]

    original_atoms, original_state = controller.atoms, controller.state_id
    external = _result("scf")
    adoption = controller.adopt_result(LoadedResult(
        external, atoms=Atoms("Fe"), potential_path=tmp_path / "external.pot_new",
        input_parameters=_Parameters(7),
    ))
    assert not adoption.workspace_updated
    assert controller.atoms is original_atoms and controller.state_id == original_state
    record = controller.result_store.results[0]
    assert record.result is external and record.imported
    assert record.output_state_id is not None
    assert _results(controller)[1:] == tuple(reversed(results))


def test_active_scf_advances_workspace_but_late_sibling_stays_in_old_branch(tmp_path):
    def atoms_at(x):
        atoms = SPRKKRAtoms.promote_ase_atoms(
            Atoms("Fe", positions=[[x, 0, 0]], cell=(2.8, 2.8, 2.8), pbc=True), symmetry=False,
        )
        atoms._potential = SimpleNamespace(atoms=atoms, marker=x)
        return atoms

    controller = _controller(tmp_path, atoms=atoms_at(0), potential_path="p0.pot")
    request_a = controller.create_calculation_request()
    request_b = controller.create_calculation_request()

    result_b = _result("scf")
    atoms_b = atoms_at(.1)
    adoption_b = controller.adopt_result(
        LoadedResult(result_b, atoms=atoms_b),
        request=request_b,
    )
    assert adoption_b.workspace_updated
    state_b = controller.state_id

    request_c = controller.create_calculation_request()
    result_c = _result("scf")
    atoms_c = atoms_at(.2)
    adoption_c = controller.adopt_result(
        LoadedResult(result_c, atoms=atoms_c, potential_path=tmp_path / "pc.pot_new"),
        request=request_c,
    )
    assert adoption_c.workspace_updated
    state_c = controller.state_id
    assert state_c != state_b
    assert controller.result is result_c

    result_a = _result("scf")
    atoms_a = atoms_at(.3)
    adoption_a = controller.adopt_result(
        LoadedResult(result_a, atoms=atoms_a, potential_path=tmp_path / "pa.pot_new"),
        request=request_a,
    )

    assert not adoption_a.workspace_updated
    assert adoption_a.record.input_state_id == adoption_b.record.input_state_id
    assert controller.state_id == state_c
    assert controller.atoms is atoms_c
    assert controller.potential_path == str(tmp_path / "pc.pot_new")
    assert controller.result is result_c
    assert controller.result_store.branch_id_for_result(adoption_b.record) == (
        controller.result_store.branch_id_for_result(adoption_c.record)
    )
    assert controller.result_store.branch_id_for_result(adoption_a.record) != (
        controller.result_store.branch_id_for_result(adoption_c.record)
    )

    controller.use_result_state(adoption_b.record.id)
    assert controller.state_id == state_b
    assert controller.potential_path is None
    assert controller.atoms is not atoms_b and controller.atoms is not atoms_c
    np.testing.assert_allclose(controller.atoms.positions, atoms_b.positions)
    controller.use_result_state(adoption_a.record.id)
    assert controller.state_id == adoption_a.record.output_state_id
    assert controller.potential_path == str(tmp_path / "pa.pot_new")
    assert controller.result is result_a
    assert controller.atoms is not atoms_a and controller.atoms is not atoms_c
    np.testing.assert_allclose(controller.atoms.positions, atoms_a.positions)
    assert not np.array_equal(controller.atoms.positions, atoms_c.positions)


def test_use_for_new_calculation_is_a_new_branch_and_write_barrier(tmp_path):
    atoms = SPRKKRAtoms.promote_ase_atoms(
        Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True),
        symmetry=False,
    )
    atoms._potential = Potential.from_atoms(atoms)
    atoms.potential.SCF_INFO.SCFSTATUS = "CONVERGED"
    empty_spheres = EmptySpheresState(
        3, {"min_radius": 0.8, "mesh": (20, 20, 20)}
    )
    controller = WorkspaceController(
        WorkspaceState(
            atoms=atoms,
            potential_path="Fe.pot",
            input_parameters=_Parameters(0),
            directory=str(tmp_path),
            empty_spheres=empty_spheres,
        )
    )
    assert controller.scf_status() == "CONVERGED"
    assert controller.is_scf_converged()
    assert controller.structure_change_requires_scf_restart()
    generation = controller.structure_generation
    previous_state_id = controller.state_id

    old_request = controller.create_calculation_request()
    old_branch = controller.result_store.state(previous_state_id).branch_id
    change = controller.use_for_new_calculation(
        expected_structure_generation=generation
    )

    assert change is DocumentChange.APPLIED
    assert controller.atoms is atoms
    assert atoms.potential.SCF_INFO.SCFSTATUS() == "CONVERGED"
    assert atoms.sprkkr_is_scf_converged()
    assert controller.restarted
    assert controller.scf_status() == "START"
    assert not controller.is_scf_converged()
    assert not controller.structure_change_requires_scf_restart()
    assert controller.empty_spheres is empty_spheres
    assert controller.empty_spheres_added == 3
    assert controller.potential_path == "Fe.pot"
    assert controller.state_id != previous_state_id
    assert controller.result_store.state(controller.state_id).parent_id == previous_state_id
    assert controller.structure_generation == generation.next()
    restart_state = controller.state_id
    restart_branch = controller.result_store.state(restart_state).branch_id
    assert restart_branch != old_branch

    late_result = _result("scf")
    late = controller.adopt_result(
        LoadedResult(late_result, atoms=Atoms("Fe"), potential_path=tmp_path / "old.pot_new"),
        request=old_request,
    )

    assert not late.workspace_updated
    assert controller.state_id == restart_state
    assert controller.restarted
    assert controller.potential_path == "Fe.pot"
    assert controller.result_store.branch_id_for_result(late.record) == old_branch

    new_request = controller.create_calculation_request()
    new_result = _result("scf")
    new = controller.adopt_result(
        LoadedResult(new_result, atoms=Atoms("Fe"), potential_path=tmp_path / "new.pot_new"),
        request=new_request,
    )
    assert new.workspace_updated
    assert controller.result_store.branch_id_for_result(new.record) == restart_branch
