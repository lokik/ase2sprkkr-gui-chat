from types import SimpleNamespace

from ase import Atoms
from ase2sprkkr import SPRKKRAtoms

from ase2sprkkr_gui.gui.application.operation_results import EmptySpheresResult
from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.workspace import EmptySpheresState, WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import (
    CalculationRequest,
    DocumentChange,
    WorkspaceController,
)
from ase2sprkkr_gui.gui.workspace_semantics import EmptySpheresAction


def test_empty_sphere_search_without_geometry_change_is_repeatable_and_restorable():
    atoms = Atoms("Fe")
    controller = WorkspaceController(WorkspaceState(atoms=atoms, potential_path="Fe.pot"))
    assert controller.empty_spheres_action() is EmptySpheresAction.ADD
    search_parameters = {"min_radius": 0.7, "mesh": (20, 22, 24)}

    def search(candidate, previous_count):
        assert previous_count == 0
        return candidate, 0, False

    for _ in range(2):
        generation, input_state_id = controller.structure_generation, controller.state_id
        assert controller.update_empty_spheres(
            search, expected_structure_generation=generation, parameters=search_parameters,
        ) is DocumentChange.APPLIED
        record = controller.result_store.results[0]
        state = controller.result_store.state(controller.state_id)
        assert record.result == EmptySpheresResult(found=0)
        assert record.input_state_id == state.parent_id == input_state_id
        assert record.output_state_id == controller.state_id != input_state_id
        assert state.empty_spheres == controller.empty_spheres == EmptySpheresState(0, search_parameters)
        assert controller.structure_generation == generation.next()
        assert controller.atoms is atoms
        assert controller.potential_path == state.potential_path == "Fe.pot"
        assert controller.empty_spheres_added == 0
        assert controller.empty_spheres_action() is EmptySpheresAction.RECALCULATE
    assert len(controller.result_store.results) == 2

    request = CalculationRequest(atoms, object(), "", controller.state_id)
    controller.replace_input_parameters(object())
    result = SimpleNamespace(task_name="dos", produces_potential=False)
    controller.adopt_calculation_result(
        LoadedResult(result=result, output_path=None, potential_path=None,
                     atoms=None, potential_error=None, directory=None),
        request=request,
    )
    assert controller.empty_spheres is state.empty_spheres
    controller.replace_structure(Atoms("Ni"), potential_path="Ni.pot")
    assert controller.empty_spheres is None
    controller.use_result_state(record.id)
    assert controller.state_id == record.output_state_id
    assert controller.potential_path == "Fe.pot"
    assert controller.empty_spheres == state.empty_spheres


def test_empty_sphere_update_publishes_found_count_and_new_state():
    original = Atoms("Fe")
    controller = WorkspaceController(
        WorkspaceState(atoms=original, potential_path="Fe.pot")
    )
    published = []
    controller.resultViewChanged.connect(published.append)
    generation = controller.structure_generation
    structure_id = controller.structure_id
    input_state_id = controller.state_id

    def add_one(atoms, _previous):
        assert atoms is not original
        atoms += Atoms("X")
        return atoms, 1, True

    change = controller.update_empty_spheres(
        add_one,
        expected_structure_generation=generation,
        parameters={"radius": 1.25},
    )

    assert change is DocumentChange.APPLIED
    assert controller.atoms is not original
    assert len(original) == 1
    assert len(controller.atoms) == 2
    assert controller.empty_spheres == EmptySpheresState(1, {"radius": 1.25})
    record = controller.result_store.results[0]
    assert record.result == EmptySpheresResult(found=1)
    assert record.structure_id == structure_id
    assert record.input_state_id == input_state_id
    assert record.output_state_id == controller.state_id
    state = controller.result_store.state(controller.state_id)
    assert state.parent_id == input_state_id
    assert state.empty_spheres == controller.empty_spheres
    assert published == [None]
    assert controller.potential_path is None
    assert controller.structure_generation == generation.next()


def test_empty_sphere_flow_prefills_parameters_from_workspace_state(monkeypatch):
    from ase2sprkkr_gui.gui.flows import structures

    search_parameters = {"max_radius": 1.4, "mesh": (18, 20, 22)}
    controller = WorkspaceController(
        WorkspaceState(
            atoms=Atoms("Fe"),
            empty_spheres=EmptySpheresState(0, search_parameters),
        )
    )
    seen = []

    def select_parameters(*, initial, parent):
        seen.append(initial)
        return None

    monkeypatch.setattr(
        structures, "select_empty_spheres_parameters", select_parameters
    )

    assert not structures.update_empty_spheres(controller, None)
    assert len(seen) == 1
    assert dict(seen[0]) == search_parameters


def test_use_for_new_calculation_keeps_density_and_assigns_new_state():
    atoms = SPRKKRAtoms.promote_ase_atoms(
        Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True),
        symmetry=False,
    )
    atoms._potential = SimpleNamespace(
        atoms=atoms,
        SCF_INFO=SimpleNamespace(SCFSTATUS=lambda: "CONVERGED"),
    )
    atoms.sprkkr_is_scf_converged = lambda: True
    empty_spheres = EmptySpheresState(
        3, {"min_radius": 0.8, "mesh": (20, 20, 20)}
    )
    controller = WorkspaceController(
        WorkspaceState(
            atoms=atoms,
            potential_path="Fe.pot",
            empty_spheres=empty_spheres,
        )
    )
    generation = controller.structure_generation
    previous_state_id = controller.state_id

    change = controller.use_for_new_calculation(
        expected_structure_generation=generation
    )

    assert change is DocumentChange.APPLIED
    assert controller.atoms is atoms
    assert atoms.potential.SCF_INFO.SCFSTATUS() == "CONVERGED"
    assert controller.restarted
    assert not controller.is_scf_converged()
    assert controller.empty_spheres is empty_spheres
    assert controller.empty_spheres_added == 3
    assert controller.potential_path == "Fe.pot"
    assert controller.state_id != previous_state_id
    assert controller.result_store.state(controller.state_id).parent_id == previous_state_id
    assert controller.structure_generation == generation.next()


def test_preexisting_vacuum_site_suppresses_add_but_known_spheres_can_recalculate():
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("X")))
    assert controller.empty_spheres_action() is None

    controller = WorkspaceController(
        WorkspaceState(
            atoms=Atoms("X"),
            empty_spheres=EmptySpheresState(1),
        )
    )
    assert controller.empty_spheres_action() is EmptySpheresAction.RECALCULATE
