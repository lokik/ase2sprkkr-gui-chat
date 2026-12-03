from types import SimpleNamespace

import pytest
from ase import Atoms

from ase2sprkkr_gui.gui.application.operation_results import EmptySpheresResult
from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.workspace import EmptySpheresState, WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import (
    CalculationRequest,
    DocumentChange,
    WorkspaceController,
)
from ase2sprkkr_gui.gui.workspace_semantics import EmptySpheresAction


@pytest.mark.parametrize("found", [0, 1])
def test_empty_sphere_update_is_published_and_restorable(monkeypatch, found):
    atoms = Atoms("Fe")
    controller = WorkspaceController(WorkspaceState(atoms=atoms, potential_path="Fe.pot"))
    assert controller.empty_spheres_action() is EmptySpheresAction.ADD
    search_parameters = {"min_radius": 0.7, "mesh": (20, 22, 24)}

    published = []
    controller.resultViewChanged.connect(published.append)
    structure_id = controller.structure_id

    def search(candidate, previous_count):
        assert previous_count == 0
        if found:
            assert candidate is not atoms
            candidate += Atoms("X")
        return candidate, found, bool(found)

    for _ in range(1 if found else 2):
        generation, input_state_id = controller.structure_generation, controller.state_id
        assert controller.update_empty_spheres(
            search, expected_structure_generation=generation, parameters=search_parameters,
        ) is DocumentChange.APPLIED
        record = controller.result_store.results[0]
        state = controller.result_store.state(controller.state_id)
        assert record.result == EmptySpheresResult(found=found)
        assert record.task_name == "empty_spheres"
        assert state.structure_id == structure_id
        assert record.input_state_id == state.parent_id == input_state_id
        assert record.output_state_id == controller.state_id != input_state_id
        assert state.empty_spheres == controller.empty_spheres == EmptySpheresState(found, search_parameters)
        assert controller.structure_generation == generation.next()
        assert (controller.atoms is atoms) == (not found)
        assert len(atoms) == 1 and len(controller.atoms) == 1 + found
        assert controller.potential_path == state.potential_path == (None if found else "Fe.pot")
        assert controller.empty_spheres_added == found
        assert controller.empty_spheres_action() is EmptySpheresAction.RECALCULATE
    assert len(controller.result_store.results) == (1 if found else 2)
    if found:
        assert published == [None]
        assert WorkspaceController(WorkspaceState(atoms=controller.atoms)).empty_spheres_action() is None
        return

    from ase2sprkkr_gui.gui.flows import structures
    seen = []
    monkeypatch.setattr(structures, "select_empty_spheres_parameters",
                        lambda *, initial, parent: seen.append(dict(initial)))
    assert not structures.update_empty_spheres(controller, None)
    assert seen == [search_parameters]

    request = CalculationRequest(atoms, object(), "", controller.state_id)
    controller.replace_input_parameters(object())
    result = SimpleNamespace(task_name="dos", produces_potential=False)
    controller.adopt_result(
        LoadedResult(result=result, potential_path=None,
                     atoms=None, potential_error=None),
        request=request,
    )
    assert controller.empty_spheres is state.empty_spheres
    controller.replace_structure(Atoms("Ni"), potential_path="Ni.pot")
    assert controller.empty_spheres is None
    controller.use_result_state(record.id)
    assert controller.state_id == record.output_state_id
    assert controller.potential_path == "Fe.pot"
    assert controller.empty_spheres == state.empty_spheres
