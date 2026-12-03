
import pytest

from ase import Atoms
from kkrunner.files import FileVersion

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.workspace import Generation, WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import (
    CalculationRequest,
    DocumentChange,
    WorkspaceController,
)


from gui_test_support import Parameters as _Parameters, task_result as _result, workspace_controller as _controller



def _generations(controller):
    return (
        controller.structure_generation,
        controller.input_parameters_generation,
        controller.directory_generation,
        controller.active_project_generation,
    )


def test_generation_is_a_regular_value_type_without_integer_compatibility():
    generation = Generation(1)

    assert generation == Generation(1)
    assert hash(generation) == hash(Generation(1))
    assert {generation: "value"}[Generation(1)] == "value"
    assert generation != 1
    assert generation != (1,)


def test_workspace_generations_are_independent(tmp_path):
    workspace = WorkspaceState(atoms=Atoms("Fe"), input_parameters=_Parameters(),
                               directory=str(tmp_path), active_project_id="original-project")
    controller = WorkspaceController(workspace)
    assert workspace.structure.value.atoms.get_chemical_symbols() == ["Fe"]
    assert workspace.result_store.state(workspace.structure.value.state_id).structure_id == 1
    assert workspace.context.directory.value == str(tmp_path)
    assert workspace.context.active_project_id.value == "original-project"
    assert not hasattr(workspace, "generation")
    structure, inputs, directory, project = _generations(controller)
    assert _generations(controller) == (Generation(),) * 4

    controller.change_directory(str(tmp_path / "other"))
    assert _generations(controller) == (
        structure,
        inputs,
        directory.next(),
        project,
    )

    controller.set_active_project("project")
    assert _generations(controller) == (
        structure,
        inputs,
        directory.next(),
        project.next(),
    )

    assert controller.replace_input_parameters(
        _Parameters(1), expected_input_parameters_generation=inputs,
        expected_structure_generation=structure,
    ) is DocumentChange.APPLIED
    assert _generations(controller) == (
        structure,
        inputs.next(),
        directory.next(),
        project.next(),
    )

    assert controller.apply_structure_edit(
        lambda atoms: atoms, expected_structure_generation=structure,
    ) is DocumentChange.APPLIED
    structure = structure.next()
    atoms = Atoms("Cu")
    controller.replace_structure(atoms, potential_path="Cu.pot")
    assert _generations(controller) == (
        structure.next(),
        inputs.next(),
        directory.next(),
        project.next(),
    )
    assert controller.replace_input_parameters(
        _Parameters(2), expected_input_parameters_generation=inputs.next(),
        expected_structure_generation=structure,
    ) is DocumentChange.STALE
    assert _generations(controller) == (
        structure.next(), inputs.next(), directory.next(), project.next(),
    )
    with pytest.raises(AttributeError):
        controller.atoms = Atoms("Fe")
    with pytest.raises(AttributeError):
        controller.potential_path = "Fe.pot"
    assert controller.atoms is atoms
    assert controller.potential_path == "Cu.pot"
    structure_id, state_id = controller.structure_id, controller.state_id
    assert structure_id is not None and state_id is not None
    assert controller.replace_structure(None) is DocumentChange.APPLIED
    assert controller.atoms is controller.structure_id is controller.state_id is controller.potential_path is None
    assert controller.result_store.state(state_id).structure_id == structure_id

    controller.replace_structure(atoms, potential_path="Cu.pot")
    before = _generations(controller)
    controller.reset()
    after = tuple(g.next() for g in before[:3]) + (before[3],)
    assert _generations(controller) == after
    assert controller.active_project_id == "project"
    assert controller.atoms is controller.input_parameters is controller.directory is None
    controller.reset()
    assert _generations(controller) == after



@pytest.mark.parametrize("component, accept", [
    ("input", False), ("input", True), ("structure_directory", True), ("context", False),
])
def test_conflict_resolver_applies_or_rejects_one_atomic_commit(tmp_path, component, accept):
    conflicts = []
    def resolve(items):
        conflicts.append(items)
        return accept

    controller = _controller(tmp_path, conflict_resolver=resolve)
    structure, inputs, directory, project = _generations(controller)
    if component == "input":
        newer, chosen = _Parameters("newer"), _Parameters("chosen")
        controller.replace_input_parameters(newer)
        before = controller.input_parameters_generation
        change = controller.replace_input_parameters(chosen, expected_input_parameters_generation=inputs)
        assert controller.input_parameters is (chosen if accept else newer)
        assert controller.input_parameters_generation == (before.next() if accept else before)
        expected = {"input parameters"}
    elif component == "structure_directory":
        controller.replace_structure(Atoms("Cu"))
        controller.change_directory(str(tmp_path / "newer"))
        change = controller.replace_structure(
            Atoms("Ni"), directory=str(tmp_path / "chosen"),
            expected_structure_generation=structure, expected_directory_generation=directory,
        )
        assert controller.atoms.get_chemical_symbols() == ["Ni"]
        assert controller.directory == str(tmp_path / "chosen")
        expected = {"structure", "working directory"}
    else:
        controller.set_active_project("concurrent")
        change = controller.set_calculation_context(
            str(tmp_path / "new-directory"), "chosen",
            expected_directory_generation=directory, expected_active_project_generation=project,
        )
        assert controller.directory == str(tmp_path)
        assert controller.active_project_id == "concurrent"
        expected = {"active project"}
    assert change is (DocumentChange.APPLIED if accept else DocumentChange.CANCELLED)
    assert len(conflicts) == 1
    assert {item.component for item in conflicts[0]} == expected


def test_file_backed_result_records_its_source_without_adopting_it(tmp_path):
    controller = WorkspaceController()
    source, output = tmp_path / "Fe.pot", tmp_path / "Fe.pot_new"
    source.write_text("original potential")
    output.write_text("result potential")
    source_version, output_version = FileVersion.capture(source), FileVersion.capture(output)
    atoms = Atoms("Fe")
    request = CalculationRequest(
        atoms, None, str(tmp_path), None,
        source_versions=((source, source_version),),
    )
    loaded = LoadedResult(
        _result("SCF", produces_potential=True), output, atoms, None,
        parsed_potential_version=output_version,
    )
    source.write_text("replaced before adoption")
    output.write_text("replaced before adoption")

    adoption = controller.adopt_result(loaded, request=request)
    assert not adoption.workspace_updated
    assert controller.atoms is None
    store = controller.result_store
    input_state = store.state(adoption.record.input_state_id)
    output_state = store.state(adoption.record.output_state_id)
    assert input_state.potential_path == str(source)
    assert input_state.potential_version == source_version
    assert output_state.potential_path == str(output)
    assert output_state.potential_version == output_version
    assert not source_version.is_current(source)
    assert not output_version.is_current(output)
