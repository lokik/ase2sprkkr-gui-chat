from __future__ import annotations

from types import SimpleNamespace

import pytest
from ase import Atoms
from ase2sprkkr import InputParameters

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application import result_store as result_store_module
from ase2sprkkr_gui.gui.application.result_store import ResultStore
from ase2sprkkr_gui.gui.application.workspace_controller import (
    WorkspaceController,
)


class _Parameters:
    def __init__(self, task_name="dos", value=1):
        self.task_name = task_name
        self.value = value

    def copy(self, *, copy_values: bool):
        assert copy_values
        return _Parameters(self.task_name, self.value)


@pytest.fixture
def failing_parameters(monkeypatch):
    parameters = InputParameters.create("DOS")

    def fail_copy(self, *, copy_values):
        assert copy_values
        raise ValueError("parameter snapshot failed")

    monkeypatch.setattr(type(parameters), "copy", fail_copy)
    return parameters


def _result(task_name: str, *, produces_potential: bool = False):
    return SimpleNamespace(
        task_name=task_name,
        produces_potential=produces_potential,
    )


def test_add_result_uses_input_state_lineage():
    store = ResultStore()
    store.new_structure_state(Atoms("Fe"), potential_path=None)
    structure, state = store.new_structure_state(Atoms("Cu"), potential_path=None)
    with pytest.raises(KeyError):
        store.add_result(LoadedResult(_result("dos")), input_state_id=999, input_parameters=None, directory=None)
    assert not store.results
    record = store.add_result(LoadedResult(_result("dos")), input_state_id=state, input_parameters=None, directory=None)
    assert record.id == 1
    assert store.state_for_result(record).structure_id == structure
    assert store.results_for_state(state) == (record,)


@pytest.mark.parametrize("imported, produces_potential", [(False, True), (True, False), (True, True)])
def test_result_publication_is_atomic(failing_parameters, imported, produces_potential):
    store = ResultStore()
    parent_id = None if imported else store.new_structure_state(Atoms("Fe"), potential_path=None)[1]
    result = _result("scf" if produces_potential else "dos", produces_potential=produces_potential)
    kwargs = dict(imported=imported, input_state_id=parent_id, directory=None)
    loaded = LoadedResult(result, atoms=Atoms("Fe"))
    structures = store.structures
    with pytest.raises(ValueError, match="parameter snapshot failed"):
        store.add_result(loaded, input_parameters=failing_parameters, **kwargs)
    assert not store.results
    assert store.structures == structures
    if parent_id is not None:
        assert store.results_for_state(parent_id) == ()

    record = store.add_result(loaded, input_parameters=None, **kwargs)
    state = store.state_for_result(record)
    assert record.id == 1
    assert record.imported == imported
    assert state.id == (parent_id or 0) + 1
    assert state.parent_id == parent_id
    assert state.structure_id == 1
    assert (record.input_state_id, record.output_state_id) == (
        (parent_id, state.id) if produces_potential else (state.id, None)
    )
    assert store.result(record.id) is record


def test_new_structure_state_snapshot_failure_does_not_mutate_store(monkeypatch):
    store = ResultStore()

    def fail_capture(_atoms):
        raise ValueError("structure snapshot failed")

    with monkeypatch.context() as patch:
        patch.setattr(
            result_store_module.StructureSnapshot,
            "capture",
            staticmethod(fail_capture),
        )
        with pytest.raises(ValueError, match="structure snapshot failed"):
            store.new_structure_state(Atoms("Fe"), potential_path=None)

    assert store.structures == ()
    structure_id, state_id = store.new_structure_state(Atoms("Fe"), potential_path=None)
    assert (structure_id, state_id) == (1, 1)
    assert store.state(state_id).branch_id == 1


def test_replace_structure_store_failure_keeps_workspace_unchanged(monkeypatch):
    controller = WorkspaceController()
    original = Atoms("Fe")
    controller.replace_structure(original, directory="old", restarted=True)
    original_structure_id = controller.structure_id
    original_state_id = controller.state_id
    original_structure_generation = controller.structure_generation
    original_directory_generation = controller.directory_generation

    def fail_new_structure_state(*_args, **_kwargs):
        raise ValueError("state preparation failed")

    monkeypatch.setattr(
        controller.result_store,
        "new_structure_state",
        fail_new_structure_state,
    )

    with pytest.raises(ValueError, match="state preparation failed"):
        controller.replace_structure(
            Atoms("Cu"),
            directory="new",
            restarted=False,
        )

    assert controller.atoms is original
    assert controller.directory == "old"
    assert controller.structure_id == original_structure_id
    assert controller.state_id == original_state_id
    assert controller.restarted is True
    assert controller.structure_generation == original_structure_generation
    assert controller.directory_generation == original_directory_generation


def test_apply_structure_edit_store_failure_keeps_workspace_unchanged(monkeypatch):
    controller = WorkspaceController()
    original = Atoms("Fe")
    controller.replace_structure(original)
    original_structure_id = controller.structure_id
    original_state_id = controller.state_id
    original_generation = controller.structure_generation

    def fail_new_structure_state(*_args, **_kwargs):
        raise ValueError("state preparation failed")

    monkeypatch.setattr(
        controller.result_store,
        "new_structure_state",
        fail_new_structure_state,
    )

    with pytest.raises(ValueError, match="state preparation failed"):
        controller.apply_structure_edit(
            lambda atoms: atoms,
            expected_structure_generation=original_generation,
        )

    assert controller.atoms is original
    assert controller.structure_id == original_structure_id
    assert controller.state_id == original_state_id
    assert controller.restarted is False
    assert controller.structure_generation == original_generation


def test_result_record_snapshots_task_name_and_input_parameters():
    store = ResultStore()
    _, state_id = store.new_structure_state(
        Atoms("Fe"), potential_path=None
    )
    parameters = _Parameters(task_name="dos", value=7)
    result = _result(parameters.task_name)

    record = store.add_result(
        LoadedResult(result),
        input_state_id=state_id,
        input_parameters=parameters,
        directory=None,
    )

    assert record.task_name == "dos"
    assert record.input_parameters is not parameters
    assert record.input_parameters.task_name == "dos"
    assert record.input_parameters.value == 7

    parameters.task_name = "jxc"
    parameters.value = 99
    result.task_name = "arpes"

    assert record.task_name == "dos"
    assert record.input_parameters.task_name == "dos"
    assert record.input_parameters.value == 7


def test_result_record_deep_copies_generic_mapping_parameters():
    store = ResultStore()
    _, state_id = store.new_structure_state(
        Atoms("Fe"), potential_path=None
    )
    parameters = {"mesh": [10, 20, 30]}

    record = store.add_result(
        LoadedResult(_result("empty-spheres")),
        input_state_id=state_id,
        input_parameters=parameters,
        directory=None,
    )

    parameters["mesh"][0] = 999

    assert record.input_parameters == {"mesh": [10, 20, 30]}


def test_import_matches_captured_membership_not_current_directory(tmp_path):
    from ase2sprkkr.outputs import ResultLoader, TaskResult

    output, auxiliary = tmp_path / "run.out", tmp_path / "data.dat"
    output.write_text("unchanged stdout")
    store = ResultStore()

    def adopt():
        result = TaskResult(None, None, tmp_path, output_file=output, task_name="DOS")
        result.files.add_file("data", auxiliary)
        ResultLoader().associate_result(result)
        return store.add_result(
            LoadedResult(result), imported=True, input_state_id=None, input_parameters=None, directory=str(tmp_path),
        )

    first = adopt()
    assert adopt() is first
    auxiliary.write_text("late data")
    # History must compare supplied evidence, not re-observe its source files.
    assert store.add_result(
        LoadedResult(first.result), imported=True, input_state_id=None, input_parameters=None, directory=str(tmp_path),
    ) is first
    assert not first.result.files["data"].is_current()
    second = adopt()
    assert second.id != first.id
    assert second.result.files["data"].is_current()
    assert adopt() is second
    auxiliary.unlink()
    assert not second.result.files["data"].is_current()
    assert second.result.files["output"].is_current()
