"""Behavioral regressions for revisioned workspace values."""
from __future__ import annotations

from threading import Event, Thread
from types import SimpleNamespace

from ase import Atoms
from ase2sprkkr import SPRKKRAtoms, TaskResult
import pytest
from PyQt6.QtWidgets import QApplication, QWidget

from ase2sprkkr_gui.ase.element_assignment import ElementAssignmentDraft
from ase2sprkkr_gui.gui.application import result_loading as result_loading_module
from ase2sprkkr_gui.gui.application import sprkkr_execution as execution_module
from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.result_loading import load_result, load_result_file
from ase2sprkkr_gui.gui.application.sprkkr_execution import SprkkrExecution
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import (
    DocumentChange,
    WorkspaceController,
)
from ase2sprkkr_gui.gui.flows import files as file_flows


class _Parameters:
    def __init__(self, value: int):
        self.value = value
        self.copy_calls: list[bool] = []

    def copy(self, *, copy_values: bool):
        self.copy_calls.append(copy_values)
        return _Parameters(self.value)


class _Cancellation:
    requested = False

    def register(self, _runner):
        return True


def test_confirmed_structure_edit_is_copy_on_write():
    atoms = Atoms("Fe")
    controller = WorkspaceController(
        WorkspaceState(atoms=atoms, potential_path="Fe.pot")
    )
    structures = []
    results = []
    controller.structureChanged.connect(structures.append)
    controller.resultChanged.connect(results.append)
    generation = controller.structure_generation

    def edit(candidate):
        assert candidate is not atoms
        candidate.symbols = "Cu"
        return candidate

    returned = controller.apply_structure_edit(
        edit,
        expected_structure_generation=generation,
    )

    assert returned is DocumentChange.APPLIED
    assert controller.atoms is not atoms
    assert atoms.get_chemical_symbols() == ["Fe"]
    assert controller.atoms.get_chemical_symbols() == ["Cu"]
    assert controller.result is None
    assert controller.potential_path is None
    assert controller.structure_generation == generation.next()
    assert structures == [controller.atoms]
    assert results == []


@pytest.mark.parametrize("promoted", [False, True])
def test_run_request_borrows_atoms_and_owns_parameter_values(tmp_path, promoted):
    class UncopyableAtoms(Atoms):
        def copy(self):  # pragma: no cover - request creation must not copy Atoms
            raise AssertionError("calculation request must not copy Atoms")

    if promoted:
        atoms = SPRKKRAtoms("Fe2", positions=((0, 0, 0), (1, 0, 0)), symmetry=False)
        atoms.sites[1].site_type = atoms.sites[0].site_type
        original_site_type = atoms.sites[0].site_type
    else:
        atoms = UncopyableAtoms("Fe")
    parameters = _Parameters(7)
    controller = WorkspaceController(
        WorkspaceState(
            atoms=atoms,
            input_parameters=parameters,
            directory=str(tmp_path),
        )
    )

    request = controller.create_calculation_request()
    execution = SprkkrExecution(request, _Cancellation())
    assert execution.request is request
    assert request.atoms is controller.atoms is atoms
    if promoted:
        assert atoms.sites[0].site_type is atoms.sites[1].site_type is original_site_type
        assert original_site_type.atoms is atoms
    else:
        assert SPRKKRAtoms.sites_array_name not in atoms.arrays
    parameters.value = 11

    assert request.atoms is atoms
    assert request.input_parameters is not parameters
    assert request.input_parameters.value == 7
    assert parameters.copy_calls == [True]
    assert request.structure_id == controller.structure_id
    assert request.state_id == controller.state_id


@pytest.mark.parametrize("structure_changed", [False, True])
def test_backend_preparation_does_not_block_new_workspace_version(
    monkeypatch, tmp_path, structure_changed
):
    preparation_entered = Event()
    release_preparation = Event()
    process_entered = Event()
    release_process = Event()
    atoms = Atoms("Fe", cell=(1, 1, 1), pbc=True)
    parameters = _Parameters(1)
    controller = WorkspaceController(
        WorkspaceState(
            atoms=atoms,
            input_parameters=parameters,
            directory=str(tmp_path),
        )
    )
    request = controller.create_calculation_request()
    draft = ElementAssignmentDraft(atoms)
    source_generation = controller.structure_generation
    execution = SprkkrExecution(request, _Cancellation())
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    loaded = load_result(result, fallback_directory=tmp_path)
    completed = []

    class Runner:
        record = None
        id = "concurrency-test"

        def submit(self):
            pass

        def wait(self):
            process_entered.set()
            assert release_process.wait(5)
            return object()

    class Calculator:
        def create_run(self, **kwargs):
            assert kwargs["atoms"] is execution.request.atoms
            assert kwargs["atoms"] is atoms
            assert kwargs["input_parameters"] is request.input_parameters
            preparation_entered.set()
            assert release_preparation.wait(5)
            return Runner()

    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    monkeypatch.setattr(execution_module, "load_result", lambda *_args, **_kwargs: loaded)

    thread = Thread(target=lambda: completed.append(execution.run()))
    thread.start()
    assert preparation_entered.wait(5)

    replacement = Atoms("Ni") if structure_changed else atoms
    if structure_changed:
        assert controller.replace_structure(replacement) is DocumentChange.APPLIED
        assert controller.structure_generation == source_generation.next()
    else:
        controller.change_directory(str(tmp_path / "next"))
    assert controller.atoms is replacement

    release_preparation.set()
    assert process_entered.wait(5)
    release_process.set()
    thread.join(5)
    assert not thread.is_alive()
    assert completed == [loaded]
    adoption = controller.adopt_calculation_result(loaded, request=request)
    assert not adoption.workspace_updated
    assert controller.atoms is replacement
    assert controller.result_store.results[0].result is result
    assert controller.result_store.results[0].structure_id == request.structure_id
    assert controller.directory == str(tmp_path if structure_changed else tmp_path / "next")
    if structure_changed:
        assert controller.apply_structure_edit(
            lambda atoms: draft.apply(atoms),
            expected_structure_generation=source_generation,
        ) is DocumentChange.STALE
        assert controller.atoms is replacement


def test_backend_preparation_error_propagates(monkeypatch, tmp_path):
    controller = WorkspaceController(
        WorkspaceState(
            atoms=Atoms("Fe"),
            input_parameters=_Parameters(1),
            directory=str(tmp_path),
        )
    )
    execution = SprkkrExecution(controller.create_calculation_request(), _Cancellation())

    class Calculator:
        def create_run(self, **_kwargs):
            raise RuntimeError("preparation failed")

    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())

    with pytest.raises(RuntimeError, match="preparation failed"):
        execution.run()


def test_reset_advances_each_changed_revision_independently():
    controller = WorkspaceController(
        WorkspaceState(
            atoms=Atoms("Fe"),
            input_parameters=_Parameters(1),
            directory="run",
            active_project_id="project",
        )
    )
    structure = controller.structure_generation
    inputs = controller.input_parameters_generation
    directory = controller.directory_generation
    project = controller.active_project_generation

    controller.reset()

    assert controller.structure_generation == structure.next()
    assert controller.input_parameters_generation == inputs.next()
    assert controller.directory_generation == directory.next()
    assert controller.active_project_generation == project
    assert controller.active_project_id == "project"


@pytest.mark.parametrize("structure_changed", [False, True])
def test_structure_file_load_checks_only_its_own_revision(monkeypatch, tmp_path, structure_changed):
    loaded_atoms = Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True)
    newer = Atoms("Ni")
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Cu")))
    history = RecentFiles(tmp_path / "recent.json")
    path = (tmp_path / "Fe.cif").resolve()
    reads = []

    def read_structure(filename):
        reads.append(filename)
        if structure_changed:
            controller.replace_structure(newer)
        else:
            controller.replace_input_parameters(object())
        return loaded_atoms

    monkeypatch.setattr(file_flows, "ase_read", read_structure)
    monkeypatch.setattr(file_flows, "document_change_applied",
                        lambda _parent, change: change is DocumentChange.APPLIED)
    parent = QWidget()
    assert bool(file_flows.load_structure(controller, history, path, parent)) is not structure_changed
    assert reads == [path]
    assert controller.atoms is (newer if structure_changed else loaded_atoms)
    assert history.paths("structure") == (() if structure_changed else (str(path),))
    parent.close()


def test_external_result_load_survives_intervening_workspace_change(monkeypatch, tmp_path):
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    # External loading now goes through ResultLoader and fingerprints the
    # output. Supply a real file while replacing only scientific parsing.
    output_path = tmp_path / "Fe.out"
    output_path.write_text("synthetic output\n")
    monkeypatch.setattr(
        result_loading_module.ResultLoader,
        "load_file",
        lambda self, _path: result,
    )
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Cu")))
    original_structure = controller.atoms
    loaded_result = load_result_file(output_path)

    controller.replace_input_parameters(object())
    adoption = controller.adopt_external_result(loaded_result)

    assert not adoption.workspace_updated
    assert controller.atoms is original_structure
    assert controller.result_store.results[0].result is result


