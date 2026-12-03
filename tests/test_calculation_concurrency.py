"""Behavioral regressions for revisioned workspace values."""
from __future__ import annotations

from threading import Event, Thread
from types import SimpleNamespace

from ase import Atoms
from ase2sprkkr import SPRKKRAtoms
import pytest
from PyQt6.QtWidgets import QWidget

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


@pytest.mark.parametrize("fails", [False, True])
def test_structure_edit_is_atomic_copy_on_write(fails):
    atoms = Atoms("Fe", cell=(1, 1, 1), pbc=True)
    controller = WorkspaceController(
        WorkspaceState(atoms=atoms, potential_path="Fe.pot")
    )
    structures = []
    results = []
    controller.structureChanged.connect(structures.append)
    controller.resultViewChanged.connect(results.append)
    generation, state_id = controller.structure_generation, controller.state_id

    def edit(candidate):
        assert candidate is not atoms
        candidate.symbols = "Cu"
        candidate.cell[0, 0] = 9.0
        if fails:
            raise RuntimeError("edit failed")
        return candidate

    if fails:
        with pytest.raises(RuntimeError, match="edit failed"):
            controller.apply_structure_edit(edit, expected_structure_generation=generation)
        assert controller.atoms is atoms and controller.structure_generation == generation
        assert atoms.get_chemical_symbols() == ["Fe"]
        assert atoms.cell[0, 0] == 1.0
        assert controller.state_id == state_id and controller.result_store.results == ()
        assert controller.potential_path == "Fe.pot" and not structures and not results
        return

    returned = controller.apply_structure_edit(
        edit,
        expected_structure_generation=generation,
    )

    assert returned is DocumentChange.APPLIED
    assert controller.atoms is not atoms
    assert atoms.get_chemical_symbols() == ["Fe"]
    assert controller.atoms.get_chemical_symbols() == ["Cu"]
    assert atoms.cell[0, 0] == 1.0 and controller.atoms.cell[0, 0] == 9.0
    assert controller.result is None
    assert controller.potential_path is None
    assert controller.structure_generation == generation.next()
    assert structures == [controller.atoms]
    assert results == [None]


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
    assert request.state_id == controller.state_id


def test_backend_preparation_does_not_block_new_workspace_version(
    monkeypatch, tmp_path
):
    preparation_entered = Event()
    release_preparation = Event()
    process_entered = Event()
    release_process = Event()
    atoms = Atoms("Fe")
    parameters = _Parameters(1)
    controller = WorkspaceController(
        WorkspaceState(
            atoms=atoms,
            input_parameters=parameters,
            directory=str(tmp_path),
        )
    )
    request = controller.create_calculation_request()
    execution = SprkkrExecution(request, _Cancellation())

    class Runner:
        record = None
        id = "concurrency-test"

        def run(self, *, validate_inputs=None, on_submitted=None):
            if on_submitted is not None:
                on_submitted(self)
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
    monkeypatch.setattr(execution_module, "load_result", lambda *_args, **_kwargs: object())

    thread = Thread(target=execution.run)
    thread.start()
    assert preparation_entered.wait(5)

    replacement = Atoms("Ni")
    generation = controller.structure_generation
    assert controller.replace_structure(replacement) is DocumentChange.APPLIED
    assert controller.atoms is replacement
    assert controller.structure_generation == generation.next()

    release_preparation.set()
    assert process_entered.wait(5)
    release_process.set()
    thread.join(5)
    assert not thread.is_alive()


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


@pytest.mark.parametrize("workspace_change", [None, "directory", "structure"])
def test_run_handoff_retains_launch_provenance(tmp_path, native_output_result, monkeypatch, workspace_change):
    from ase2sprkkr_gui.gui.flows import calculation

    structure_changed = workspace_change == "structure"
    original = Atoms("Fe", cell=(1, 1, 1), pbc=True)
    controller = WorkspaceController(
        WorkspaceState(
            atoms=original,
            input_parameters=_Parameters(1),
            directory=str(tmp_path),
        )
    )
    source_generation = controller.structure_generation
    draft = ElementAssignmentDraft(controller.atoms)
    class Window:
        def __init__(self, request, *, on_finished, **kwargs):
            self.request, self.on_finished = request, on_finished
            self.shown = self.started = False

        def show(self):
            self.shown = True

        def start(self):
            assert self.shown
            self.started = True

    history = RecentFiles(tmp_path / "recent.json")
    monkeypatch.setattr(calculation, "SprkkrRunWindow", Window)
    window = calculation.run_calculation(controller, history, None, select_profile=False)
    assert window is not None and window.shown and window.started
    request = window.request
    replacement = Atoms("Cu")
    if structure_changed:
        controller.replace_structure(replacement)
    elif workspace_change == "directory":
        controller.change_directory(str(tmp_path / "next"))

    output = tmp_path / "Fe.out"
    output.touch()
    result = native_output_result(output, "DOS")
    loaded = load_result(result, fallback_directory=tmp_path)
    adoptions = []
    adopt = controller.adopt_result

    def observe(loaded, *, request):
        adoption = adopt(loaded, request=request)
        adoptions.append(adoption)
        return adoption

    if workspace_change is None:
        def broken_adoption(_loaded, *, request):
            assert request.state_id == window.request.state_id
            raise RuntimeError("broken adoption invariant")

        with monkeypatch.context() as patch:
            patch.setattr(controller, "adopt_result", broken_adoption)
            with pytest.raises(RuntimeError, match="broken adoption invariant"):
                window.on_finished(loaded)
        assert not controller.result_store.results

    monkeypatch.setattr(controller, "adopt_result", observe)
    window.on_finished(loaded)
    assert len(adoptions) == 1
    adoption = adoptions[0]
    assert not adoption.workspace_updated
    assert history.paths("output") == (str(output.resolve()),)
    assert len(controller.result_store.results) == 1
    if workspace_change is None:
        assert controller.result is result
    assert controller.atoms is (replacement if structure_changed else original)
    assert adoption.record.directory == str(tmp_path)
    assert controller.result_store.results[0].result is result
    assert controller.result_store.results[0].input_state_id == request.state_id
    assert (controller.result_store.state_for_result(adoption.record).structure_id != controller.structure_id) is structure_changed
    if not structure_changed:
        assert controller.directory == str(tmp_path / "next" if workspace_change else tmp_path)
        return

    change = controller.apply_structure_edit(
        lambda atoms: draft.apply(atoms),
        expected_structure_generation=source_generation,
    )
    assert change is DocumentChange.STALE
    assert controller.atoms is replacement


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


def test_external_result_load_survives_intervening_workspace_change(monkeypatch, tmp_path, native_output_result):
    output_path = tmp_path / "Fe.out"
    output_path.write_text("synthetic output\n")
    result = native_output_result(output_path, "DOS")
    monkeypatch.setattr(
        result_loading_module.ResultLoader,
        "load_file",
        lambda self, _path: result,
    )
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Cu")))
    original_structure = controller.atoms
    loaded_result = load_result_file(output_path)

    controller.replace_input_parameters(object())
    adoption = controller.adopt_result(loaded_result)

    assert not adoption.workspace_updated
    assert controller.atoms is original_structure
    assert controller.result_store.results[0].result is result


