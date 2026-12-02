from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ase import Atoms
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.application import result_loading
from kkrunner.files import FileVersion
from ase2sprkkr_gui.gui.application.result_presentation import (
    present_result_record,
    present_result_tree,
)
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.widgets.result_actions import ResultActionsWidget


class _Value:
    info = ""
    display_name = "value"

    def value_label(self):
        return "value"

    def actions(self):
        return ()


def _result(task: str, *, produces_potential: bool | None = None):
    if produces_potential is None:
        produces_potential = task.lower() == "scf"
    return SimpleNamespace(
        task_name=task,
        produces_potential=produces_potential,
        output_file=f"{task}.out",
        output_values={"value": _Value()},
    )


def _make_two_scf_versions(controller, potential, tmp_path):
    store = controller.result_store
    structure_id = controller.structure_id
    initial_state_id = controller.state_id
    assert structure_id is not None
    assert initial_state_id is not None

    potential.write_text("version one", encoding="utf-8")
    scf1 = store.add_result(
        _result("scf"),
        structure_id=structure_id,
        input_state_id=initial_state_id,
        input_parameters=None,
        directory=str(tmp_path),
        output_atoms=Atoms("Fe"),
        output_potential_path=str(potential),
        output_potential_version=FileVersion.capture(potential),
    )
    assert scf1.output_state_id is not None

    potential.write_text("version two is deliberately longer", encoding="utf-8")
    scf2 = store.add_result(
        _result("scf"),
        structure_id=structure_id,
        input_state_id=scf1.output_state_id,
        input_parameters=None,
        directory=str(tmp_path),
        output_atoms=Atoms("Fe"),
        output_potential_path=str(potential),
        output_potential_version=FileVersion.capture(potential),
    )
    assert scf2.output_state_id is not None
    return scf1, scf2


def test_potential_source_uses_result_capability_not_task_name(tmp_path):
    potential = tmp_path / "semantic.pot"
    potential.write_text("potential", encoding="utf-8")
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Fe")))
    store = controller.result_store

    record = store.add_result(
        _result("not-scf", produces_potential=True),
        structure_id=controller.structure_id,
        input_state_id=controller.state_id,
        input_parameters=None,
        directory=str(tmp_path),
        output_atoms=Atoms("Fe"),
        output_potential_path=str(potential),
        output_potential_version=FileVersion.capture(potential),
    )

    assert record.output_state_id is not None
    assert store.potential_source_result(record.output_state_id) is record


def test_continue_current_version_reuses_scf2_state(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot"
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Fe")))
    scf1, scf2 = _make_two_scf_versions(controller, potential, tmp_path)
    store = controller.result_store

    scf2_state = store.state(scf2.output_state_id)
    version2 = FileVersion.capture(potential)
    assert scf2_state.potential_version == version2
    assert scf2_state.potential_source_result_id == scf2.id
    assert scf2_state.structure_snapshot is None

    loaded_atoms = Atoms("Fe")
    monkeypatch.setattr(
        result_loading,
        "load_potential_atoms",
        lambda path, **_kwargs: loaded_atoms,
    )

    structures_before = store.structures
    generation_before = controller.structure_generation
    controller.use_result_state(scf1.id, (potential.resolve(), version2))

    assert controller.state_id == scf2.output_state_id
    assert controller.structure_id == scf2_state.structure_id
    assert controller.atoms is loaded_atoms
    assert store.structures == structures_before
    assert controller.structure_generation != generation_before
    assert store.potential_source_result(controller.state_id) is scf2

    generation_after = controller.structure_generation
    controller.use_result_state(scf1.id, (potential.resolve(), version2))
    assert controller.state_id == scf2.output_state_id
    assert controller.structure_generation == generation_after
    assert store.structures == structures_before

    dos = store.add_result(
        _result("dos"),
        structure_id=controller.structure_id,
        input_state_id=controller.state_id,
        input_parameters=None,
        directory=str(tmp_path),
    )
    assert dos.input_state_id == scf2.output_state_id
    assert store.potential_source_result(dos.input_state_id) is scf2


def test_current_version_action_disables_when_scf2_state_is_active(tmp_path):
    _application = QApplication.instance() or QApplication([])
    potential = tmp_path / "Fe.pot"
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Fe")))
    scf1, scf2 = _make_two_scf_versions(controller, potential, tmp_path)
    store = controller.result_store
    scf2_state = store.state(scf2.output_state_id)

    widget = ResultActionsWidget(
        lambda _value, _action: None,
        show_values_without_actions=True,
    )
    widget.set_model(
        present_result_tree(
            store,
            current_structure_id=scf2_state.structure_id,
            current_state_id=scf2_state.id,
            selected_result_id=scf1.id,
        )
    )

    assert widget.selected_result_id == scf1.id
    assert not widget._use_state_button.isEnabled()
    widget.close()


def test_current_version_policy_approves_version_and_widget_emits_only_intent(tmp_path):
    _application = QApplication.instance() or QApplication([])
    potential = tmp_path / "Fe.pot"
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Fe")))
    scf1, _scf2 = _make_two_scf_versions(controller, potential, tmp_path)
    store = controller.result_store

    presentation = present_result_record(
        store,
        scf1,
        current_structure_id=controller.structure_id,
        current_state_id=controller.state_id,
    )
    assert presentation.actions.use_state is not None
    assert presentation.actions.use_state.label == (
        "Continue with current version of this potential"
    )
    assert presentation.actions.use_state.expected_potential == (potential.resolve(), FileVersion.capture(potential))

    widget = ResultActionsWidget(
        lambda _value, _action: None,
        show_values_without_actions=True,
    )
    widget.set_model(
        present_result_tree(
            store,
            current_structure_id=controller.structure_id,
            current_state_id=controller.state_id,
            selected_result_id=scf1.id,
        )
    )

    captured = []
    widget.useStateRequested.connect(captured.append)
    widget._use_state_button.click()

    assert captured == [scf1.id]
    widget.close()


def test_continue_with_approved_primary_version_preserves_host_dependency(tmp_path, monkeypatch):
    from ase2sprkkr_gui.gui.application.historical_state import (
        NewHistoricalPotential, resolve_historical_state,
    )
    from ase2sprkkr.sprkkr.input_sources import ExistingPotentialInput
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
    from ase2sprkkr_gui.gui.application.result_loading import PotentialVersionChanged
    import pytest

    primary, host = tmp_path / "cluster.pot", tmp_path / "host.pot"
    primary.write_text("original")
    host.write_text("host")
    old, host_version = FileVersion.capture(primary), FileVersion.capture(host)
    atoms = Atoms("Fe")
    controller = WorkspaceController()
    loaded = LoadedResult(
        _result("dos"), None, primary, None, None, str(tmp_path),
    )
    request = SimpleNamespace(
        potential=False, structure_id=None, state_id=None,
        file_source=ExistingPotentialInput(SimpleNamespace(atoms=atoms), None,
                                           ((primary, old), (host, host_version))),
        input_parameters=None, directory=str(tmp_path), restart_scf=False,
    )
    record = controller.adopt_calculation_result(loaded, request=request).record
    store = controller.result_store
    state = store.state_for_result(record)
    assert state.potential_version == old
    assert state.source_dependencies == ((host, host_version),)
    primary.write_text("approved replacement")
    approved = (primary, FileVersion.capture(primary))
    monkeypatch.setattr(result_loading, "load_potential_atoms",
                        lambda path, **kwargs: SimpleNamespace(potential=object()) if path == host else atoms)

    # Equal primary contents do not identify a state using a different host.
    different_host = tmp_path / "different-host.pot"
    different_host.write_text("different host")
    active_id = store.new_child_state(
        state.id, potential_path=str(primary), potential_version=approved[1],
        source_dependencies=((different_host, FileVersion.capture(different_host)),),
    )
    from ase2sprkkr_gui.gui.application.result_action_policy import result_action_availability
    actions = result_action_availability(store, record, current_structure_id=state.structure_id,
                                         current_state_id=active_id)
    assert actions.use_state.expected_potential == approved
    resolution = resolve_historical_state(store, record.id, active_state_id=active_id,
                                         expected_potential=approved)
    assert isinstance(resolution, NewHistoricalPotential)
    assert resolution.potential_version == approved[1]

    host.write_text("unapproved replacement host")
    with pytest.raises(PotentialVersionChanged, match="host.pot"):
        resolve_historical_state(store, record.id, expected_potential=approved)
