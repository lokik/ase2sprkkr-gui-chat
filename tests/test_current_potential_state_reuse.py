from __future__ import annotations

from types import SimpleNamespace


import pytest
from ase import Atoms

from gui_test_support import display_result as _result, result_widget, add_result

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult, PotentialVersionChanged
from ase2sprkkr_gui.gui.application import result_loading
from kkrunner.files import FileVersion
from ase2sprkkr_gui.gui.presenters.result_actions import ResultActionsPresenter
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController


def test_continue_current_version_reuses_scf2_state(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot"
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Fe")))
    store = controller.result_store
    initial = controller.state_id

    def add_scf(contents, parent):
        potential.write_text(contents, encoding="utf-8")
        return add_result(store, LoadedResult(
            _result("scf"), atoms=Atoms("Fe"), potential_path=potential,
            parsed_potential_version=FileVersion.capture(potential),
        ), parent, directory=str(tmp_path))

    scf1 = add_scf("version one", initial)
    version1 = FileVersion.capture(potential)
    widget = result_widget()
    presenter = ResultActionsPresenter(controller, widget)
    presenter.select_result(scf1.id)
    intents = []
    presenter.useStateRequested.connect(lambda *args: intents.append(args))
    assert widget._use_state_button.toolTip() == "Use this potential"

    scf2 = add_scf("version two is deliberately longer", scf1.output_state_id)
    scf2_state = store.state(scf2.output_state_id)
    version2 = FileVersion.capture(potential)
    assert scf2_state.potential_version == version2
    assert scf2_state.potential_source_result_id == scf2.id
    assert scf2_state.structure_snapshot is None

    widget._use_state_button.click()
    assert intents == [(scf1.id, (potential.resolve(), version1))]
    with pytest.raises(PotentialVersionChanged):
        controller.use_result_state(*intents[-1])
    assert controller.state_id == initial

    loaded_atoms = Atoms("Fe")
    monkeypatch.setattr(result_loading, "load_potential_atoms",
                        lambda path, **kwargs: loaded_atoms)
    presenter.refresh()
    assert widget._use_state_button.toolTip() == "Continue with current version of this potential"
    widget._use_state_button.click()
    assert intents[-1] == (scf1.id, (potential.resolve(), version2))
    structures_before = store.structures
    generation_before = controller.structure_generation
    controller.use_result_state(*intents[-1])
    assert controller.state_id == scf2.output_state_id
    assert controller.structure_id == scf2_state.structure_id
    assert controller.atoms is loaded_atoms
    assert store.structures == structures_before
    assert controller.structure_generation != generation_before
    assert store.potential_source_result(controller.state_id) is scf2

    presenter.refresh()
    assert widget.selected_result_id == scf1.id
    assert not widget._use_state_button.isEnabled()
    widget.close()
    generation_after = controller.structure_generation
    controller.use_result_state(*intents[-1])
    assert controller.state_id == scf2.output_state_id
    assert controller.structure_generation == generation_after
    assert store.structures == structures_before

    dos = add_result(store, LoadedResult(_result("dos")), controller.state_id, directory=str(tmp_path))
    assert dos.input_state_id == scf2.output_state_id
    assert store.potential_source_result(dos.input_state_id) is scf2


def test_continue_with_approved_primary_version_preserves_host_dependency(tmp_path, monkeypatch):
    from ase2sprkkr_gui.gui.application.historical_state import (
        resolve_historical_state,
    )
    from ase2sprkkr_gui.gui.application.result_loading import PotentialVersionChanged
    import pytest

    primary, host = tmp_path / "cluster.pot", tmp_path / "host.pot"
    primary.write_text("original")
    host.write_text("host")
    old, host_version = FileVersion.capture(primary), FileVersion.capture(host)
    atoms = Atoms("Fe")
    controller = WorkspaceController()
    loaded = LoadedResult(
        _result("dos"), primary, None, None,
    )
    request = SimpleNamespace(
        potential=False, structure_id=None, state_id=None,
        atoms=atoms, source_versions=((primary, old), (host, host_version)),
        input_parameters=None, directory=str(tmp_path), restart_scf=False,
    )
    record = controller.adopt_result(loaded, request=request).record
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
    assert resolution == (atoms, state)

    host.write_text("unapproved replacement host")
    with pytest.raises(PotentialVersionChanged, match="host.pot"):
        resolve_historical_state(store, record.id, expected_potential=approved)
