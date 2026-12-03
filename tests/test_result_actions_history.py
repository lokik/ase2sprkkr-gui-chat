from __future__ import annotations

from pathlib import Path


from ase import Atoms

from gui_test_support import display_result as _ui_result

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.result_presentation import present_result_tree
from ase2sprkkr_gui.gui.application.result_store import ResultStore
from ase2sprkkr_gui.gui.widgets.result_actions import ResultActionsWidget


def _model(store, structure_id=None, state_id=None, selected_result_id=None):
    return present_result_tree(
        store,
        current_structure_id=structure_id,
        current_state_id=state_id,
        selected_result_id=selected_result_id,
    )


def test_result_selector_groups_by_formula_and_switches_displayed_result():
    store = ResultStore()
    structure_id, state_id = store.new_structure_state(Atoms("Fe"), potential_path="p0")
    older = _ui_result("scf", "old")
    newest = _ui_result("scf", "new")
    older_record = store.add_result(
        LoadedResult(older, atoms=Atoms("Fe"), potential_path=Path("pa")),
        input_state_id=state_id,
        input_parameters=None,
        directory=None,
    )
    newest_record = store.add_result(
        LoadedResult(newest, atoms=Atoms("Fe"), potential_path=Path("pb")),
        input_state_id=state_id,
        input_parameters=None,
        directory=None,
    )
    assert store.branch_id_for_result(older_record) != store.branch_id_for_result(newest_record)
    widget = ResultActionsWidget(
        lambda _value, _action: None,
        show_values_without_actions=True,
    )
    widget.set_model(_model(store, structure_id, state_id))

    assert widget._selector.topLevelItemCount() == 1
    structure = widget._selector.topLevelItem(0)
    assert structure.text(0) == "Fe"
    assert structure.childCount() == 2
    assert all(not structure.child(i).text(0).startswith("Branch") for i in range(2))
    assert widget.selected_result_id == newest_record.id
    assert widget._grid.itemAtPosition(0, 0).widget().text() == "new"

    widget.set_model(
        _model(store, structure_id, state_id, selected_result_id=older_record.id)
    )
    assert widget.selected_result_id == older_record.id
    assert widget._grid.itemAtPosition(0, 0).widget().text() == "old"
    widget.close()
