from __future__ import annotations

import pytest

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ase import Atoms
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.application.result_presentation import present_result_tree
from ase2sprkkr_gui.gui.application.result_store import ResultStore
from ase2sprkkr_gui.gui.widgets.result_actions import ResultActionsWidget


class _Value:
    info = ""

    def __init__(self, name):
        self.display_name = name

    def value_label(self):
        return self.display_name

    def actions(self):
        return ()


def _ui_result(task, name):
    return SimpleNamespace(
        task_name=task,
        produces_potential=task.lower() == "scf",
        output_file=f"{name}.out",
        output_values={"value": _Value(name)},
    )


def _model(store, structure_id=None, state_id=None, selected_result_id=None):
    return present_result_tree(
        store,
        current_structure_id=structure_id,
        current_state_id=state_id,
        selected_result_id=selected_result_id,
    )


@pytest.mark.parametrize("branched", [False, True])
def test_result_selector_groups_by_structure_not_branch_and_switches_result(branched):
    store = ResultStore()
    structure_id, state_id = store.new_structure_state(Atoms("Fe"), potential_path="p0" if branched else None)
    records = []
    for task, name in (("dos", "old"), ("jxc", "new")):
        extra = dict(output_atoms=Atoms("Fe"), output_potential_path=name) if branched else {}
        records.append(store.add_result(
            _ui_result("scf" if branched else task, name),
            structure_id=structure_id, input_state_id=state_id,
            input_parameters=None, directory=None, **extra,
        ))
    older, newest = records
    if branched:
        assert store.branch_id_for_result(older) != store.branch_id_for_result(newest)

    widget = ResultActionsWidget(lambda *_: None, show_values_without_actions=True)
    widget.set_model(_model(store, structure_id, state_id))
    assert widget._selector.topLevelItemCount() == 1
    structure = widget._selector.topLevelItem(0)
    assert structure.text(0) == "Fe"
    assert structure.childCount() == 2
    assert all(not structure.child(i).text(0).startswith("Branch") for i in range(2))
    assert widget.selected_result_id == newest.id
    assert widget._grid.itemAtPosition(0, 0).widget().text() == "new"
    widget.set_model(_model(store, structure_id, state_id, selected_result_id=older.id))
    assert widget.selected_result_id == older.id
    assert widget._grid.itemAtPosition(0, 0).widget().text() == "old"
    widget.close()


