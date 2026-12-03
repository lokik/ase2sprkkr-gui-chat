from __future__ import annotations

import pytest

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ase import Atoms
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.result_action_policy import NewCalculationSource
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import DocumentChange, WorkspaceController
from ase2sprkkr_gui.gui.flows import calculation as calculation_flow
from ase2sprkkr_gui.gui.presenters.result_actions import ResultActionsPresenter
from ase2sprkkr_gui.gui.widgets.result_actions import ResultActionsWidget


class _Value:
    info = ""
    display_name = "value"

    def value_label(self):
        return "value"

    def actions(self):
        return ()


def _result(task: str = "dos"):
    return SimpleNamespace(
        task_name=task,
        produces_potential=False,
        output_file=f"{task}.out",
        output_values={"value": _Value()},
    )


def _record_result_for_state(controller: WorkspaceController, state_id: int):
    return controller.result_store.add_result(
        LoadedResult(_result()),
        input_state_id=state_id,
        input_parameters=None,
        directory=None,
    )


def _record_current_result(controller: WorkspaceController):
    return _record_result_for_state(controller, controller.state_id)


def _app():
    return QApplication.instance() or QApplication([])


def _result_widget(controller: WorkspaceController):
    widget = ResultActionsWidget(
        lambda _value, _action: None,
        show_values_without_actions=True,
    )
    presenter = ResultActionsPresenter(controller, widget, parent=widget)
    return widget, presenter


def test_structure_intent_resolves_current_deepest_and_ambiguous_historical_state():
    application = _app()
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Fe")))
    structure_id, root = controller.structure_id, controller.state_id
    deeper_state = controller.result_store.new_child_state(root)
    deeper = _record_result_for_state(controller, deeper_state)
    late_root = _record_result_for_state(controller, root)
    assert late_root.id > deeper.id
    widget, presenter = _result_widget(controller)
    captured, requested, unavailable = [], [], []
    widget.newCalculationRequested.connect(captured.append)
    presenter.newCalculationRequested.connect(requested.append)
    presenter.newCalculationUnavailable.connect(lambda: unavailable.append(True))

    widget.resize(800, 600)
    widget.show()
    application.processEvents()
    structure = widget._selector.topLevelItem(0)
    result = structure.child(0)
    structure_rect = widget._selector.visualItemRect(structure)
    result_rect = widget._selector.visualItemRect(result)
    assert structure_rect.isValid()
    assert result_rect.isValid()

    QTest.mouseDClick(
        widget._selector.viewport(),
        Qt.MouseButton.LeftButton,
        pos=structure_rect.center(),
    )
    QTest.mouseDClick(
        widget._selector.viewport(),
        Qt.MouseButton.LeftButton,
        pos=result_rect.center(),
    )
    application.processEvents()

    assert captured == [structure_id]
    assert requested == [NewCalculationSource()]

    controller.replace_structure(Atoms("Cu"))
    presenter.refresh()
    widget.newCalculationRequested.emit(structure_id)
    assert requested[-1] == NewCalculationSource(result_id=deeper.id)
    assert not unavailable

    alternative = controller.result_store.new_child_state(root, new_branch=True)
    _record_result_for_state(controller, alternative)
    presenter.refresh()
    widget.newCalculationRequested.emit(structure_id)
    assert len(requested) == 2
    assert unavailable == [True]
    widget.close()


@pytest.mark.parametrize("historical", [False, True])
def test_confirmed_continuation_is_one_new_branch_transition(monkeypatch, historical):
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Fe")))
    structure_id, state_id = controller.structure_id, controller.state_id
    branch_id = controller.result_store.state(state_id).branch_id
    record = _record_current_result(controller) if historical else None
    if historical:
        controller.replace_structure(Atoms("Cu"))
    current_state_id = controller.state_id
    generation = controller.structure_generation
    changes = []
    controller.structureChanged.connect(changes.append)

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.No)
    assert not calculation_flow.use_for_new_calculation(controller, None, result_id=record.id if historical else None)
    assert controller.structure_generation == generation
    assert controller.state_id == current_state_id
    assert not changes

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Yes)
    assert calculation_flow.use_for_new_calculation(controller, None, result_id=record.id if historical else None)
    assert controller.structure_generation == generation.next()
    assert changes == [controller.atoms]
    assert controller.structure_id == structure_id
    state = controller.result_store.state(controller.state_id)
    assert state.parent_id == state_id
    assert state.branch_id != branch_id
    assert controller.restarted
    assert controller.atoms.get_chemical_formula() == "Fe"


def test_flow_rejects_workspace_change_while_confirmation_is_open(monkeypatch):
    _application = _app()
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Fe")))
    record = _record_current_result(controller)

    def answer(*_args, **_kwargs):
        controller.replace_structure(Atoms("Ni"))
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", answer)
    monkeypatch.setattr(
        calculation_flow,
        "document_change_applied",
        lambda _parent, change: change is DocumentChange.APPLIED,
    )

    assert not calculation_flow.use_for_new_calculation(
        controller,
        None,
        result_id=record.id,
    )
    changed_state_id = controller.state_id
    assert controller.atoms.get_chemical_formula() == "Ni"
    assert controller.result_store.state(changed_state_id).parent_id is None
