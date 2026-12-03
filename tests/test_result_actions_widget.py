"""Tests for the result-summary widget's presentation contract."""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

from gui_test_support import display_result as _ui_result


import pytest
from ase import Atoms
from ase2sprkkr.outputs.task_result import TaskResult
from PyQt6.QtWidgets import QApplication, QToolButton

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.operation_results import EmptySpheresCount, EmptySpheresResult
from ase2sprkkr_gui.gui.application.result_presentation import (
    ResultPresentation,
    ResultValuePresentation,
    present_result, present_result_tree,
)
from ase2sprkkr_gui.gui.application.result_store import ResultStore
from ase2sprkkr_gui.gui.widgets.result_actions import ResultActionsWidget


class _Result(TaskResult):
    def __init__(self, output_values):
        self._output_values = output_values

    @property
    def output_values(self):
        if isinstance(self._output_values, Exception):
            raise self._output_values
        return self._output_values


class _BrokenItems:
    @staticmethod
    def items():
        raise RuntimeError("broken iteration")


class _Value:
    name = "value"
    display_name = "Display value"
    info = "Value information"

    def __init__(self, *, broken_label=False, broken_actions=False):
        self._broken_label = broken_label
        self._broken_actions = broken_actions

    def value_label(self):
        if self._broken_label:
            raise RuntimeError("broken label")
        return "Readable value"

    def actions(self):
        if self._broken_actions:
            raise RuntimeError("broken actions")
        return ()


def _record_result(task_name: str):
    return SimpleNamespace(
        task_name=task_name,
        produces_potential=False,
        output_values={},
        output_file=f"Fe_{task_name.upper()}.out",
    )


def _widget(*, show_values_without_actions=True):
    return ResultActionsWidget(
        lambda _value, _action: None,
        show_values_without_actions=show_values_without_actions,
    )


def _set_store(
    widget: ResultActionsWidget,
    store: ResultStore,
    *,
    structure_id: int | None,
    state_id: int | None,
    selected_result_id: int | None = None,
) -> None:
    widget.set_model(
        present_result_tree(
            store,
            current_structure_id=structure_id,
            current_state_id=state_id,
            selected_result_id=selected_result_id,
        )
    )


@pytest.mark.parametrize("assignment_controls", [False, True])
def test_results_toolbar_actions_without_selection(assignment_controls):
    application = QApplication.instance()
    widget = _widget() if assignment_controls else ResultActionsWidget(
        lambda _value, _action: None, show_values_without_actions=False, show_assignment_controls=False,
    )
    if not assignment_controls:
        assert widget.select_all_button.isHidden()
        assert widget.assign_project_button.isHidden()
        assert not widget.load_result_button.isHidden()
    loaded = []
    widget.loadResultRequested.connect(lambda: loaded.append("load"))
    widget.importDirectoryRequested.connect(lambda: loaded.append("directory"))
    widget.resize(375, 360)
    widget.show()
    application.processEvents()

    top_buttons = (
        widget.load_result_button, widget.import_directory_button,
    )
    assert [button.text() for button in top_buttons] == [
        "Load Result", "Import Directory…",
    ]
    assert all(not button.icon().isNull() for button in top_buttons)
    assert all(button.isVisible() for button in top_buttons)

    bottom_buttons = (
        widget._use_state_button, widget.assign_project_button,
        widget.select_all_button,
    )
    assert [button.text() for button in bottom_buttons] == [
        "Use this structure", "Assign to Project", "Select All",
    ]
    assert widget._record_actions.isHidden()  # No result selected yet.
    assert not widget._recompute_button.isEnabled()
    assert not widget._use_state_button.isEnabled()
    assert widget._bottom_controls.isHidden()  # No results to select yet.
    assert not widget.select_all_button.isEnabled()
    assert not widget.assign_project_button.isEnabled()
    assert widget.load_result_button.isEnabled()
    widget.load_result_button.click()
    assert widget.import_directory_button.isEnabled()
    assert widget.import_directory_button.shortcut().toString() == "Ctrl+Shift+I"
    assert widget.load_result_button.shortcut().toString() == "Ctrl+Shift+O"
    widget.import_directory_button.click()
    assert loaded == ["load", "directory"]
    requested = []
    widget.openResultWindowRequested.connect(requested.append)
    widget.set_result(ResultPresentation(result_id=42))
    assert widget.open_result_window_button.isEnabled()
    widget.open_result_window_button.click()
    assert requested == [42]
    widget.set_result(None)
    assert not widget.open_result_window_button.isEnabled()
    widget.close()


def test_show_all_values_is_disabled_when_no_extra_values_can_be_shown(tmp_path):
    widget = _widget(show_values_without_actions=False)
    checkbox = widget.show_all_values_checkbox
    assert not checkbox.isEnabled()

    def value(name, **kwargs):
        return ResultValuePresentation(
            value=kwargs.pop("value", object()),
            name=name,
            info="",
            summary=name,
            **kwargs,
        )

    result = TaskResult(None, None, tmp_path, task_name="DOS")
    missing = result.files.add_file("auxiliary", "missing/Fe.pot_new")
    assert missing.actions() == ()
    widget.set_result(present_result(result))
    assert widget._row_count == 1
    assert widget._grid.itemAtPosition(0, 0).widget().text() == missing.display_name
    assert not checkbox.isEnabled()

    already_visible = (value("action", actions=("open",)), value("notice", always_visible=True))
    widget.set_result(ResultPresentation(result_id=1, values=already_visible))
    assert widget._row_count == len(already_visible)
    assert not checkbox.isEnabled()

    with_extra = already_visible + (value("ordinary"),)
    widget.set_result(ResultPresentation(result_id=2, values=with_extra))
    assert checkbox.isEnabled()
    assert widget._row_count == len(already_visible)

    initial = widget._current_presentation
    checkbox.setChecked(True)
    assert widget._row_count == len(with_extra)
    assert widget._current_presentation is initial
    checkbox.setChecked(False)
    assert widget._row_count == len(already_visible)
    assert widget._current_presentation is initial
    checkbox.setChecked(True)
    widget.set_result(ResultPresentation(result_id=1, values=already_visible))
    assert not checkbox.isEnabled()
    assert checkbox.isChecked()  # Preserve the preference between results.

    widget.set_result(ResultPresentation(result_id=2, values=with_extra))
    assert checkbox.isEnabled()
    assert widget._row_count == len(with_extra)
    widget.set_result(None)
    assert not checkbox.isEnabled()
    widget.set_status("Parsing a different output…")
    checkbox.setChecked(False)
    assert widget._empty_label.text() == "Parsing a different output…"
    assert widget._row_count == 0
    widget.close()


@pytest.mark.parametrize(
    "result,error",
    (
        (_Result(RuntimeError("broken values")), "broken values"),
        (_Result(_BrokenItems()), "broken iteration"),
    ),
)
def test_result_collection_failure_becomes_one_error_row(result, error, caplog):
    widget = _widget()

    widget.set_result(present_result(result))

    assert widget._row_count == 1
    name = widget._grid.itemAtPosition(0, 0).widget()
    assert name.text() == "Output values could not be loaded ⚠"
    assert error in name.toolTip()
    assert "Failed to load result output values" in caplog.text
    widget.close()


def test_broken_output_value_does_not_hide_other_rows(caplog):
    widget = _widget(show_values_without_actions=False)
    good = _Value()
    good.actions = lambda: ("open",)
    result = _Result({"good": good, "bad": _Value(broken_label=True),
                      "bad_actions": _Value(broken_actions=True)})

    widget.set_result(present_result(result))

    assert widget._row_count == 3
    assert widget._grid.itemAtPosition(0, 0).widget().text() == "Display value"
    error_name = widget._grid.itemAtPosition(1, 0).widget()
    assert error_name.text() == "bad: unavailable ⚠"
    assert "broken label" in error_name.toolTip()
    assert "Failed to display output value 'bad'" in caplog.text
    assert widget._grid.itemAtPosition(2, 0).widget().text() == "Display value"
    buttons = widget._grid.itemAtPosition(2, 1).widget()
    assert not buttons.findChildren(QToolButton)
    summary = widget._grid.itemAtPosition(2, 2).widget()
    assert "Readable value" in summary.toolTip()
    assert "broken actions" in summary.toolTip()
    assert "Failed to load actions for output value 'bad_actions'" in caplog.text
    widget.close()


@pytest.mark.parametrize("same_structure", [False, True])
def test_result_offers_reuse_of_historical_structure_or_potential(tmp_path, same_structure):
    p0, p1, p2 = (tmp_path / name for name in ("p0", "p1", "p2"))
    if same_structure:
        for path in (p0, p1, p2):
            path.write_text(path.name)
    store = ResultStore()
    structure_id, root = store.new_structure_state(Atoms("Fe"), potential_path=str(p0))
    if same_structure:
        current_structure = structure_id
        historical_state = store.new_child_state(root, potential_path=str(p1))
        current_state = store.new_child_state(historical_state, potential_path=str(p2))
    else:
        historical_state = root
        current_structure, current_state = store.new_structure_state(Atoms("Cu"), potential_path=str(p2))
    record = store.add_result(
        LoadedResult(_record_result("dos")), input_state_id=historical_state,
        input_parameters=object(), directory=None,
    )
    widget = _widget()
    _set_store(widget, store, structure_id=current_structure,
               state_id=current_state, selected_result_id=record.id)
    kind = "potential" if same_structure else "structure"
    assert widget.selected_result_id == record.id
    assert not widget._record_actions.isHidden()
    assert widget._use_state_button.isEnabled()
    assert widget._use_state_button.text() == f"Use this {kind}"
    assert not widget._bottom_controls.isHidden()
    assert not widget._recompute_button.isHidden()
    assert widget._recompute_button.text() == "Recompute"
    assert widget._recompute_button.toolTip() == f"Recompute on current {kind}"
    widget.close()


def test_recompute_availability_is_independent_of_show_all_values():
    application = QApplication.instance()
    store = ResultStore()
    structure_id, state_id = store.new_structure_state(
        Atoms("Fe"), potential_path="Fe.pot"
    )
    record = store.add_result(
        LoadedResult(_record_result("dos")),
        input_state_id=state_id, input_parameters=object(), directory=None,
    )
    widget = _widget(show_values_without_actions=False)
    _set_store(
        widget, store, structure_id=structure_id,
        state_id=state_id, selected_result_id=record.id,
    )
    widget.resize(540, 450)
    widget.show()
    application.processEvents()
    assert widget._recompute_button.isVisible()
    assert widget._recompute_button.isEnabled()
    assert widget.show_all_values_checkbox.isVisible()
    empty = store.add_result(
        LoadedResult(EmptySpheresResult(found=7)),
        input_state_id=state_id, input_parameters={"min_radius": 0.8}, directory=None,
    )
    _set_store(widget, store, structure_id=structure_id, state_id=state_id, selected_result_id=empty.id)
    application.processEvents()
    assert widget.selected_result_id == empty.id
    assert widget._selector.currentItem().text(0) == "Empty spheres"
    assert widget._row_count == 1
    assert widget._grid.itemAtPosition(0, 0).widget().text() == "Empty spheres found"
    assert widget._grid.itemAtPosition(0, 2).widget().toolTip() == "7"
    assert widget._recompute_button.isVisible() and not widget._recompute_button.isEnabled()
    assert widget.show_all_values_checkbox.isVisible()
    widget.close()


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
    widget = _widget()
    _set_store(widget, store, structure_id=structure_id, state_id=state_id)

    assert widget._selector.topLevelItemCount() == 1
    structure = widget._selector.topLevelItem(0)
    assert structure.text(0) == "Fe"
    assert structure.childCount() == 2
    assert all(not structure.child(i).text(0).startswith("Branch") for i in range(2))
    assert widget.selected_result_id == newest_record.id
    assert widget._grid.itemAtPosition(0, 0).widget().text() == "new"

    _set_store(widget, store, structure_id=structure_id, state_id=state_id, selected_result_id=older_record.id)
    assert widget.selected_result_id == older_record.id
    assert widget._grid.itemAtPosition(0, 0).widget().text() == "old"
    widget.close()
