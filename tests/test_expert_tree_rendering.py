"""Behavioral coverage for direct recursive Expert QTreeWidget rendering."""


import numpy as np
import pytest
from ase2sprkkr.common.grammar_types import Array, Integer, Keyword, Real, Sequence, Table
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog
from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree_renderer import ExpertTreeRole
from ase2sprkkr_gui.gui.widgets.input_parameters.scalar import IntegerEditor, KeywordEditor, RealEditor, TextEditor

from gui_test_support import install_grammar

def _row(tree, name, column=0):
    return tree.findItems(
        name,
        Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive,
        column,
    )[0]


def _option(dialog, path):
    item = dialog.tree_editor.option_item(path)
    assert item is not None
    return item


@pytest.mark.parametrize("imported", [False, True])
def test_table_cells_render_through_shared_scalar_editors(application, monkeypatch, imported):
    parameters = InputParameters.create("scf")
    option = parameters.SCF.NITER
    table_type = Table(columns=[Integer(), Real()], header=False)
    install_grammar(monkeypatch, option, table_type)
    if imported:
        option._value = table_type.convert([[1, 2.5], [3, 4.5]])
    else:
        option.set(table_type.convert([(1, 2.5), (3, 4.5)]))
    dialog = InputParametersDialog(parameters)
    tree = dialog.tree_editor.tree
    item = _option(dialog, ("SCF", "NITER"))

    assert item.text(2) == "<Table>"
    assert item.childCount() == 2
    if not imported:
        first_row, second_row = item.child(0), item.child(1)
        assert isinstance(tree.itemWidget(first_row.child(0), 2), IntegerEditor)
        assert isinstance(tree.itemWidget(first_row.child(1), 2), RealEditor)
        editor = tree.itemWidget(second_row.child(1), 2)
        editor.setValue(8.25)
        assert dialog.session.value(("SCF", "NITER"))[1]["f1"] == 8.25
        assert dialog.session.undo_stack.count() == 1
    dialog.close()


def test_subtree_rebuild_keeps_dependency_registry_deduplicated(application):
    parameters = InputParameters.create("scf")
    parameters.MODE.SOC.set({"def": 1.0})
    dialog = InputParametersDialog(parameters)
    tree_editor = dialog.tree_editor
    tree = tree_editor.tree
    path = ("MODE", "SOC")

    for value in (0.8, 0.7, 0.6):
        dialog.session.set_value(path, {"def": value, 2: 0.4})
        application.processEvents()
        dialog.session.set_value(path, {"def": value})
        application.processEvents()

    def actual_editors(item):
        editor = tree.itemWidget(item, 2)
        if editor is not None:
            yield editor
        for index in range(item.childCount()):
            yield from actual_editors(item.child(index))

    installed = []
    root = tree.invisibleRootItem()
    for index in range(root.childCount()):
        installed.extend(actual_editors(root.child(index)))

    registered = [registration.editor for registration in tree_editor._runtime.live_editors()]
    assert len(registered) == len(installed)
    assert {id(editor) for editor in registered} == {id(editor) for editor in installed}
    dialog.close()


@pytest.mark.parametrize("shape", ["array", "sequence", "repeated"])
def test_array_append_preserves_native_value_and_one_transaction(application, monkeypatch, shape):
    repeated = shape == "repeated"
    parameters = InputParameters.create("xas" if repeated else "scf")
    path = ("MODE", "MDIR") if repeated else ("TAU", "CLURAD") if shape == "array" else ("SCF", "NITER")
    option = parameters[path[0]][path[1]]
    inner = Array(Real(), min_length=1, max_length=4)
    grammar = inner if shape == "array" else Sequence(Integer(), inner, names=("count", "values"))
    install_grammar(monkeypatch, option, grammar)
    if shape == "array":
        option.set(np.array([1.5, 2.5]))
        expected, added = [1.5, 2.5, 3.5], 3.5
    else:
        expected, added = [2., 3.], 3.
        option.set({"def": grammar.convert([1, np.array([0.])]), 2: grammar.convert([2, np.array([2.])])}
                   if repeated else grammar.convert([1, np.array([2.])]))
    dialog = InputParametersDialog(parameters)
    tree = dialog.tree_editor.tree

    def array_row():
        item = _option(dialog, path)
        if repeated:
            item = item.child(2)
        return item if shape == "array" else item.child(1)

    if shape == "sequence":
        dialog.show()
        dialog.activateWindow()
        application.processEvents()
        row = array_row()
        existing = tree.itemWidget(row.child(0), 2)
        assert isinstance(existing, RealEditor)
        existing.setValue(4.)
        application.processEvents()
        assert tree.itemWidget(row.child(0), 2) is existing
        assert dialog.session.value(path).values[0] == 4.
        dialog.session.undo_stack.undo()
        application.processEvents()

    index = len(expected) - 1
    row = array_row()
    assert row.child(index).data(0, ExpertTreeRole.APPEND)
    editor = tree.itemWidget(row.child(index), 2)
    if shape == "sequence":
        editor.setFocus(Qt.FocusReason.OtherFocusReason)
        application.processEvents()
        focus = QApplication.focusWidget()
        assert focus is editor or editor.isAncestorOf(focus)
    editor.setValue(added)
    application.processEvents()
    application.processEvents()
    value = dialog.session.value(path)
    if repeated:
        value = value[2]
    if shape != "array":
        assert isinstance(value, grammar.value_type)
        assert value.count == (2 if repeated else 1)
        value = value.values
    assert isinstance(value, np.ndarray)
    np.testing.assert_array_equal(value, expected)
    row = array_row()
    assert row.childCount() == len(expected) + 1
    assert row.child(index + 1).data(0, ExpertTreeRole.APPEND)
    if shape == "sequence":
        next_editor = tree.itemWidget(row.child(index + 1), 2)
        focus = QApplication.focusWidget()
        assert focus is next_editor or next_editor.isAncestorOf(focus)
    assert dialog.session.undo_stack.count() == 1
    dialog.close()


@pytest.mark.parametrize("initial", ["empty", "invalid", "complete"])
def test_sequence_switches_to_shared_scalar_editors_when_complete(application, monkeypatch, initial):
    parameters = InputParameters.create("scf")
    option = parameters.SCF.NITER
    sequence_type = (Sequence(Integer(), Real(), Keyword("A", "B"), names=("count", "energy", "mode"))
                     if initial == "complete" else Sequence(Integer(), Real(), names=("count", "energy")))
    monkeypatch.setattr(option._definition, "default_value", None)
    install_grammar(monkeypatch, option, sequence_type)
    if initial == "complete":
        option.set(sequence_type.convert([3, 2.5, "A"]))
    else:
        option._value = sequence_type.value_type(3, "not-a-real") if initial == "invalid" else None
    dialog = InputParametersDialog(parameters)
    path = ("SCF", "NITER")
    tree = dialog.tree_editor.tree
    item = _option(dialog, path)
    if initial != "complete":
        editor = tree.itemWidget(item, 2)
        assert isinstance(editor, TextEditor) and item.childCount() == 0
        if initial == "invalid":
            dialog.close()
            return
        editor.setText("(3, 2.5)")
        assert editor.commit()
        application.processEvents()
        assert dialog.session.undo_stack.count() == 1
        item = _option(dialog, path)
    assert item.childCount() == (3 if initial == "complete" else 2)
    assert isinstance(tree.itemWidget(item.child(0), 2), IntegerEditor)
    assert isinstance(tree.itemWidget(item.child(1), 2), RealEditor)
    result = dialog.session.value(path)
    assert result.count == 3 and result.energy == 2.5
    if initial == "complete":
        assert isinstance(tree.itemWidget(item.child(2), 2), KeywordEditor)
        assert result.mode == "A"
    tree.itemWidget(item.child(1), 2).setValue(7.25)
    assert dialog.session.value(path).energy == 7.25
    dialog.close()


def test_composite_fixed_array_draft_components_are_leaf_editors(application, monkeypatch):
    parameters = InputParameters.create("scf")
    option = parameters.TAU.CLURAD
    child_type = Sequence(Integer(), Real(), names=("count", "energy"))
    outer_type = Array(child_type, length=2)
    install_grammar(monkeypatch, option, outer_type)
    dialog = InputParametersDialog(parameters)
    path = ("TAU", "CLURAD")
    item = _option(dialog, path)
    tree = dialog.tree_editor.tree
    components = [tree.itemWidget(item.child(index), 2) for index in range(2)]

    assert all(isinstance(component, TextEditor) for component in components)
    assert all(item.child(index).childCount() == 0 for index in range(2))
    components[0].setText("(1, 2.0)")
    assert components[0].commit()
    assert dialog.session.value(path) is None
    components[1].setText("(3, 4.0)")
    assert components[1].commit()

    result = dialog.session.value(path)
    assert len(result) == 2
    assert result[0].count == 1 and result[0].energy == 2.0
    assert result[1].count == 3 and result[1].energy == 4.0
    assert dialog.session.undo_stack.count() == 1
    dialog.close()


def test_expert_flag_is_taken_from_native_option_definition(application):
    parameters = InputParameters.create("SCF")
    assert parameters.TAU.NLOUT._definition.is_expert
    dialog = InputParametersDialog(parameters)
    item = _option(dialog, ("TAU", "NLOUT"))
    assert item.parent().text(0) == "expert"
    dialog.close()


def test_expert_shows_setup_diagnostics_on_composite_and_indexed_rows(application):
    parameters = InputParameters.create("dos")
    parameters.ENERGY.EMINEV = -2.0
    parameters.ENERGY.NE = [1]
    dialog = InputParametersDialog(parameters)
    for name in ("EMIN", "EMAX"):
        assert "must be supplied together" in _option(dialog, ("ENERGY", name)).text(4)
    assert "GRID=3 requires NE>=2" in _option(dialog, ("ENERGY", "NE")).text(4)
    dialog.session.set_value(("ENERGY", "EMAXEV"), 2.0)
    application.processEvents()
    assert "must be supplied together" not in _option(dialog, ("ENERGY", "EMIN")).text(4)
    dialog.close()
