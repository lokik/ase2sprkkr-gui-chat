"""Behavioral coverage for direct recursive Expert QTreeWidget rendering."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from ase2sprkkr.common.grammar_types import Array, Integer, Real, Sequence, Table
from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog
from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree_renderer import ExpertTreeRole
from ase2sprkkr_gui.gui.widgets.input_parameters.scalar import IntegerEditor, RealEditor, TextEditor


@pytest.fixture
def application():
    return QApplication.instance() or QApplication([])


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
    monkeypatch.setattr(option._definition, "type", table_type)
    monkeypatch.setattr(option._definition, "grammar_type", table_type)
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


def test_tree_array_append_commits_numpy_backed_array_once(application, monkeypatch):
    parameters = InputParameters.create("scf")
    option = parameters.TAU.CLURAD
    array_type = Array(Real(), min_length=1, max_length=4)
    monkeypatch.setattr(option._definition, "type", array_type)
    monkeypatch.setattr(option._definition, "grammar_type", array_type)
    option.set(np.array([1.5, 2.5]))
    dialog = InputParametersDialog(parameters)
    item = _option(dialog, ("TAU", "CLURAD"))
    tree = dialog.tree_editor.tree
    append_item = item.child(2)
    assert append_item.data(0, ExpertTreeRole.APPEND)
    append_editor = tree.itemWidget(append_item, 2)
    append_editor.setValue(3.5)
    application.processEvents()

    result = dialog.session.value(("TAU", "CLURAD"))
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, [1.5, 2.5, 3.5])
    item = _option(dialog, ("TAU", "CLURAD"))
    assert item.child(3).data(0, ExpertTreeRole.APPEND)
    assert dialog.session.undo_stack.count() == 1
    dialog.close()



def _install_sequence_array(option, monkeypatch, *, repeated=False):
    inner = Array(Real(), min_length=1, max_length=4)
    sequence_type = Sequence(Integer(), inner, names=("count", "values"))
    monkeypatch.setattr(option._definition, "type", sequence_type)
    monkeypatch.setattr(option._definition, "grammar_type", sequence_type)
    return inner, sequence_type


def test_sequence_nested_array_append_updates_rows_and_one_transaction(application, monkeypatch):
    parameters = InputParameters.create("scf")
    option = parameters.SCF.NITER
    inner, sequence_type = _install_sequence_array(option, monkeypatch)
    option.set(sequence_type.convert([1, np.array([2.0])]))
    dialog = InputParametersDialog(parameters)
    dialog.show()
    dialog.activateWindow()
    application.processEvents()
    path = ("SCF", "NITER")
    item = _option(dialog, path)
    array_item = item.child(1)
    existing_editor = dialog.tree_editor.tree.itemWidget(array_item.child(0), 2)
    assert isinstance(existing_editor, RealEditor)
    existing_editor.setValue(4.0)
    application.processEvents()
    assert dialog.tree_editor.tree.itemWidget(array_item.child(0), 2) is existing_editor
    assert dialog.session.value(path).values[0] == 4.0
    dialog.session.undo_stack.undo()
    application.processEvents()
    array_item = _option(dialog, path).child(1)
    append_editor = dialog.tree_editor.tree.itemWidget(array_item.child(1), 2)
    append_editor.setFocus(Qt.FocusReason.OtherFocusReason)
    application.processEvents()
    focus = QApplication.focusWidget()
    assert focus is append_editor or append_editor.isAncestorOf(focus)

    append_editor.setValue(3.0)
    application.processEvents()
    application.processEvents()

    result = dialog.session.value(path)
    assert isinstance(result, sequence_type.value_type)
    assert result.count == 1
    np.testing.assert_array_equal(result.values, [2.0, 3.0])
    item = _option(dialog, path)
    array_item = item.child(1)
    assert array_item.childCount() == 3
    new_append_editor = dialog.tree_editor.tree.itemWidget(array_item.child(2), 2)
    focus = QApplication.focusWidget()
    assert focus is new_append_editor or new_append_editor.isAncestorOf(focus)
    assert dialog.session.undo_stack.count() == 1
    dialog.close()


@pytest.mark.parametrize("invalid", [False, True])
def test_incomplete_or_invalid_sequence_uses_whole_value_editor_until_complete(application, monkeypatch, invalid):
    parameters = InputParameters.create("scf")
    option = parameters.SCF.NITER
    sequence_type = Sequence(Integer(), Real(), names=("count", "energy"))
    monkeypatch.setattr(option._definition, "type", sequence_type)
    monkeypatch.setattr(option._definition, "grammar_type", sequence_type)
    option._value = sequence_type.value_type(3, "not-a-real") if invalid else None

    dialog = InputParametersDialog(parameters)
    path = ("SCF", "NITER")
    tree = dialog.tree_editor.tree
    item = _option(dialog, path)
    editor = tree.itemWidget(item, 2)

    assert isinstance(editor, TextEditor)
    assert item.childCount() == 0

    if invalid:
        dialog.close()
        return
    editor.setText("(3, 2.5)")
    assert editor.commit()
    application.processEvents()

    item = _option(dialog, path)
    assert item.childCount() == 2
    assert isinstance(tree.itemWidget(item.child(0), 2), IntegerEditor)
    assert isinstance(tree.itemWidget(item.child(1), 2), RealEditor)
    result = dialog.session.value(path)
    assert result.count == 3 and result.energy == 2.5
    assert dialog.session.undo_stack.count() == 1
    dialog.close()


def test_repeated_sequence_nested_array_append_refreshes_occurrence(application, monkeypatch):
    parameters = InputParameters.create("xas")
    option = parameters.MODE.MDIR
    inner, sequence_type = _install_sequence_array(option, monkeypatch, repeated=True)
    option.set({
        "def": sequence_type.convert([1, np.array([0.0])]),
        2: sequence_type.convert([2, np.array([2.0])]),
    })
    dialog = InputParametersDialog(parameters)
    path = ("MODE", "MDIR")
    root = _option(dialog, path)
    occurrence = root.child(2)
    array_row = occurrence.child(1)
    append_editor = dialog.tree_editor.tree.itemWidget(array_row.child(1), 2)

    append_editor.setValue(3.0)
    application.processEvents()

    value = dialog.session.value(path)[2]
    assert isinstance(value, sequence_type.value_type)
    np.testing.assert_array_equal(value.values, [2.0, 3.0])
    root = _option(dialog, path)
    occurrence = root.child(2)
    array_row = occurrence.child(1)
    assert array_row.childCount() == 3
    assert dialog.session.undo_stack.count() == 1
    dialog.close()


def test_composite_fixed_array_draft_components_are_leaf_editors(application, monkeypatch):
    parameters = InputParameters.create("scf")
    option = parameters.TAU.CLURAD
    child_type = Sequence(Integer(), Real(), names=("count", "energy"))
    outer_type = Array(child_type, length=2)
    monkeypatch.setattr(option._definition, "type", outer_type)
    monkeypatch.setattr(option._definition, "grammar_type", outer_type)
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


def test_expert_applicability_warns_without_disabling_editor(application):
    dialog = InputParametersDialog(InputParameters.create("SCF"))
    item = _option(dialog, ("SCF", "ITDEPT"))
    editor = dialog.tree_editor.tree.itemWidget(item, 2)
    dialog.session.set_value(("SCF", "ALG"), "TCHEBY")
    application.processEvents()
    assert editor.isEnabled() and "Requires Broyden" in item.text(4)
    assert "Warning:" not in item.text(4)
    dialog.session.set_value(("SCF", "ITDEPT"), 20)
    application.processEvents()
    assert "Warning:" in item.text(4)
    dialog.session.set_value(("SCF", "ALG"), "ANDERSON")
    application.processEvents()
    assert "Warning:" not in item.text(4)
    dialog.close()


def test_expert_flag_is_taken_from_native_option_definition(application):
    parameters = InputParameters.create("SCF")
    assert parameters.TAU.NLOUT._definition.is_expert
    dialog = InputParametersDialog(parameters)
    item = _option(dialog, ("TAU", "NLOUT"))
    assert item.parent().text(0) == "expert"
    dialog.close()


def test_expert_diagnostic_is_shown_on_all_affected_options(application, monkeypatch):
    parameters = InputParameters.create("scf")
    dialog = InputParametersDialog(parameters)
    issue = DataValidityError("Paired energy bounds")
    # Also exercise the new diagnostic contract under the older backend CI pin.
    issue.paths = (("ENERGY", "EMIN"), ("ENERGY", "EMINEV"),
                   ("ENERGY", "NE", 0), ("ENERGY", "NE", 1))
    warning = DataValidityWarning("Relative lower bound")
    warning.paths = (("ENERGY", "EMINEV"),)
    monkeypatch.setattr(InputParameters, "validate", lambda *args, **kwargs: [issue, warning])
    dialog.tree_editor._update_diagnostics()
    for path in (("ENERGY", "EMIN"), ("ENERGY", "NE")):
        assert _option(dialog, path).text(4).count("Error: Paired energy bounds") == 1
    assert "Warning: Relative lower bound" in _option(dialog, ("ENERGY", "EMIN")).text(4)
