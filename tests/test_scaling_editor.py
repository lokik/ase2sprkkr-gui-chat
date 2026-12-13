import numpy as np
import pytest
from PyQt6.QtCore import Qt
from ase2sprkkr.common.grammar_types import SetOf
from ase2sprkkr.input_parameters.input_parameters import InputParameters

from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog


@pytest.mark.parametrize("task,name", [("scf", "C"), ("scf", "SOC"), ("bsf", "SOC")])
def test_scaling_default_and_type_rows_undo_redo(application, task, name):
    backend_task = "bsfkk" if task == "bsf" else task
    parameters = InputParameters.create(backend_task)
    parameters.MODE[name].set({"def": 0.8, 2: 0.4})
    dialog = GuidedInputParametersDialog(task, parameters)
    control = dialog.editors_for(("MODE", name))[0].control
    assert not dialog.session.is_modified()
    assert control.table.verticalHeaderItem(0).text() == "Global"
    assert control.table.verticalHeaderItem(1).text() == "Type 2"
    assert control.table.item(1, 0).text() == "0.4"
    if task == "scf" and name == "SOC":
        krmt, = dialog.editors_for(("CONTROL", "KRMT"))
        krmt.control.setCurrentIndex(krmt.control.findData("0"))
        assert dialog.session.value(krmt.path) == "0"
        assert dialog.session.value(("MODE", name)) == {"def": .8, 2: .4}
        dialog.session.undo_stack.undo()
        assert krmt.control.currentData() is None
    control.table.item(0, 0).setData(Qt.ItemDataRole.EditRole, "bad")
    assert ("MODE", name) in dialog.form.errors
    assert not dialog.calculate_button.isEnabled() and not dialog.session.is_modified()
    control.table.item(0, 0).setData(Qt.ItemDataRole.EditRole, .6)
    assert ("MODE", name) not in dialog.form.errors
    assert dialog.session.value(("MODE", name)) == {"def": .6, 2: .4}
    control.type_index.setValue(3)
    control.add_button.click()
    assert dialog.session.value(("MODE", name))[3] == 1.
    control.table.item(2, 0).setData(Qt.ItemDataRole.EditRole, .2)
    assert dialog.session.value(("MODE", name))[3] == .2
    control.table.setCurrentCell(2, 0)
    control.remove_button.click()
    assert 3 not in dialog.session.value(("MODE", name))
    dialog.undo_button.click()
    assert dialog.session.value(("MODE", name))[3] == .2
    dialog.redo_button.click()
    assert 3 not in dialog.session.value(("MODE", name))
    dialog.close()


@pytest.mark.parametrize("expert", [False, True])
def test_array_scaling_uses_shared_orbital_columns_without_expanding_on_open(application, monkeypatch, expert):
    parameters = InputParameters.create("scf")
    # Exercise array-capable metadata without changing the installed library.
    definition = parameters.MODE.SOC._definition
    monkeypatch.setattr(definition, "default_value", None)
    monkeypatch.setattr(definition, "type", SetOf(float, min_length=1))
    definition.default_value = np.array([1.])
    parameters.MODE.SOC.set({"def": [1.], 2: [.8, .7, .6]})
    from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog
    from ase2sprkkr_gui.gui.widgets.input_parameters.modal_editor import ExpertFieldEditorDialog
    from ase2sprkkr_gui.gui.widgets.input_parameters.relativistic_scaling import RelativisticScalingEditor
    from ase2sprkkr_gui.gui.widgets.input_parameters.scalar import TextEditor
    from gui_test_support import expert_row
    dialog = InputParametersDialog(parameters) if expert else GuidedInputParametersDialog("scf", parameters)

    def edit(control):
        assert isinstance(control, RelativisticScalingEditor)
        assert control.orbital_resolved
        assert [control.table.horizontalHeaderItem(i).text() for i in range(4)] == ["s", "p", "d", "f"]
        assert not dialog.session.is_modified()
        assert control.table.item(1, 3).data(Qt.ItemDataRole.EditRole) == .6
        if expert:
            control.table.item(0, 0).setData(Qt.ItemDataRole.EditRole, .6)
        control.table.item(1, 2).setData(Qt.ItemDataRole.EditRole, .3)

    if expert:
        item, summary = expert_row(dialog, "SOC")
        assert isinstance(summary, TextEditor)
        def accept(modal):
            edit(modal.editor)
            return modal.DialogCode.Accepted
        monkeypatch.setattr(ExpertFieldEditorDialog, "exec", accept)
        dialog.tree_editor.tree.itemWidget(item, 3).click()
        application.processEvents()
        assert summary.text() == "[0.6, 1.0, 1.0, 1.0]"
    else:
        edit(dialog.editors_for(("MODE", "SOC"))[0].control)
        np.testing.assert_equal(dialog.session.value(("MODE", "SOC"))["def"], [1.])
    values = dialog.parameters().MODE.SOC(all_values=True) if expert else dialog.session.value(("MODE", "SOC"))
    np.testing.assert_equal(values[2], [.8, .7, .3, .6])
    dialog.session.undo_stack.undo()
    assert not dialog.session.is_modified()
    dialog.close()
