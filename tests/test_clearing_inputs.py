import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLineEdit
from ase2sprkkr.input_parameters.input_parameters import InputParameters

from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog
from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog
from ase2sprkkr_gui.gui.widgets.input_parameters.energy import EnergyEditor


def erase(control):
    control.setFocus()
    control.selectAll()
    QTest.keyClick(control, Qt.Key.Key_Backspace)


def backend_task(task):
    return 'bsfkk' if task == 'bsf' else task


@pytest.mark.parametrize('task,expert,path,value', [
    ('scf', expert, path, value)
    for expert in (False, True)
    for path, value in [(('MODE', 'MALF'), .25), (('TAU', 'IQCNTR'), 2), (('ENERGY', 'EMINEV'), -3.)]
] + [('scf', True, ('TAU', 'NSHLCLU'), 2)]
  + [('bsf', expert, ('ENERGY', 'EMINEV'), -3.) for expert in (False, True)])
def test_delete_number_unsets_and_undo_restores(application, task, expert, path, value):
    parameters = InputParameters.create(backend_task(task))
    if not expert:
        parameters.TAU.CLUSTER.set(True)
    parameters[path[0]][path[1]].set(value)
    if expert:
        dialog = InputParametersDialog(parameters)
        tree = dialog.tree_editor.tree
        name = 'EMIN / EMINEV' if path[1] == 'EMINEV' else path[1]
        item, = tree.findItems(name, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive, 0)
        editor = tree.itemWidget(item, 2)
        focus = dialog.tree_editor.filter_edit
        dialog.show()
        tree.scrollToItem(item)
    else:
        dialog = GuidedInputParametersDialog(task, parameters)
        view = dialog.editors_for(path)[0]
        dialog.select_page(view.page_id)
        toggle = dialog.form.view_for_editor(view).detail_toggle
        if toggle is not None:
            toggle.setChecked(True)
        editor, focus = view.control, dialog.navigation
        dialog.show()
    application.processEvents()
    if not expert:
        assert editor.isEnabled()
    energy = editor if isinstance(editor, EnergyEditor) else None
    control = energy.number if energy else editor
    erase(control)
    focus.setFocus()
    application.processEvents()
    assert dialog.session.value(path) is None
    if energy is None:
        assert (control.placeholderText() if isinstance(control, QLineEdit) else control.text()) == 'Not set'
    else:
        assert not energy.relative.isChecked()
    if not expert:
        dialog.undo_button.click()
        application.processEvents()
        assert dialog.session.value(path) == value
        dialog.redo_button.click()
        application.processEvents()
        assert dialog.session.value(path) is None
    elif path[1] == "MALF":
        control.setFocus()
        application.processEvents()
        QTest.keyClicks(control, '1')
        application.processEvents()
        assert control.text() != 'Not set'
        assert control.value() == dialog.parameters().MODE.MALF() == 1.0
    dialog.close()


def test_expert_text_clear_and_native_site_grammar(application):
    parameters = InputParameters.create('scf')
    parameters.CONTROL.POTFIL.set('Fe.pot')
    parameters.MODE.OP.set('LDA+U')
    parameters.MODE.LOPT.set(['d'])
    dialog = InputParametersDialog(parameters)
    tree = dialog.tree_editor.tree

    def control(name):
        item, = tree.findItems(name, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive, 0)
        return tree.itemWidget(item, 2)

    site = control('IQCNTR')
    site.setText('3')
    site.editingFinished.emit()
    assert dialog.parameters().TAU.IQCNTR() == 3
    assert not dialog.tree_editor.error_text
    optional = control('LOPT')
    optional.clear()
    optional.editingFinished.emit()
    assert dialog.parameters().MODE.LOPT() is None
    required = control('POTFIL')
    required.clear()
    required.editingFinished.emit()
    assert dialog.parameters().CONTROL.POTFIL() == 'Fe.pot'
    assert 'must have a value' in required.toolTip()
    assert required.text() == ''
    dialog.close()
