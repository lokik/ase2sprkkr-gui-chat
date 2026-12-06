import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLineEdit
from ase2sprkkr.input_parameters.input_parameters import InputParameters

from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog
from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog
from ase2sprkkr_gui.gui.widgets.input_parameters.energy import EnergyEditor
from gui_test_support import expert_row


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
        item, editor = expert_row(dialog, name)
        focus = dialog.tree_editor.filter_edit
        dialog.show()
        tree.scrollToItem(item)
    else:
        dialog = GuidedInputParametersDialog(task, parameters)
        view = dialog.form.views_for(path)[0]
        dialog.select_page(view.page_id)
        toggle = view.detail_toggle
        if toggle is not None:
            toggle.setChecked(True)
        editor, focus = view.editor.control, dialog.navigation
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
    def control(name):
        return expert_row(dialog, name)[1]

    site = control('IQCNTR')
    site.setText('3')
    site.editingFinished.emit()
    assert dialog.parameters().TAU.IQCNTR() == 3
    assert not dialog.tree_editor.error_text
    optional = control('LOPT')
    optional.clear()
    optional.editingFinished.emit()
    assert dialog.parameters().MODE.LOPT() is None
    potfile = control('POTFIL')
    potfile.clear()
    potfile.editingFinished.emit()
    # POTFIL is required only on save; the calculator can supply it later.
    assert dialog.parameters().CONTROL.POTFIL() is None
    assert not dialog.tree_editor.error_text
    assert potfile.text() == ''
    dialog.close()
