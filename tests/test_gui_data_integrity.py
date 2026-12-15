"""Data integrity and validation regressions found in the GUI review."""



import numpy as np
import pytest
from ase import Atoms
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QPlainTextEdit, QSpinBox

from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog
from ase2sprkkr_gui.gui.input_parameters.specs import bsf, scf
from gui_test_support import expert_row as tree_editor


def test_multi_valued_cutoffs_are_visible_and_preserved(application):
    p = InputParameters.create('dos')
    p.SITES.NL = [3, 4]
    d = GuidedInputParametersDialog('dos', p, atoms=Atoms('Fe', cell=(2.8, 2.8, 2.8), pbc=True))
    editor = d.editors_for(('SITES', 'NL'))[0]
    assert editor.control.text() == '[3, 4]'
    assert editor.commit()
    np.testing.assert_array_equal(d.session.value(('SITES', 'NL')), [3, 4])
    assert d.session.undo_stack.count() == 0
    editor.control.setText('[3, 5]')
    np.testing.assert_array_equal(d.session.value(('SITES', 'NL')), [3, 4])
    assert d._commit_pending()
    np.testing.assert_array_equal(d.session.value(('SITES', 'NL')), [3, 5])
    d.session.undo_stack.undo()
    np.testing.assert_array_equal(d.session.value(('SITES', 'NL')), [3, 4])

    quick, primary = d.editors_for(('ENERGY', 'NE'))
    assert (quick.page_id, primary.page_id) == ('quick', 'energy')
    assert isinstance(quick.control, QSpinBox)
    d.close()


@pytest.mark.parametrize('task,path', [('arpes', ('SPEC_EL', name)) for name in ('THETA', 'NT', 'NP')]
                         + [('xas', ('TASK', 'FRAMETET'))])
def test_implicit_controls_show_backend_defaults_as_placeholders(application, task, path):
    d = GuidedInputParametersDialog(task, InputParameters.create(task))
    editor = d.editors_for(path)[0]
    option = d.session.option(path)
    assert not option.is_set()
    text_input = editor.control.lineEdit() if hasattr(editor.control, 'lineEdit') else editor.control
    assert text_input.text() == ''
    assert text_input.placeholderText().startswith('Default: ')
    assert editor.commit()
    assert not d.session.is_modified()
    d.close()


@pytest.mark.parametrize('expert', [False, True])
def test_default_placeholder_focus_and_clear_do_not_materialize_defaults(application, expert):
    p = InputParameters.create('scf')
    before = p.to_string(validate=False)
    d = InputParametersDialog(p) if expert else GuidedInputParametersDialog('scf', p)
    if expert:
        energy = tree_editor(d, 'EMIN / EMINEV')[1]
        assert not energy.relative.isEnabled() and not energy.relative.isChecked()
        assert 'absolute' in energy.relative.toolTip()
        item, control = tree_editor(d, 'MIX')
        d.tree_editor.tree.scrollToItem(item)
        current = d.parameters
    else:
        editor = d.editors_for(('SCF', 'MIX'))[0]
        d.select_page(editor.page_id)
        control = editor.control
        current = d.session.result
    d.show()
    control.setFocus()
    application.processEvents()
    assert control.lineEdit().text() == ''
    assert control.lineEdit().placeholderText() == 'Default: 0.2'
    control.clearFocus()
    application.processEvents()
    assert not current().SCF.MIX.is_set()
    assert current().to_string(validate=False) == before
    control.setFocus()
    application.processEvents()
    QTest.keyClicks(control, control.locale().toString(.35, 'f', 2))
    QTest.keyClick(control, Qt.Key.Key_Tab)
    application.processEvents()
    assert current().SCF.MIX() == .35
    control.clear()
    control.editingFinished.emit()
    assert current().SCF.MIX() == .2
    assert not current().SCF.MIX.is_set()
    assert control.lineEdit().placeholderText() == 'Default: 0.2'
    assert control.lineEdit().text() == ''
    if expert:
        control.setValue(.37)
        assert current().SCF.MIX() == .37
        assert p.to_string(validate=False) == before
        d.reject()
        assert p.to_string(validate=False) == before
    else:
        for path, value in ((("SCF", "MIX"), .1234567), (("SCF", "NITER"), 5000)):
            d.session.set_value(path, value)
            count = d.session.undo_stack.count()
            editor = d.editors_for(path)[-1]
            d.select_page(editor.page_id)
            editor.control.setFocus()
            application.processEvents()
            d.navigation.setFocus()
            application.processEvents()
            assert editor.commit()
            assert d.session.value(path) == value
            assert d.session.undo_stack.count() == count
    d.close()


def test_invalid_expert_edit_blocks_acceptance_without_mutating_model(application):
    p = InputParameters.create("scf")
    d = InputParametersDialog(p)
    _, editor = tree_editor(d, "MDIR")
    editor.setText("garbage")
    editor.editingFinished.emit()
    assert "MDIR:" in d.tree_editor.error_text
    panel = d.diagnostics_panel
    assert not panel.isHidden()
    assert any("MDIR:" in panel.messages.item(i).text() for i in range(panel.messages.count()))
    assert "Errors (0)" not in panel.toggle.text()
    assert d.parameters().MODE.MDIR() is None
    d._on_ok()
    assert d.result() != QDialog.DialogCode.Accepted
    editor.setText("{0,0,1}")
    editor.editingFinished.emit()
    assert not d.tree_editor.error_text
    assert "Errors (0)" in panel.toggle.text()
    assert "border: 2px solid" in editor.styleSheet()
    assert not panel.isHidden()
    assert any("set <float> value using an <integer>" in panel.messages.item(i).text()
               for i in range(panel.messages.count()))
    assert any(issue.paths == (("MODE", "MDIR"),) and "set <float>" in str(issue)
               for issue in d.session.diagnostics)

    # A corrected textual representation may leave the stored value unchanged.
    # It must still clear the conversion advisory without adding an undo step.
    count = d.session.undo_stack.count()
    editor.setText("{0.000, 0.000, 1.000}")
    editor.editingFinished.emit()
    assert not d.tree_editor.error_text
    assert not any("set <float>" in str(issue) for issue in d.session.diagnostics)
    assert not editor.styleSheet()
    assert d.session.undo_stack.count() == count
    d._on_ok()
    assert d.result() == QDialog.DialogCode.Accepted
    d.close()


def test_expert_bsf_mode_edit_preserves_inactive_geometry(application):
    p = InputParameters.create("bsfek")
    p.set({"ENERGY": {"NE": [200]}, "TASK": {
        "KA": [[0., 0., 0.], [1., 0., 0.]], "KE": [[1., 0., 0.], [1., 1., 0.]]}})
    d = InputParametersDialog(p)
    item, _ = tree_editor(d, "NE")
    editor = d.tree_editor.tree.itemWidget(item.child(0), 2)
    editor.setValue(1)
    assert not d.tree_editor.error_text
    assert d.parameters().task_name == "BSFKK"
    assert p.task_name == "BSFEK"
    d._on_ok()
    assert d.result() != QDialog.DialogCode.Accepted
    d.session.undo_stack.undo()
    assert d.parameters().task_name == "BSFEK"
    np.testing.assert_array_equal(d.parameters().TASK.KA(), p.TASK.KA())
    np.testing.assert_array_equal(d.parameters().TASK.KE(), p.TASK.KE())
    d.close()


@pytest.mark.parametrize('task', ['scf', 'dos'])
def test_guided_dialog_rejects_another_parameter_task(application, task):
    with pytest.raises(ValueError, match='Expected BSF'):
        GuidedInputParametersDialog('bsf', InputParameters.create(task))


def test_bsf_group_builders_do_not_depend_on_scf_spec(monkeypatch):
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("BSF must not build the SCF spec")

    monkeypatch.setattr(scf, 'build_spec', fail_if_called)
    spec = bsf.build_spec()
    ids = {group.id for page in spec.pages for group in page.groups}
    assert {'magnetism', 'orientation', 'beyond_dft', 'scaling', 'cpa'} <= ids
    spec.primary_pages()
