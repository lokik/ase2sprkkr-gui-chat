from io import StringIO
import pytest
from PyQt6.QtCore import Qt
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ase2sprkkr.common.warnings import DataValidityWarning

from ase2sprkkr_gui.gui.widgets.input_parameters.energy import EnergyEditor
from ase2sprkkr_gui.gui.input_parameters.energy import (
    bound_energy_state, convert_energy, reference_selectable, set_bound_energy,
)
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog
from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog
from gui_test_support import expert_row


def _parameters_for_guided_task(task):
    return InputParameters.create('bsfkk' if task == 'bsf' else task)


@pytest.mark.parametrize('task, mode', [('scf', None), ('bsf', 'KK'), ('bsf', 'EK'), ('dos', None), ('arpes', None)])
def test_energy_pair_open_and_display_conversion_do_not_change_parameters(application, task, mode):
    parameters = InputParameters.create('bsfek') if mode == 'EK' else _parameters_for_guided_task(task)
    if task in ("scf", "dos"):
        from ase2sprkkr_gui.gui.input_parameters.expert_fields import applicable_expert_fields
        fields = applicable_expert_fields(parameters)
        assert ("ENERGY", "EMIN") in fields
        assert (("ENERGY", "EMAX") in fields) == (task == "dos")
        if task == "scf":
            assert {("MODE", "C"), ("MODE", "SOC")} <= set(fields)
    if mode == 'EK':
        parameters.ENERGY.NE = [200]
    value = -.2345678912345
    if task != 'arpes':
        parameters.ENERGY.EMIN.set(value)
    dialog = GuidedInputParametersDialog(task, parameters)
    absolute = dialog.editors_for(('ENERGY', 'EMIN'))
    assert absolute == dialog.editors_for(('ENERGY', 'EMINEV'))
    editor = absolute[-1].control
    assert isinstance(editor, EnergyEditor)
    assert not dialog.session.is_modified()
    assert dialog.session.undo_stack.count() == 0
    assert editor.relative.isChecked() == (task == 'arpes')
    assert editor.relative.isEnabled() == (task != 'scf')
    if task == 'scf':
        assert 'absolute' in editor.relative.toolTip()
    if task == 'arpes':
        assert editor.number.lineEdit().text() == ''
        assert editor.number.lineEdit().placeholderText() == 'Default: -8'
        editor.units.setCurrentText('Ry')
        assert editor.number.lineEdit().text() == ''
        assert editor.number.lineEdit().placeholderText() != 'Default: -8'
        assert editor.commit()
        assert not dialog.session.option(('ENERGY', 'EMINEV')).is_set()
    else:
        for _ in range(3):
            editor.units.setCurrentText('eV')
            assert editor.number.value() == pytest.approx(convert_energy(value, 'Ry', 'eV'))
            assert editor.commit()
            editor.units.setCurrentText('Ry')
            assert editor.commit()
        assert dialog.session.value(('ENERGY', 'EMIN')) == value
    assert dialog.session.undo_stack.count() == 0
    assert not dialog.session.is_modified()
    if task in ('dos', 'arpes') or mode == 'EK':
        target = not editor.relative.isChecked()
        editor.relative.setChecked(target)
        for name in ('EMIN', 'EMAX'):
            assert (dialog.session.value(('ENERGY', name + 'EV')) is not None) == target
            assert dialog.editors_for(('ENERGY', name))[-1].control.relative.isChecked() == target
        assert dialog.session.undo_stack.count() == 1
        dialog.session.undo_stack.undo()
        assert not dialog.session.is_modified()
    if task == "scf":
        imaginary = dialog.editors_for(("ENERGY", "ImE"))[0].control
        assert isinstance(imaginary, EnergyEditor) and imaginary.relative.isHidden()
        imaginary.units.setCurrentText("eV")
        imaginary.number.setValue(.02)
        assert imaginary.commit()
        assert float(dialog.session.value(("ENERGY", "ImE")).to_value("eV")) == pytest.approx(.02)
    dialog.close()


@pytest.mark.parametrize('unit', ['Ry', 'eV'])
@pytest.mark.parametrize('relative', [False, True])
@pytest.mark.parametrize('expert', [False, True])
def test_all_unit_reference_combinations_roundtrip(application, unit, relative, expert):
    parameters = InputParameters.create('dos')
    parameters.CONTROL.POTFIL.set('Fe.pot')
    if expert:
        dialog = InputParametersDialog(parameters)
        _, editor = expert_row(dialog, 'EMIN / EMINEV')
        flags = Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive
        assert not dialog.tree_editor.tree.findItems('EMINEV', flags, 0)
        assert isinstance(editor, EnergyEditor)
    else:
        dialog = GuidedInputParametersDialog('dos', parameters)
        editor = dialog.editors_for(('ENERGY', 'EMIN'))[-1].control
    editor.units.setCurrentText(unit)
    editor.relative.setChecked(relative)
    editor.number.setValue(-.3)
    assert editor.commit()
    current = dialog.parameters() if expert else dialog.session.result()
    target = 'EMINEV' if relative else 'EMIN'
    other = 'EMIN' if relative else 'EMINEV'
    expected = convert_energy(-.3, unit, 'eV' if relative else 'Ry')
    assert current.ENERGY[target]() == pytest.approx(expected)
    assert current.ENERGY[other]() is None
    source = current.to_string(validate=False)
    loaded = InputParameters.create('dos')
    loaded.read_from_file(StringIO(source))
    assert loaded.ENERGY[target]() == pytest.approx(expected)
    assert loaded.ENERGY[other]() is None
    if relative:
        editor.relative.setChecked(False)
        application.processEvents()
        current = dialog.parameters() if expert else dialog.session.result()
        assert current.ENERGY.EMIN() == pytest.approx(convert_energy(expected, 'eV', 'Ry'))
        assert current.ENERGY.EMINEV() is None
    dialog.close()


@pytest.mark.parametrize('expert', [False, True])
def test_arpes_absolute_bounds_and_relative_defaults(application, expert):
    parameters = InputParameters.create('arpes')
    parameters.CONTROL.POTFIL.set('Fe.pot')
    if expert:
        dialog = InputParametersDialog(parameters)
        def editor_for(name):
            return expert_row(dialog, f'{name} / {name}EV')[1]
        current = dialog.parameters
    else:
        dialog = GuidedInputParametersDialog('arpes', parameters)
        editor_for = lambda name: dialog.editors_for(('ENERGY', name))[-1].control
        current = lambda: dialog.session.working_parameters
    for name, value in [('EMIN', .2), ('EMAX', .8)]:
        editor = editor_for(name)
        assert editor.relative.isEnabled()
        editor.relative.setChecked(False)
        editor.units.setCurrentText('Ry')
        editor.number.setValue(value)
        assert editor.commit()
        assert current().ENERGY[name]() == pytest.approx(value)
        assert current().ENERGY[name + 'EV']() is None
    source = current().to_string(validate=True)
    assert 'EMINEV=' not in source
    assert 'EMAXEV=' not in source
    if not expert:
        while dialog.session.undo_stack.canUndo():
            dialog.session.undo_stack.undo()
        assert not dialog.session.is_modified()
        assert current().ENERGY.EMINEV() == -8.
        assert current().ENERGY.EMAXEV() == 5.
        for name in ('EMIN', 'EMAX'):
            assert editor_for(name).relative.isChecked()
            assert editor_for(name).relative.isEnabled()
        while dialog.session.undo_stack.canRedo():
            dialog.session.undo_stack.redo()
        assert current().ENERGY.EMIN() == pytest.approx(.2)
        assert current().ENERGY.EMAX() == pytest.approx(.8)
    dialog.close()


@pytest.mark.filterwarnings(
    r"ignore:ENERGY\.NE selects BSF(EK|KK), although BSF(EK|KK) was requested:"
    r"ase2sprkkr.common.warnings.DataValidityWarning"
)
@pytest.mark.parametrize('old_upper_bound', [None, -1.0])
def test_bsfkk_relative_fixed_energy_tracks_hidden_upper_bound(
    application, old_upper_bound
):
    """An implicit/old EMAX must never become -13.6057 eV relative to EF."""
    parameters = InputParameters.create('bsfkk')
    parameters.TASK.set({
        'KA': [0., 0., 0.], 'K1': [1., 0., 0.],
        'K2': [0., 1., 0.], 'NK1': 60, 'NK2': 60,
    })
    if old_upper_bound is not None:
        parameters.ENERGY.EMAX.set(old_upper_bound)

    parameters.ENERGY.EMIN.set(.5)
    if old_upper_bound is None:
        expert = InputParametersDialog(parameters)
        _, bound = expert_row(expert, 'EMIN / EMINEV')
        bound.relative.setChecked(True)
        assert expert.session.undo_stack.count() == 1
        assert expert.parameters().ENERGY.EMIN() is None
        assert expert.parameters().ENERGY.EMINEV() is not None
        expert.session.undo_stack.undo()
        assert expert.parameters().ENERGY.EMIN() == .5
        assert expert.parameters().ENERGY.EMINEV() is None
        expert.close()
    dialog = GuidedInputParametersDialog('bsf', parameters)
    quick, detail = dialog.editors_for(('ENERGY', 'EMIN'))
    editor = quick.control
    assert not dialog.session.is_modified()
    editor.relative.setChecked(True)
    assert dialog.session.undo_stack.count() == 1
    assert dialog.session.value(('ENERGY', 'EMINEV')) == pytest.approx(convert_energy(.5, 'Ry', 'eV'))
    assert detail.control.relative.isChecked()
    dialog.undo_button.click()
    application.processEvents()
    assert not quick.control.relative.isChecked() and not detail.control.relative.isChecked()
    assert dialog.session.value(('ENERGY', 'EMIN')) == .5
    assert not dialog.session.is_modified()
    dialog.redo_button.click()
    application.processEvents()
    assert detail.control.relative.isChecked()
    editor.units.setCurrentText('eV')
    editor.number.setValue(0.)
    assert editor.commit()

    current = dialog.session.result()
    assert current.ENERGY.EMINEV() == pytest.approx(0.)
    assert current.ENERGY.EMAXEV() == pytest.approx(0.)
    assert current.ENERGY.EMAX() is None
    assert not current.ENERGY.EMAX.is_set()
    assert not current.ENERGY.EMAXEV.is_set()
    source = current.to_string(validate=False)
    assert 'EMINEV=0.0' in source
    assert 'EMAXEV=0.0' in source
    assert 'EMAXEV=-13.605' not in source

    # Editing only the fixed energy should continue to synchronize its bound.
    editor.number.setValue(-0.5)
    assert editor.commit()
    assert dialog.session.working_parameters.ENERGY.EMAXEV() == pytest.approx(-0.5)
    if old_upper_bound is None:
        mode = dialog.editors_for(('ENERGY', 'NE'))[0]
        with pytest.warns(DataValidityWarning, match=r"ENERGY\.NE selects BSFEK, although BSFKK was requested"):
            mode.control.mode_combo.setCurrentIndex(mode.control.mode_combo.findData('BSFEK'))
        for name in ('EMIN', 'EMAX'):
            bound = dialog.editors_for(('ENERGY', name))[-1].control
            assert bound.relative.isEnabled()
            bound.relative.setChecked(True)
            assert dialog.session.value(('ENERGY', name)) is None
            assert dialog.session.value(('ENERGY', name + 'EV')) is not None
    dialog.close()


def test_spleed_incident_energy_editor(application):
    parameters = InputParameters.create('spleed')
    assert not reference_selectable(parameters, 'EMIN')
    state = bound_energy_state(parameters, 'EMIN')
    assert (state.value, state.unit, state.relative) == (11., 'eV', False)
    with pytest.raises(ValueError, match='incident energy'):
        set_bound_energy(parameters, 'EMIN', 20., 'eV', True)

    dialog = InputParametersDialog(parameters)
    _, editor = expert_row(dialog, 'EMIN / EMINEV')
    assert isinstance(editor, EnergyEditor)
    assert editor.relative.isHidden()
    assert not editor.relative.isChecked()
    editor.units.setCurrentText('Ry')
    editor.number.setValue(convert_energy(20., 'eV', 'Ry'))
    assert editor.commit()
    energy = dialog.parameters().ENERGY
    assert energy.EMINEV() == pytest.approx(20.)
    assert energy.EMAXEV() == pytest.approx(60.)
    assert not energy.EMIN.is_set() and not energy.EMAX.is_set()
    dialog.close()
