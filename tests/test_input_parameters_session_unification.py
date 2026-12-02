"""Behavioral coverage for the shared Guided/Expert transaction backend."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ase2sprkkr_gui-test-matplotlib")

import pytest
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QDialog

from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog, edit_input_parameters
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog
from ase2sprkkr_gui.gui.input_parameters.bindings import values_equal
from ase2sprkkr_gui.gui.input_parameters.field_binding import create_field_binding
from ase2sprkkr_gui.gui.input_parameters.specs.schema import field
from ase2sprkkr_gui.gui.widgets.input_parameters import common as common_editors
from ase2sprkkr_gui.gui.widgets.input_parameters.energy import EnergyEditor


@pytest.fixture
def application():
    return QApplication.instance() or QApplication([])


def _secondary_ne_binding(session):
    return create_field_binding(
        session,
        field(
            "ENERGY",
            "NE",
            "Single-site energy points",
            "integer",
            index=1,
        ),
        "energy",
    )


def _editable_values(parameters):
    return parameters.as_dict(only_changed=False, generated=False, copy=True)


def _expert_energy_editor(dialog, label="EMIN / EMINEV"):
    item, = dialog.tree_editor.tree.findItems(
        label,
        Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive,
        0,
    )
    editor = dialog.tree_editor.tree.itemWidget(item, 2)
    assert isinstance(editor, EnergyEditor)
    return editor


def test_input_dialogs_preserve_qdialog_result_contract(application):
    parameters = InputParameters.create("scf")
    for dialog in (
        InputParametersDialog(parameters),
        GuidedInputParametersDialog("scf", parameters),
    ):
        assert dialog.result() == QDialog.DialogCode.Rejected
        assert isinstance(dialog.parameters(), InputParameters)
        dialog.accept()
        assert dialog.result() == QDialog.DialogCode.Accepted
        dialog.close()


def test_standalone_expert_edit_isolates_supplied_parameters(application, monkeypatch):
    parameters = InputParameters.create("scf")
    before = _editable_values(parameters)

    def edit(dialog):
        assert dialog._allow_incomplete
        session = dialog.session
        session.set_value(("SCF", "NITER"), 17)
        session.set_value(("ENERGY", "SPLITSS"), True)
        _secondary_ne_binding(session).set_value(87)
        session.set_value(("ENERGY", "SPLITSS"), False)
        assert session.display_value(("ENERGY", "NE"), 1) == 87
        session.set_value(("ENERGY", "SPLITSS"), True)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(InputParametersDialog, "exec", edit)
    accepted = edit_input_parameters(parameters)
    assert values_equal(_editable_values(parameters), before)
    assert accepted.SCF.NITER() == 17
    assert list(accepted.ENERGY.NE())[1] == 87


def test_expert_bound_energy_compound_edit_commits_once_and_undoes_once(application):
    parameters = InputParameters.create("bsfkk")
    parameters.ENERGY.EMIN.set(0.5)
    dialog = InputParametersDialog(parameters)
    editor = _expert_energy_editor(dialog)

    editor.relative.setChecked(True)

    assert dialog.session.undo_stack.count() == 1
    assert dialog.parameters().ENERGY.EMIN() is None
    assert dialog.parameters().ENERGY.EMINEV() is not None
    dialog.session.undo_stack.undo()
    assert dialog.parameters().ENERGY.EMIN() == 0.5
    assert dialog.parameters().ENERGY.EMINEV() is None
    dialog.close()


def test_expert_bound_energy_partial_failure_does_not_commit(
    application,
    monkeypatch,
):
    dialog = InputParametersDialog(InputParameters.create("dos"))
    editor = _expert_energy_editor(dialog)
    before = _editable_values(dialog.parameters())

    def fail_after_first_write(parameters, *_args):
        parameters.ENERGY.EMIN.set(123.0)
        raise RuntimeError("paired option failed")

    monkeypatch.setattr(common_editors, "set_bound_energy", fail_after_first_write)
    editor.number.setValue(editor.number.value() + 1.0)

    assert not editor.commit()
    assert values_equal(_editable_values(dialog.parameters()), before)
    assert dialog.session.undo_stack.count() == 0
    dialog.close()


def test_guided_expert_accept_imports_state_as_one_transaction(
    application,
    monkeypatch,
):
    dialog = GuidedInputParametersDialog("scf", InputParameters.create("scf"))
    parent = dialog.session
    parent.set_value(("ENERGY", "SPLITSS"), True)
    _secondary_ne_binding(parent).set_value(87)
    parent.set_value(("ENERGY", "SPLITSS"), False)
    before = _editable_values(parent.result())
    before_history = parent.undo_stack.count()
    old_niter = parent.result().SCF.NITER()

    experts = []

    def edit(expert):
        temporary = expert.session
        assert temporary is not parent and expert._allow_incomplete
        assert temporary.display_value(("ENERGY", "NE"), 1) == 87
        temporary.set_value(("ENERGY", "SPLITSS"), True)
        temporary.set_value(("SCF", "NITER"), old_niter + 1)
        experts.append(expert)
        return QDialog.DialogCode.Accepted if len(experts) == 2 else QDialog.DialogCode.Rejected

    monkeypatch.setattr(InputParametersDialog, "exec", edit)
    dialog._open_expert_settings()
    assert values_equal(_editable_values(parent.result()), before)
    assert parent.undo_stack.count() == before_history

    dialog._open_expert_settings()
    temporary = experts[-1].session

    assert parent.undo_stack.count() == before_history + 1
    assert values_equal(
        _editable_values(parent.result()),
        _editable_values(temporary.result()),
    )
    assert list(parent.result().ENERGY.NE())[1] == 87
    temporary.set_value(("SCF", "NITER"), old_niter + 2)
    temporary.set_value(("ENERGY", "SPLITSS"), False)
    assert temporary.display_value(("ENERGY", "NE"), 1) == 87
    assert parent.working_parameters.SCF.NITER() == old_niter + 1
    assert list(parent.result().ENERGY.NE())[1] == 87

    parent.undo_stack.undo()
    assert values_equal(_editable_values(parent.result()), before)
    assert parent.display_value(("ENERGY", "NE"), 1) == 87
    parent.undo_stack.redo()
    assert list(parent.result().ENERGY.NE())[1] == 87
    assert parent.working_parameters.SCF.NITER() == old_niter + 1
    dialog.close()
