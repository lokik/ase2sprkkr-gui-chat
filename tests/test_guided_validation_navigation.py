import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ase2sprkkr_gui-test-matplotlib")

import pytest
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.dialogs import guided_input
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog


@pytest.fixture
def application():
    return QApplication.instance() or QApplication([])


def test_guided_accept_validates_once_and_navigates_by_structured_path(monkeypatch, application):
    dialog = GuidedInputParametersDialog("scf", InputParameters.create("scf"))
    selected_pages, messages, validated = [], [], []
    validate_setup = guided_input.validate_setup

    def validate(parameters):
        validated.append(parameters)
        return validate_setup(parameters)

    monkeypatch.setattr(dialog, "select_page", selected_pages.append)
    monkeypatch.setattr(guided_input, "validate_setup", validate)
    monkeypatch.setattr(guided_input.QMessageBox, "critical",
                        lambda _parent, _title, text: messages.append(text))
    dialog.session.set_value(("ENERGY", "EMINEV"), -3.0)
    assert validated == [dialog.session.working_parameters]
    assert not dialog.calculate_button.isEnabled()

    validated.clear()
    dialog._accept()
    assert validated == [dialog.session.working_parameters]
    assert selected_pages == [dialog.form.primary_pages[("ENERGY", "EMIN")]]
    assert len(messages) == 1 and "must be supplied together" in messages[0]
    assert dialog.result() == 0

    dialog.session.undo_stack.undo()
    validated.clear()
    dialog._accept()
    assert validated == [dialog.session.working_parameters]
    assert len(messages) == 1 and dialog.result() == 1
    dialog.close()
