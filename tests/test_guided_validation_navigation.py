import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ase2sprkkr_gui-test-matplotlib")

import pytest
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.dialogs import guided_input
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog
from ase2sprkkr_gui.gui.input_parameters.validation import (
    InputParametersValidationError,
    validate_setup,
)


@pytest.fixture
def application():
    return QApplication.instance() or QApplication([])


def test_validate_setup_exposes_structured_energy_path():
    parameters = InputParameters.create("scf")
    parameters.ENERGY.EMINEV = -3.0

    with pytest.raises(InputParametersValidationError) as exc_info:
        validate_setup(parameters)

    assert exc_info.value.path == ("ENERGY", "EMIN")


@pytest.mark.parametrize("path, invalid", [(("SCF", "MIX"), True), (None, True), (None, False)])
def test_guided_accept_validates_once_and_navigates_by_structured_path(
    monkeypatch, application, path, invalid,
):
    dialog = GuidedInputParametersDialog("scf", InputParameters.create("scf"))
    selected_pages, messages, validated = [], [], []
    message = "SCF.MIX appears in human-readable text"

    def validate(parameters):
        validated.append(parameters)
        if invalid:
            raise InputParametersValidationError(message, path)

    monkeypatch.setattr(dialog, "_commit_pending", lambda: True)
    monkeypatch.setattr(dialog, "select_page", selected_pages.append)
    monkeypatch.setattr(guided_input, "validate_setup", validate)
    dialog.session.set_value(("SCF", "MIX"), 0.123)
    assert validated == [dialog.session.working_parameters]
    validated.clear()
    monkeypatch.setattr(guided_input.QMessageBox, "critical",
                        lambda _parent, _title, text: messages.append(text))
    dialog._accept()

    assert validated == [dialog.session.working_parameters]
    assert selected_pages == ([dialog.form.primary_pages[path]] if path else [])
    assert messages == ([message] if invalid else [])
    assert dialog.result() == (0 if invalid else 1)
    dialog.close()
