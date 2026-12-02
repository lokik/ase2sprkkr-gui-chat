"""Regressions for explicit commits before opening the input-file editor."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.dialogs import expert_input, guided_input
from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog


def _application():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("guided", [True, False])
@pytest.mark.parametrize("valid", [True, False])
def test_input_file_editor_requires_pending_commit(monkeypatch, guided, valid):
    application = _application()
    parameters = InputParameters.create("scf")
    if guided:
        dialog = GuidedInputParametersDialog("scf", parameters)
        target, method, module = dialog, "_commit_pending", guided_input
    else:
        dialog = InputParametersDialog(parameters)
        target, method, module = dialog.tree_editor, "commit_pending", expert_input
    calls = []
    monkeypatch.setattr(target, method, lambda: calls.append("commit") or valid)
    monkeypatch.setattr(
        module, "edit_input_parameters_file",
        lambda session, parent: calls.append(("edit", session, parent)),
    )
    dialog._edit_input_file()
    assert calls == (["commit", ("edit", dialog.session, dialog)] if valid else ["commit"])
    dialog.close()
    application.processEvents()
