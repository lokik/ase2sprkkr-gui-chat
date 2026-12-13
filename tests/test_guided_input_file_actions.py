"""Guided input file actions use isolated sessions, not workspace documents."""
from __future__ import annotations


import pytest
from ase import Atoms
from ase2sprkkr import InputParameters
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog
from ase2sprkkr_gui.gui.flows import input_parameters as input_flows

from gui_test_support import assert_parameter_tooltips

def _dialog(**kwargs):
    app = QApplication.instance()
    return app, GuidedInputParametersDialog(
        "scf", InputParameters.create("scf"), **kwargs
    )


def test_page_navigation_responds_to_mouse_and_keyboard():
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    app = QApplication.instance()
    dialog = GuidedInputParametersDialog("scf", InputParameters.create("scf"),
                                        atoms=Atoms("Fe", cell=(3, 3, 3), pbc=True))
    assert dialog.structure_type_label.text() == "Structure type: Bulk (3D)"
    assert_parameter_tooltips(dialog, ("SCF", "NITER"), "Maximal number of iterations of the SCF cycle")
    dialog.show()
    app.processEvents()
    rect = dialog.navigation.visualItemRect(dialog.navigation.item(1))
    QTest.mouseClick(dialog.navigation.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    assert dialog.navigation.currentRow() == 1
    assert dialog.pages.currentIndex() == 1

    dialog.navigation.setFocus()
    QTest.keyClick(dialog.navigation, Qt.Key.Key_Up)
    assert dialog.navigation.currentRow() == 0
    assert dialog.pages.currentIndex() == 0
    assert not dialog.previous_button.isEnabled()
    dialog.next_button.click()
    assert dialog.navigation.currentRow() == 1
    assert dialog.previous_button.isEnabled()
    dialog.previous_button.click()
    assert dialog.navigation.currentRow() == 0
    dialog.close()


def test_save_commits_current_draft_without_accepting_or_mutating_source(tmp_path, monkeypatch):
    from ase2sprkkr_gui.gui.application.recent_files import RecentFiles

    native_validate = InputParameters.validate
    monkeypatch.setattr(InputParameters, "validate", lambda self, *args, **kwargs: [])
    _app, dialog = _dialog(
        calculation_unavailable_reason=lambda p: (
            "This input needs an existing converged potential"
            if p.SCF.NITER() != 314 else None
        ),
    )
    assert dialog.structure_type_label is None
    assert dialog._commit_pending()
    assert not dialog.session.option(("SCF", "MIX")).is_set()
    assert dialog.session.value(("SCF", "QIONSCL")) is None
    assert not dialog.session.is_modified() and dialog.session.undo_stack.count() == 0
    assert not dialog.editors_for(("CONTROL", "DATASET"))
    assert not dialog.editors_for(("CONTROL", "ADSI"))
    source = dialog.session.working_parameters
    original = source.SCF.NITER()
    assert not dialog.calculate_button.isEnabled()
    assert "converged potential" in dialog.calculate_button.toolTip()
    assert dialog.save_input_button.isEnabled()
    assert dialog.session.set_value(("SCF", "NITER"), 314)
    assert dialog.calculate_button.isEnabled()
    assert "Run a calculation" in dialog.calculate_button.toolTip()
    from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
    with monkeypatch.context() as patch:
        patch.setattr(InputParameters, "validate", lambda self, *args, **kwargs:
                      [DataValidityWarning("Advisory"), DataValidityError(
                          "Energy window must be corrected",
                          paths=(("ENERGY", "NE", 0), ("SCF", "NITER")))])
        dialog._update_all_statuses()
        assert "⚠ 1" in dialog._navigation["energy"].item.text()
        assert "⚠ 1" in dialog._navigation["convergence"].item.text()
        dialog._show_model_error(dialog._update_calculation_availability())
        assert dialog.navigation.currentItem() == dialog._navigation["energy"].item
        assert not dialog.calculate_button.isEnabled()
        assert "Energy window" in dialog.calculate_button.toolTip()
        assert "Advisory" not in dialog.calculate_button.toolTip()
        assert dialog.save_input_button.isEnabled()
        def fail(*args, **kwargs):
            raise RuntimeError("validation bug")
        patch.setattr(InputParameters, "validate", fail)
        with pytest.raises(RuntimeError, match="validation bug"):
            dialog._update_calculation_availability()
    monkeypatch.setattr(InputParameters, "validate", native_validate)
    history = RecentFiles(tmp_path / "recent.json")
    dialog.recent_files = history
    target = tmp_path / "saved.inp"
    monkeypatch.setattr(input_flows.QFileDialog, "getSaveFileName",
                        lambda *_args, **_kwargs: (str(target), ""))
    dialog.save_input_button.click()
    assert InputParameters.from_file(str(target)).SCF.NITER() == 314
    assert history.paths("input") == (str(target.resolve()),)
    assert dialog.result() == 0
    assert source.SCF.NITER() == original
    dialog.close()


def test_save_input_uses_native_serializer_and_cancel_is_noop(monkeypatch, tmp_path):
    parameters = InputParameters.create("scf")
    directory = tmp_path / "calculations" / "run"
    directory.mkdir(parents=True)
    parameters.CONTROL.POTFIL = str(directory / "input.pot")
    path = tmp_path / "test.inp"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        input_flows.QFileDialog, "getSaveFileName",
        lambda *_args, **_kwargs: (str(path), ""),
    )
    atoms = Atoms("Fe", cell=(3, 3, 3), pbc=(True, True, False))
    assert input_flows.choose_and_save_input_parameters(parameters.copy(copy_values=True), None, atoms=atoms, directory=directory)
    saved = path.read_text()
    assert "POTFIL=input.pot" in saved
    assert "NKTAB2D" in saved and "KKRMODE=TB" in saved
    with monkeypatch.context() as patch:
        patch.setattr(input_flows.QFileDialog, "getSaveFileName", lambda *_args, **_kwargs: ("", ""))
        assert not input_flows.choose_and_save_input_parameters(parameters, None)
        assert path.read_text() == saved

    from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
    from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
    from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
    from ase2sprkkr_gui.gui.flows import files as workspace_files

    controller = WorkspaceController(WorkspaceState(input_parameters=parameters, directory=str(directory)))
    recent = RecentFiles(tmp_path / "recent.json")
    assert workspace_files.save_input_parameters(controller, recent, None)
    assert not controller.has_unsaved_input_parameters
    assert parameters.directory is None
    assert InputParameters.from_file(path).CONTROL.POTFIL() == "input.pot"
