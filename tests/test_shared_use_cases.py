from __future__ import annotations


import pytest
from ase import Atoms

from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import (
    CalculationNotReady,
    WorkspaceController,
)
from ase2sprkkr_gui.gui.flows import calculation as calculation_flow
from ase2sprkkr_gui.gui.flows import input_editing as input_editing_flow
from ase2sprkkr_gui.gui.flows import structures as structure_flows


class _Parameters:
    def __init__(self, name: str) -> None:
        self.name = name

    def copy(self, *, copy_values: bool):
        assert copy_values
        return _Parameters(f"{self.name}-copy")
from gui_test_support import workspace_controller


def test_workspace_editing_flows_publish_only_accepted_documents(monkeypatch, tmp_path):
    controller = WorkspaceController(WorkspaceState())
    messages = []
    with monkeypatch.context() as patch:
        def fail_if_called(_atoms):
            pytest.fail("ElementAssignmentDraft must not receive None")
        patch.setattr(structure_flows, "ElementAssignmentDraft", fail_if_called)
        patch.setattr(structure_flows.QMessageBox, "information",
                      lambda _parent, title, text: messages.append((title, text)))
        assert not structure_flows.edit_site_elements(controller, None)
    assert messages == [("No Structure", "Load or create a structure first.")]

    original = Atoms("Fe")
    for atoms in (None, original):
        if atoms is not None:
            controller.replace_structure(atoms)
        assert not controller.can_calculate()
        with pytest.raises(CalculationNotReady):
            controller.create_calculation_request()

    def edit_structure(atoms, *, parent):
        assert parent is None and atoms is original
        edited = atoms.copy()
        edited.symbols = "Cu"
        return edited

    assert structure_flows.edit_current_structure(controller, None, edit_structure, error_title="Edit Error")
    assert controller.atoms is not original
    assert original.get_chemical_symbols() == ["Fe"]
    assert controller.atoms.get_chemical_symbols() == ["Cu"]
    assert controller.restarted

    original_parameters, edited_parameters = _Parameters("original"), _Parameters("edited")
    controller.replace_input_parameters(original_parameters)
    assert controller.can_calculate()
    chosen = tmp_path / "calculation"
    monkeypatch.setattr(calculation_flow.QFileDialog, "getExistingDirectory",
                        lambda *_args, **_kwargs: str(chosen))
    assert calculation_flow.choose_working_directory(controller, None)
    assert controller.directory == str(chosen) and controller.can_calculate()

    published = controller.atoms
    def edit_parameters(parameters, *, parent, show_changed_only, atoms, directory):
        assert parent is None and not show_changed_only
        assert parameters is not original_parameters
        assert parameters.name == "original-copy"
        assert atoms is published and directory == str(chosen)
        return edited_parameters

    monkeypatch.setattr(input_editing_flow, "edit_input_parameters", edit_parameters)
    assert input_editing_flow.edit_current_input_parameters(controller, None)
    assert controller.input_parameters is edited_parameters


def test_run_calculation_does_not_hide_parameter_copy_value_error(tmp_path):
    class BrokenParameters:
        def copy(self, *, copy_values: bool):
            assert copy_values
            raise ValueError("broken parameter copy")

    controller = workspace_controller(tmp_path, parameters=BrokenParameters())

    with pytest.raises(ValueError, match="broken parameter copy"):
        calculation_flow.run_calculation(
            controller,
            RecentFiles(),
            None,
            select_profile=False,
        )
