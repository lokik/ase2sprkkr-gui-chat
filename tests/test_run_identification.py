"""Regression tests for editing output identifiers at launch."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from ase import Atoms
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.dialogs.profiles import ProfileSelectionDialog, RunIdentification
from ase2sprkkr_gui.gui.flows import calculation as calculation_flow
from ase2sprkkr_gui.gui.input_parameters.dataset import dataset_value


def _Parameters(dataset="original", adsi="SCF"):
    parameters = InputParameters.create("SCF")
    parameters.CONTROL.DATASET = dataset
    parameters.CONTROL.ADSI = adsi
    return parameters


class _Profiles:
    def names(self):
        return []

    def resolved_name(self, _name):
        return None

    def describe(self, _name):
        return "Built-in local profile"


@pytest.fixture
def application():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("field,value", [
    ("dataset_edit", "-3"), ("dataset_edit", "Fe$(id)"),
    ("dataset_edit", "Fe;id"), ("adsi_edit", "bad#name"),
    ("dataset_edit", " Fe "), ("adsi_edit", "bad$(id)"), ("adsi_edit", "bad name"),
    ("dataset_edit", "absolute-hyphen"),
])
def test_run_dialog_rejects_unsafe_identifiers(application, monkeypatch, tmp_path, field, value):
    from ase2sprkkr_gui.gui.dialogs import profiles

    dialog = ProfileSelectionDialog(
        input_parameters=_Parameters(), store=_Profiles(), directory=str(tmp_path),
    )
    warnings = []
    monkeypatch.setattr(profiles.QMessageBox, "warning", lambda *_args: warnings.append(_args))
    getattr(dialog, field).setText(str(tmp_path / "-3") if value == "absolute-hyphen" else value)
    dialog.accept()
    assert warnings
    if value == "absolute-hyphen":
        assert warnings[0][1] == "Invalid CONTROL.DATASET"
        assert "hyphen" in warnings[0][2]
    assert dialog.result() == dialog.DialogCode.Rejected
    dialog.close()


@pytest.mark.parametrize("dataset,adsi", [
    ("sub/-Fe+@%!:^~", "SCF"), ("Fe", "labels/-run+@%!:^~"),
    ("Železo", "běh"), (".Fe", ""), ("../Fe", "-3"),
    ("Fe_bcc_02", "relaxed"), ("", "SCF"),
])
def test_run_dialog_accepts_native_identifiers(application, tmp_path, dataset, adsi):
    parameters = _Parameters()
    dialog = ProfileSelectionDialog(
        input_parameters=parameters, store=_Profiles(), directory=str(tmp_path),
    )
    assert dialog.dataset_edit.text() == "original"
    assert dialog.adsi_edit.text() == "SCF"
    assert "DATASET" in dialog.dataset_edit.toolTip()
    assert "ADSI" in dialog.adsi_edit.toolTip()
    dialog.dataset_edit.setText(dataset)
    dialog.adsi_edit.setText(adsi)
    dialog.accept()
    assert dialog.result() == dialog.DialogCode.Accepted
    assert dialog.identification() == RunIdentification(dataset or None, adsi)
    assert parameters.CONTROL.DATASET() == "original"
    assert parameters.CONTROL.ADSI() == "SCF"
    assert dialog.input_parameters is not parameters
    assert (dataset_value(dialog.input_parameters), dialog.input_parameters.CONTROL.ADSI() or "") == (dataset or None, adsi)


def test_run_dialog_displays_option_validation_error(application, monkeypatch, tmp_path):
    from ase2sprkkr.common.options import Option
    from ase2sprkkr.common.warnings import DataValidityError
    from ase2sprkkr_gui.gui.dialogs import profiles

    original_validate = Option.validate

    def validate(option, *args, **kwargs):
        if option.name == "ADSI":
            raise DataValidityError("Native option validation message")
        return original_validate(option, *args, **kwargs)

    warnings = []
    monkeypatch.setattr(Option, "validate", validate)
    monkeypatch.setattr(profiles.QMessageBox, "warning", lambda *args: warnings.append(args))
    dialog = ProfileSelectionDialog(
        input_parameters=_Parameters(), store=_Profiles(), directory=str(tmp_path),
    )
    dialog.accept()
    assert warnings[0][2] == "Native option validation message"
    assert dialog.result() == dialog.DialogCode.Rejected


@pytest.mark.parametrize("retry_accepted", [False, True])
def test_accepted_run_identification_overrides_only_launch_snapshot(application, monkeypatch, tmp_path, retry_accepted):
    parameters = _Parameters()
    controller = WorkspaceController(WorkspaceState(
        atoms=Atoms("Fe"), input_parameters=parameters, directory=str(tmp_path),
    ))
    original = controller.create_calculation_request()
    launched, selected = [], []

    class Window:
        def __init__(self, **kwargs):
            launched.append(kwargs)

        def show(self):
            pass

        def start(self):
            pass

    def select(_parent, **kwargs):
        selected.append(kwargs)
        if len(selected) == 1:
            assert kwargs["input_parameters"] is original.input_parameters
            draft = _Parameters("new_dataset", "new_label")
        else:
            assert kwargs["input_parameters"] is launched[0]["request"].input_parameters
            assert kwargs["selected_profile_name"] == "remote-profile"
            assert kwargs["directory"] == str(tmp_path)
            assert kwargs["active_project_id"] == "project-1"
            assert kwargs["directory_is_explicit"]
            if not retry_accepted:
                return False, None, None, None, None, False, False
            draft = _Parameters("retry_dataset", "retry_label")
        return True, "remote-profile", draft, str(tmp_path), "project-1", False, False

    monkeypatch.setattr(calculation_flow, "SprkkrRunWindow", Window)
    monkeypatch.setattr(calculation_flow, "_select_profile", select)
    monkeypatch.setattr(calculation_flow, "profile_summary_fields", lambda _name: ())
    recent = RecentFiles(tmp_path / "recent.json")
    generation = controller.input_parameters_generation
    with monkeypatch.context() as patch:
        patch.setattr(calculation_flow, "_select_profile", lambda *a, **kw: (False, None, None, None, None, False, False))
        assert calculation_flow.run_calculation(controller, recent, object(), request_override=original) is None
        assert not launched
    assert calculation_flow.run_calculation(controller, recent, object(), request_override=original) is not None
    controller.change_directory(str(tmp_path / "other"))
    controller.set_active_project("other-project")
    launched[0]["on_back_to_setup"]()
    assert len(launched) == (2 if retry_accepted else 1)
    assert len(selected) == 2
    assert launched[0]["request"].input_parameters.CONTROL.DATASET() == "new_dataset"
    assert launched[0]["request"].input_parameters.CONTROL.ADSI() == "new_label"
    if retry_accepted:
        assert launched[1]["request"].input_parameters.CONTROL.DATASET() == "retry_dataset"
        assert launched[1]["request"].atoms is original.atoms
        assert launched[1]["request"].state_id == original.state_id
    assert original.input_parameters.CONTROL.DATASET() == parameters.CONTROL.DATASET() == "original"
    assert original.input_parameters.CONTROL.ADSI() == parameters.CONTROL.ADSI() == "SCF"
    assert controller.input_parameters is parameters
    assert controller.input_parameters_generation == generation


@pytest.mark.parametrize("edit_timing", ["none", "during_setup", "retry", "before_submission_ack", "after_submission_ack", "override"])
def test_submitted_run_saves_only_the_input_revision_written_at_launch(
    application, monkeypatch, tmp_path, edit_timing,
):
    """The input is saved at submit(), not when DOS finishes or results load."""
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
    from ase2sprkkr_gui.gui.application.workspace_controller import ResultAdoption

    controller = WorkspaceController(
        WorkspaceState(
            atoms=Atoms("Fe"),
            input_parameters=_Parameters(dataset="dos"),
            directory=str(tmp_path),
        )
    )
    assert controller.has_unsaved_input_parameters

    launched = {}

    class Window:
        def __init__(self, **kwargs):
            launched.update(kwargs)

        def show(self):
            pass

        def start(self):
            pass

    monkeypatch.setattr(calculation_flow, "SprkkrRunWindow", Window)
    monkeypatch.setattr(calculation_flow, "profile_summary_fields", lambda _name: ())

    original_atoms, original_state = controller.atoms, controller.state_id

    def select(_parent, **kwargs):
        assert kwargs["input_parameters"].CONTROL.DATASET() == "dos"
        if edit_timing == "during_setup":
            controller.replace_input_parameters(_Parameters(dataset="changed_in_setup"))
            controller.replace_structure(Atoms("Cu"))
        return True, None, kwargs["input_parameters"], str(tmp_path), None, False, False

    monkeypatch.setattr(calculation_flow, "_select_profile", select)
    recent = RecentFiles(tmp_path / "recent.json")
    override = controller.create_calculation_request() if edit_timing == "override" else None
    assert calculation_flow.run_calculation(
        controller, recent, object(),
        select_profile=override is None, request_override=override,
        on_result_loaded=lambda loaded, _request: ResultAdoption(loaded, SimpleNamespace(output_path=None)),
    ) is not None
    request = launched["request"]
    assert request.atoms is original_atoms and request.state_id == original_state
    assert request.input_parameters.CONTROL.DATASET() == "dos"
    # Preparing the monitor is not sufficient; the backend must accept submit.
    assert controller.has_unsaved_input_parameters

    if edit_timing == "retry":
        controller.replace_input_parameters(_Parameters(dataset="changed_on_retry"))
        controller.replace_structure(Atoms("Cu"))
        launched["on_back_to_setup"]()
        assert launched["request"].atoms is original_atoms
        assert launched["request"].state_id == original_state
        assert launched["request"].input_parameters.CONTROL.DATASET() == "dos"
    if edit_timing == "before_submission_ack":
        controller.replace_input_parameters(_Parameters(dataset="changed_early"))

    input_path = tmp_path / "Fe_SCF.inp"
    launched["on_submitted"](str(input_path))
    assert recent.paths("input") == (str(input_path.resolve()),)
    if edit_timing == "after_submission_ack":
        controller.replace_input_parameters(_Parameters(dataset="changed_later"))

    changed = edit_timing != "none"
    assert controller.has_unsaved_input_parameters is changed

    # Postprocessing completion does not change the saved revision again.
    launched["on_finished"](LoadedResult(None))
    assert controller.has_unsaved_input_parameters is changed


@pytest.mark.parametrize("preparation_succeeds", [True, False])
def test_save_files_only_marks_inputs_saved_only_after_success(
    application, monkeypatch, tmp_path, preparation_succeeds,
):
    controller = WorkspaceController(WorkspaceState(
        atoms=Atoms("Fe"),
        input_parameters=_Parameters(dataset="dos"),
        directory=str(tmp_path),
    ))
    monkeypatch.setattr(
        calculation_flow, "_select_profile",
        lambda *_args, **kwargs: (
            True, None, kwargs["input_parameters"], str(tmp_path), None, True, False,
        ),
    )
    monkeypatch.setattr(
        calculation_flow, "SprkkrRunWindow",
        lambda **_kwargs: pytest.fail("Save-only must not launch"),
    )

    manager = object()
    messages = []
    history = RecentFiles(tmp_path / "recent.json")

    class Preparation:
        def __init__(self, request, cancellation, *, profile_name, execution_manager):
            assert request.directory == str(tmp_path)
            assert profile_name is None and execution_manager is manager

        def prepare_files(self):
            if not preparation_succeeds:
                raise OSError("input write failed")
            written = SimpleNamespace(
                CONTROL=SimpleNamespace(POTFIL_CLU=lambda: None)
            )
            return written, str(tmp_path / "dos.inp"), "Fe.pot", None

    monkeypatch.setattr(calculation_flow, "SprkkrExecution", Preparation)
    monkeypatch.setattr(calculation_flow.QMessageBox, "information",
                        lambda *_args: messages.append("success"))
    monkeypatch.setattr(calculation_flow.QMessageBox, "critical",
                        lambda *_args: messages.append("failure"))
    assert controller.has_unsaved_input_parameters
    assert calculation_flow.run_calculation(
        controller, history, object(), preparation_manager=manager,
    ) is None
    assert controller.has_unsaved_input_parameters is not preparation_succeeds
    assert messages == ["success" if preparation_succeeds else "failure"]
    assert history.paths("input") == ((str(tmp_path / "dos.inp"),) if preparation_succeeds else ())



def test_execution_dialog_requires_working_directory_and_can_browse(
    application, monkeypatch, tmp_path
):
    from ase2sprkkr_gui.gui.dialogs import profiles

    dialog = ProfileSelectionDialog(
        input_parameters=_Parameters(), store=_Profiles()
    )
    warnings = []
    monkeypatch.setattr(
        profiles.QMessageBox, "warning",
        lambda _dialog, title, message: warnings.append((title, message)),
    )
    dialog.accept()
    assert warnings and warnings[0][0] == "Calculation Directory Required"
    assert dialog.result() == dialog.DialogCode.Rejected

    monkeypatch.setattr(
        profiles.QFileDialog, "getExistingDirectory",
        lambda *_args: str(tmp_path),
    )
    dialog._browse_directory()
    assert dialog.directory_name() == str(tmp_path)
    dialog.accept()
    assert dialog.result() == dialog.DialogCode.Accepted
    dialog.close()


@pytest.mark.parametrize("named", [False, True])
def test_save_only_is_a_special_non_persistent_profile_choice(application, tmp_path, named):
    class NamedProfiles:
        def names(self):
            return ["local", "remote"]

        def resolved_name(self, _name):
            return None

        def describe(self, name):
            return f"Profile: {name}"

    store = NamedProfiles() if named else _Profiles()
    dialog = ProfileSelectionDialog(directory=str(tmp_path), store=store)
    assert dialog._confirm_button.text() == "Run"
    assert not dialog.save_only_selected()
    assert not dialog.clear_cache_selected()
    dialog.clear_cache_checkbox.setChecked(True)
    assert dialog.clear_cache_selected()
    if named:
        assert dialog.profiles.currentText() == dialog.profile_name() == "local"
    assert dialog.profiles.itemText(dialog.profiles.count() - 1) == "<Save input files only>"

    dialog.profiles.setCurrentIndex(dialog.profiles.count() - 1)
    assert dialog.save_only_selected()
    assert dialog.profile_name() is None
    assert dialog._confirm_button.text() == "Save files"
    assert not dialog.clear_cache_checkbox.isEnabled()
    assert not dialog.clear_cache_selected()
    assert "without starting" in dialog.description.text()
    assert dialog.identification() is None
    assert store.names() == (["local", "remote"] if named else [])
    dialog._reload_profiles()
    assert dialog.save_only_selected()
    assert dialog._confirm_button.text() == "Save files"

    dialog.profiles.setCurrentIndex(0)
    assert not dialog.save_only_selected()
    assert dialog.clear_cache_checkbox.isEnabled()
    assert dialog.clear_cache_selected()
    assert dialog._confirm_button.text() == "Run"
    assert ("Profile: local" if named else "Built-in local profile") in dialog.description.text()
    dialog.close()
    if not named:
        dialog = ProfileSelectionDialog(store=store, require_directory=False)
        assert dialog.profiles.count() == 1
        assert dialog.profiles.itemText(0) == "Automatic / built-in"
        assert not dialog.save_only_selected()
        dialog.close()


