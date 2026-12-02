import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ase2sprkkr_gui-test-matplotlib")

import pytest
from ase import Atoms
from types import SimpleNamespace
from ase2sprkkr.common.warnings import DataValidityError
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.dialogs import guided_input
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog
from ase2sprkkr_gui.gui.flows import files as workspace_file_flows
from ase2sprkkr_gui.gui.flows import input_parameters as input_parameter_flows
from ase2sprkkr_gui.gui.input_parameters.session import create_input_parameters_session
from ase2sprkkr_gui.gui.input_parameters.validation import (
    InputParametersValidationError,
    validate_setup,
)


@pytest.fixture
def application():
    return QApplication.instance() or QApplication([])


def _raise(error):
    raise error


@pytest.mark.parametrize("failure", ["parse", "schema", "session"])
def test_input_load_reports_user_errors_but_propagates_session_errors(monkeypatch, tmp_path, application, failure):
    session = create_input_parameters_session(InputParameters.create("scf"))
    messages = []

    def read(_path):
        if failure == "parse":
            raise RuntimeError("broken input")
        return InputParameters.create("dos" if failure == "schema" else "scf")

    monkeypatch.setattr(input_parameter_flows.InputParameters, "from_file", read)
    monkeypatch.setattr(input_parameter_flows.QMessageBox, "critical",
                        lambda _parent, _title, text: messages.append(text))
    path = tmp_path / "input.inp"
    if failure == "session":
        monkeypatch.setattr(session, "replace_parameters",
                            lambda *a, **kw: _raise(RuntimeError("session invariant")))
        with pytest.raises(RuntimeError, match="session invariant"):
            input_parameter_flows.load_input_parameters(session, path, None)
        assert not messages
    else:
        assert not input_parameter_flows.load_input_parameters(session, path, None)
        assert messages == [("Failed to load input parameters:\nbroken input" if failure == "parse"
                             else messages[0])]
        if failure == "schema":
            assert "Expected SCF input-parameter schema, got DOS." in messages[0]


def test_text_editor_flow_does_not_hide_dialog_error(monkeypatch, application):
    session = create_input_parameters_session(InputParameters.create("scf"))

    class BrokenEditor:
        def __init__(self, *_args, **_kwargs):
            pass

        def exec(self):
            raise RuntimeError("dialog bug")

    monkeypatch.setattr(input_parameter_flows, "InputFileEditor", BrokenEditor)

    with pytest.raises(RuntimeError, match="dialog bug"):
        input_parameter_flows.edit_input_parameters_file(session, None)


def test_guided_expert_does_not_hide_dialog_error(monkeypatch, application):
    dialog = GuidedInputParametersDialog("scf", InputParameters.create("scf"))
    monkeypatch.setattr(dialog, "_commit_pending", lambda: True)
    monkeypatch.setattr(
        guided_input,
        "edit_input_parameters_session",
        lambda *_args, **_kwargs: _raise(RuntimeError("expert bug")),
    )

    with pytest.raises(RuntimeError, match="expert bug"):
        dialog._open_expert_settings()
    dialog.close()


@pytest.mark.parametrize("kind", ["structure", "input", "output"])
@pytest.mark.parametrize("controller_failure", [False, True])
def test_workspace_load_reports_backend_errors_but_not_controller_errors(monkeypatch, tmp_path, application, kind, controller_failure):
    controller = WorkspaceController()
    if kind == "structure":
        reader, reader_name, loaded = workspace_file_flows, "ase_read", Atoms("Fe")
        method, load, path = "replace_structure", workspace_file_flows.load_structure, tmp_path / "Fe.cif"
        message = "Failed to load structure:"
    elif kind == "input":
        reader, reader_name, loaded = workspace_file_flows.InputParameters, "from_file", object()
        method, load, path = "replace_input_parameters", workspace_file_flows.load_input_parameters, tmp_path / "Fe.inp"
        message = "Failed to load input parameters:"
    else:
        reader, reader_name = workspace_file_flows, "load_result_file"
        loaded = SimpleNamespace(potential_path=None, output_path=None)
        method, load, path = "adopt_external_result", workspace_file_flows.load_output, tmp_path / "Fe.out"
        message = "Failed to load SPR-KKR output:"
    messages = []
    monkeypatch.setattr(workspace_file_flows.QMessageBox, "critical", lambda _parent, _title, text: messages.append(text))
    if controller_failure:
        monkeypatch.setattr(reader, reader_name, lambda *a, **kw: loaded)
        monkeypatch.setattr(controller, method, lambda *a, **kw: _raise(RuntimeError("controller invariant")))
        with pytest.raises(RuntimeError, match="controller invariant"):
            load(controller, object(), path, None)
        assert not messages
    else:
        monkeypatch.setattr(reader, reader_name, lambda *a, **kw: _raise(RuntimeError(kind + " parse")))
        assert not load(controller, object(), path, None)
        assert messages == [message + "\n" + kind + " parse"]


def test_workspace_structure_save_does_not_hide_controller_error(
    monkeypatch, tmp_path, application
):
    path = tmp_path / "Fe.xyz"

    class Controller:
        @property
        def atoms(self):
            raise RuntimeError("controller invariant")

    monkeypatch.setattr(
        workspace_file_flows.QFileDialog,
        "getSaveFileName",
        lambda *_args: (str(path), ""),
    )
    messages = []
    monkeypatch.setattr(
        workspace_file_flows.QMessageBox,
        "critical",
        lambda _parent, _title, text: messages.append(text),
    )

    with pytest.raises(RuntimeError, match="controller invariant"):
        workspace_file_flows.save_structure(Controller(), object(), None)
    assert messages == []


class _ValidationParameters:
    task_name = "scf"

    def __init__(self, error):
        self.error = error

    def validate(self, **_kwargs):
        raise self.error

    def __contains__(self, _name):
        return False


def test_validate_setup_wraps_expected_validation_error():
    parameters = _ValidationParameters(DataValidityError("bad value"))

    with pytest.raises(InputParametersValidationError, match="bad value"):
        validate_setup(parameters)


def test_validate_setup_does_not_hide_programming_error():
    parameters = _ValidationParameters(RuntimeError("validation bug"))

    with pytest.raises(RuntimeError, match="validation bug"):
        validate_setup(parameters)
