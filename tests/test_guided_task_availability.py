from __future__ import annotations

import pytest
from ase import Atoms
from ase2sprkkr import InputParameters

from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.dialogs import guided_input as guided_input_module
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedTaskUnavailable
from ase2sprkkr_gui.gui.flows import calculation as calculation_flow


def _controller(tmp_path) -> WorkspaceController:
    return WorkspaceController(
        WorkspaceState(
            atoms=Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True),
            directory=str(tmp_path),
        )
    )


@pytest.mark.parametrize("error", [None, ImportError("missing backend module"),
                                    KeyError("broken definition"), RuntimeError("broken task definition")])
def test_only_missing_task_or_backend_import_error_becomes_unavailable(monkeypatch, error):
    monkeypatch.setattr(guided_input_module.InputParameters, "is_task_name",
                        lambda _task: "SCF" if error is not None else False)

    def fail_create(_task):
        if error is None:
            pytest.fail("Unavailable task must not be materialized")
        raise error

    monkeypatch.setattr(guided_input_module.InputParameters, "create", fail_create)
    expected = GuidedTaskUnavailable if error is None or isinstance(error, ImportError) else type(error)
    with pytest.raises(expected) as raised:
        guided_input_module.select_guided_input_parameters("scf", dataset_default_mode="auto")
    if error is None:
        assert "SCF backend task is not available" in str(raised.value)
    else:
        assert (raised.value.__cause__ if isinstance(error, ImportError) else raised.value) is error


@pytest.mark.parametrize("outcome", ["unavailable", "launch-error", "no-directory"])
def test_guided_task_error_boundary_and_deferred_directory(monkeypatch, tmp_path, outcome):
    controller = _controller(tmp_path)
    if outcome == "no-directory":
        controller.change_directory(None)
    recent = RecentFiles(tmp_path / "recent.json")
    parameters = InputParameters.create("SCF")
    messages, calls = [], []

    def edit(*_args, **_kwargs):
        if outcome == "unavailable":
            raise GuidedTaskUnavailable("SCF backend task could not be loaded")
        return parameters

    def run(*_args, **kwargs):
        if outcome == "launch-error":
            raise ImportError("programming error after task setup")
        calls.append((controller.directory, kwargs["request_override"]))
        return "run"

    monkeypatch.setattr(calculation_flow, "select_guided_input_parameters", edit)
    monkeypatch.setattr(calculation_flow, "run_calculation", run)
    monkeypatch.setattr(calculation_flow.QMessageBox, "critical",
                        lambda _parent, title, text: messages.append((title, text)))
    monkeypatch.setattr(calculation_flow, "choose_working_directory",
                        lambda *a, **kw: pytest.fail("Directory selection must follow input editing"))

    def launch():
        return calculation_flow.configure_and_run_task(
            controller, recent, object(), "scf", dataset_default_mode="auto",
        )

    if outcome == "launch-error":
        with pytest.raises(ImportError, match="programming error after task setup"):
            launch()
        assert not messages and not calls
    elif outcome == "unavailable":
        assert launch() is None and not calls
        assert messages == [("Task Unavailable", "SCF backend task could not be loaded")]
    else:
        assert launch() == "run" and not messages
        assert len(calls) == 1 and calls[0][0] is None
        assert calls[0][1].input_parameters.task_name.lower() == "scf"
    assert controller.input_parameters is None


@pytest.mark.parametrize("changed", [False, True])
def test_cluster_guided_task_requests_native_host_before_committing(monkeypatch, tmp_path, changed):
    from ase2sprkkr_gui.gui.flows import files as file_flows
    from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
    from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController

    from ase2sprkkr_gui.ase.embedding import EmbeddingDraft

    host = Atoms("Fe", cell=(3, 3, 3), pbc=True)
    draft = EmbeddingDraft(host)
    draft.include([draft.center])
    controller = WorkspaceController(WorkspaceState(atoms=draft.to_atoms()))
    # Only an actual embedded structure with a geometry-only host belongs
    # to this workflow; isolated nonperiodic atoms are an unsupported kind.
    assert controller.structure_kind() == "0d"
    assert not controller.can_run_embedding()
    request = []

    def parameters(*_args, **_kwargs):
        if changed:
            controller.replace_structure(draft.to_atoms())
        return InputParameters.create("scf")

    monkeypatch.setattr(calculation_flow, "select_guided_input_parameters", parameters)
    monkeypatch.setattr(calculation_flow.QMessageBox, "warning", lambda *args: None)
    monkeypatch.setattr(file_flows, "ensure_embedded_host_potential",
                        lambda ctrl, parent: request.append((ctrl, parent)) or False)
    assert calculation_flow.configure_and_run_task(
        controller, RecentFiles(tmp_path / "recent.json"), None, "scf",
        dataset_default_mode="auto",
    ) is None
    assert request == ([] if changed else [(controller, None)])
    assert controller.input_parameters is None
