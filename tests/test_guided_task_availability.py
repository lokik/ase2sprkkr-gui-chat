from __future__ import annotations

import pytest
from ase import Atoms
from ase2sprkkr import InputParameters

from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.dialogs import guided_input as guided_input_module
from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedTaskUnavailable
from ase2sprkkr_gui.gui.flows import calculation as calculation_flow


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
