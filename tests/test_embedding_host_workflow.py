"""Embedding creation must establish its native host before SCF setup."""
from __future__ import annotations

import pytest
from ase.build import bulk
from ase2sprkkr import InputParameters, Potential, SPRKKRAtoms

from ase2sprkkr_gui.ase.embedding import EmbeddingDraft, embedding_source
from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.dialogs.structures import embedding as embedding_dialog
from ase2sprkkr_gui.gui.flows import calculation, files, structures


@pytest.mark.parametrize("source_kind,host_status", [
    ("python_bulk", "START"), ("geometry_cluster", "START"), ("layered_geometry", "START"),
    *((kind, status) for kind in ("native_host", "native_layered")
      for status in ("START", "ITR", "CONVERGED")),
])
def test_created_cluster_reuses_native_host_during_scf(monkeypatch, tmp_path, source_kind, host_status):
    from ase import Atoms
    source = (Atoms("Cu", cell=[2., 2., 2.], positions=[[0, 0, 0]], pbc=True)
              if source_kind == "python_bulk" else bulk("Fe", "bcc", a=2.87, cubic=True))
    original_host = None
    if source_kind in ("native_host", "native_layered"):
        if source_kind == "native_layered":
            from pathlib import Path
            import ase2sprkkr
            original_host = Potential.from_file(Path(ase2sprkkr.__file__).parent / "potentials/examples/GeTe.pot")
            source = original_host.atoms
        else:
            original_host = SPRKKRAtoms.promote_ase_atoms(source).potential
        original_host.atoms.sprkkr_scf["SCFSTATUS"] = host_status
    elif source_kind == "geometry_cluster":
        draft = EmbeddingDraft(source)
        draft.include([draft.center])
        source = draft.to_atoms()
    elif source_kind == "layered_geometry":
        from ase2sprkkr.sprkkr.atoms_region import AtomsRegion

        source = SPRKKRAtoms(
            "Fe3", positions=[[0, 0, 0], [0, 0, 2], [0, 0, 4]],
            cell=[2, 2, 6], pbc=[True, True, False],
        )
        cell = source.cell.copy()
        cell[2] /= 3
        for index, name in enumerate(("left", "central", "right")):
            AtomsRegion(name, slice(index, index + 1), cell.copy(),
                        pbc=[True, True, name != "central"], atoms=source)
    controller = WorkspaceController(WorkspaceState(atoms=source))
    hosts = []
    if source_kind == "python_bulk":
        revision = controller.structure_generation
        def fail_host(_atoms):
            raise ValueError("Cannot create host")

        warnings = []
        with monkeypatch.context() as patch:
            patch.setattr(Potential, "from_atoms", fail_host)
            patch.setattr(embedding_dialog, "select_build_embedding_structure",
                          lambda *a: pytest.fail("The editor cannot open before its native host exists"))
            patch.setattr(structures.QMessageBox, "warning",
                          lambda _parent, _title, message: warnings.append(message))
            assert structures.build_embedding_structure(controller, None) is None
        assert warnings == ["Cannot create host"]
        assert controller.atoms is source and controller.structure_generation == revision
        with monkeypatch.context() as patch:
            patch.setattr(embedding_dialog, "select_build_embedding_structure", lambda *a: None)
            assert structures.build_embedding_structure(controller, None) is None
        assert controller.atoms is source and controller.structure_generation == revision

    def accept_cluster(candidate, _parent):
        host, existing = embedding_source(candidate)
        assert isinstance(host, Potential)
        hosts.append(host)
        if original_host is not None:
            assert host is original_host and existing is None
        if source_kind == "python_bulk":
            dialog = embedding_dialog.BuildEmbeddingDialog(candidate)
            dialog.occupation.set_occupation({"Fe": 1.0})
            dialog._assign_occupation()
            assert len(dialog.draft.entries) == 1
            dialog._accept()
            assert dialog.result_atoms.sites[0].occupation.to_dict(True) == {"Fe": 1.0}
            return dialog.result_atoms
        draft = EmbeddingDraft(host, existing)
        draft.include([draft.center])
        return draft.to_atoms()

    def unexpected_host_prompt(*_args, **_kwargs):
        pytest.fail("A cluster created in the GUI must already have its host potential")

    monkeypatch.setattr(embedding_dialog, "select_build_embedding_structure", accept_cluster)
    monkeypatch.setattr(files.QFileDialog, "getOpenFileName", unexpected_host_prompt)
    result = structures.build_embedding_structure(controller, None)
    assert result is controller.atoms
    assert controller.can_run_embedding()
    assert result.embedding_host is hosts[0]
    if source_kind == "python_bulk":
        import numpy as np
        assert controller.structure_kind() == "0d" and not controller.can_calculate()
        assert result.embedding_host.atoms is not source
        np.testing.assert_allclose(result.embedding_host.atoms.positions, source.positions)
        assert source.get_chemical_symbols() == ["Cu"]
        revision = controller.structure_generation
        with monkeypatch.context() as patch:
            patch.setattr(embedding_dialog, "select_build_embedding_structure", lambda atoms, _parent: atoms)
            assert structures.build_embedding_structure(controller, None) is None
        assert controller.atoms is result and controller.structure_generation == revision
    if source_kind == "layered_geometry":
        assert set(hosts[0].atoms.regions) == {"left", "central", "right"}
        for name, region in source.regions.items():
            assert region.atoms is source
            assert hosts[0].atoms.regions[name].atoms is hosts[0].atoms
    if original_host is not None:
        assert hosts[0] is original_host
    else:
        # Creating a START host must not mutate the original structure.
        assert not isinstance(source, SPRKKRAtoms) or not source.has_potential()

    from ase2sprkkr_gui.gui.workflow.model import BuildEmbedding, ConvergeHostScf, RunTask, WorkflowSection
    from ase2sprkkr_gui.gui.workflow.planner import WorkflowPlanner

    assert not controller.can_calculate() and not controller.is_scf_converged()
    plan = WorkflowPlanner().for_workspace(controller)
    actions = plan.group(WorkflowSection.CALCULATE).actions
    expected = {"START": {ConvergeHostScf()}, "ITR": {ConvergeHostScf(), RunTask("scf")},
                "CONVERGED": {RunTask("scf")}}
    assert {action.command for action in actions} == expected[host_status]
    if host_status != "START":
        assert ConvergeHostScf(restart_scf=True) in [a.command for a in plan.group(WorkflowSection.OTHER).actions]
    if host_status == "ITR":
        assert "may be unreliable" in next(a.description for a in actions if a.command == RunTask("scf"))
    assert hosts[0].atoms.sprkkr_scf.get("SCFSTATUS", "START") == host_status
    assert [a.command for a in plan.group(WorkflowSection.CREATE).actions] == [BuildEmbedding()]
    if host_status != "START":
        return

    parameters = InputParameters.create("SCF")
    recent = RecentFiles(tmp_path / "recent.json")
    messages = []
    monkeypatch.setattr(calculation.QMessageBox, "information",
                        lambda _parent, title, message: messages.append((title, message)))
    request = calculation._one_off_task_request(
        controller, parameters, expected_structure_generation=controller.structure_generation,
        parent=None,
    )
    assert calculation.run_calculation(
        controller, recent, None, select_profile=False, request_override=request,
    ) is None
    assert messages and messages[0][0] == "Host SCF Required"
    assert controller.input_parameters is None
    messages.clear()
    controller.replace_input_parameters(parameters)
    assert controller.can_calculate()
    monkeypatch.setattr(calculation, "select_guided_input_parameters",
                        lambda *_args, **_kwargs: parameters)
    launched = []
    real_run_calculation = calculation.run_calculation
    monkeypatch.setattr(calculation, "run_calculation",
                        lambda *_args, **_kwargs: launched.append(controller.atoms) or "run")
    # A freshly generated START host can be saved/edited but not used for
    # an embedded SCF calculation until its own periodic SCF was run.
    assert real_run_calculation(
        controller, recent, None,
    ) is None
    assert messages and messages[0][0] == "Host SCF Required"
    assert not launched
    hosts[0].atoms.sprkkr_scf["SCFSTATUS"] = "CONVERGED"
    assert calculation.configure_and_run_task(
        controller, recent, None,
        "scf", dataset_default_mode="auto",
    ) == "run"
    assert launched == [result]
    assert controller.atoms.embedding_host is hosts[0]


def test_completed_embedded_scf_output_unlocks_post_scf_tasks_when_clupot_still_iterating(
    tmp_path, monkeypatch,
):
    """An SCF OUT reporting convergence overrides native ITERATING in memory."""
    from ase2sprkkr import ResultLoader
    from ase2sprkkr.outputs.readers.scf import ScfResult
    from kkrunner.files import FileManifest
    from kkrunner.files.availability import capture_local_manifest
    from ase2sprkkr_gui.gui.application.result_loading import load_result
    from ase2sprkkr_gui.gui.workflow.model import WorkflowSection, RunTask
    from ase2sprkkr_gui.gui.workflow.planner import WorkflowPlanner

    host = SPRKKRAtoms.promote_ase_atoms(
        bulk("Fe", "bcc", a=2.87, cubic=True)
    ).potential
    host.atoms.sprkkr_scf["SCFSTATUS"] = "CONVERGED"
    draft = EmbeddingDraft(host)
    draft.include([draft.center])
    cluster = draft.to_atoms()
    native_cluster = cluster.potential
    cluster.sprkkr_scf["SCFSTATUS"] = "ITERATING"
    assert not cluster.sprkkr_is_scf_converged()

    parameters = InputParameters.create("SCF")
    parameters.CONTROL.CLUTYPE = "embedded"
    parameters.CONTROL.POTFIL = "host.pot"
    parameters.CONTROL.POTFIL_CLU = "cluster.pot"
    output = tmp_path / "cluster.out"
    output.write_text("SCF fixture")
    result = ScfResult(parameters, None, tmp_path, output_file=output)
    result.return_code = 0
    result.iterations = [{"converged": lambda: True}]
    # Real dependency paths are required by the GUI provenance check, even
    # when the backend potential parser itself is mocked.
    (tmp_path / "host.pot").write_bytes(b"host fixture")
    (tmp_path / "cluster.pot_new").write_bytes(b"cluster fixture")
    result.file_manifest = capture_local_manifest(FileManifest.from_declarations(
        directory=tmp_path, input_files=[tmp_path / "host.pot"],
        output_file=output, output_files=[tmp_path / "cluster.pot_new"],
    ))
    monkeypatch.setattr(ResultLoader, "potential", lambda *args, **kwargs: native_cluster)

    loaded = load_result(result, fallback_directory=tmp_path)
    assert loaded.potential_error is None
    assert loaded.atoms is not None
    assert loaded.atoms is not cluster
    assert not cluster.sprkkr_is_scf_converged()
    assert cluster.sprkkr_scf["SCFSTATUS"] == "ITERATING"
    assert loaded.atoms.sprkkr_is_scf_converged()
    assert loaded.atoms.sprkkr_scf["SCFSTATUS"] == "CONVERGED"
    assert loaded.atoms.embedding_host is host

    workspace = WorkspaceController(WorkspaceState(atoms=loaded.atoms))
    plan = WorkflowPlanner().for_workspace(workspace)
    commands = [action.command for action in plan.group(WorkflowSection.CALCULATE).actions]
    assert RunTask("scf") not in commands
    assert RunTask("dos") in commands
    assert "SCF status: CONVERGED" in plan.subtitle




@pytest.mark.parametrize(
    ("cluster_status", "host_status", "allow_scf", "allow_post_scf"),
    (
        ("START", "CONVERGED", True, False),
        ("ITERATING", "CONVERGED", True, True),
        ("CONVERGED", "CONVERGED", False, True),
        ("ITERATING", "START", False, False),
    ),
)
def test_embedded_iteration_allows_post_scf_without_changing_native_status(
    cluster_status, host_status, allow_scf, allow_post_scf,
):
    """Native ITERATING is usable for supported post-SCF tasks after reopening.

    The planner must not infer or persist CONVERGED, and a START host remains
    unusable as embedding boundary conditions.
    """
    from ase2sprkkr_gui.gui.workflow.model import WorkflowSection, RunTask
    from ase2sprkkr_gui.gui.workflow.planner import WorkflowPlanner

    host = SPRKKRAtoms.promote_ase_atoms(
        bulk("Fe", "bcc", a=2.87, cubic=True)
    ).potential
    host.atoms.sprkkr_scf["SCFSTATUS"] = host_status

    draft = EmbeddingDraft(host)
    draft.include([draft.center])
    atoms = draft.to_atoms()
    atoms.sprkkr_scf["SCFSTATUS"] = cluster_status
    workspace = WorkspaceController(WorkspaceState(atoms=atoms))
    plan = WorkflowPlanner().for_workspace(workspace)
    actions = plan.group(WorkflowSection.CALCULATE).actions
    commands = [action.command for action in actions]
    assert (RunTask("scf") in commands) is allow_scf
    assert (RunTask("dos") in commands) is allow_post_scf
    if cluster_status == "ITERATING" and allow_scf:
        scf = next(action for action in actions if action.command == RunTask("scf"))
        assert scf.title == "Continue SCF"
        assert "SCF status: iterating SCF" in plan.subtitle
    if cluster_status == "CONVERGED":
        assert "SCF status: CONVERGED" in plan.subtitle
    assert workspace.scf_status() == cluster_status
    assert atoms.sprkkr_scf["SCFSTATUS"] == cluster_status
    assert host.atoms.sprkkr_scf["SCFSTATUS"] == host_status



def test_host_scf_result_updates_a_cluster_edited_while_host_was_running(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from ase2sprkkr_gui.gui.workflow.model import ConvergeHostScf
    from ase2sprkkr_gui.gui.workflow.planner import WorkflowPlanner
    from ase2sprkkr_gui.gui.workflow.model import WorkflowSection, RunTask

    host = SPRKKRAtoms.promote_ase_atoms(
        bulk("Fe", "bcc", a=2.87, cubic=True)
    ).potential
    draft = EmbeddingDraft(host)
    draft.include([draft.center])
    cluster = draft.to_atoms()
    controller = WorkspaceController(WorkspaceState(atoms=cluster))
    assert "Host SCF: START" in WorkflowPlanner().for_workspace(controller).subtitle

    parameters = InputParameters.create("SCF")
    monkeypatch.setattr(calculation, "select_guided_input_parameters",
                        lambda *_args, **_kwargs: parameters)
    captured = {}
    def start(_controller, _recent, _parent, **kwargs):
        captured.update(kwargs)
        return "run"
    monkeypatch.setattr(calculation, "run_calculation", start)
    assert calculation.configure_and_run_host_scf(
        controller, RecentFiles(tmp_path / "recent.json"), None,
        dataset_default_mode="auto",
    ) == "run"

    request = captured["request_override"]
    assert request.potential is host
    assert request.atoms is host.atoms
    assert not request.restart_scf

    # While host SCF runs, the user edits the cluster. This must not prevent
    # adoption of the new host or overwrite the later edit.
    edited = controller.atoms.copy()
    edited.positions[0, 0] += 0.04
    controller.replace_structure(edited)
    expected_positions = edited.positions.copy()
    new_host = Potential.from_atoms(host.atoms.copy())
    new_host.atoms.sprkkr_scf["SCFSTATUS"] = "CONVERGED"
    monkeypatch.setattr(controller, "adopt_result", lambda _loaded: "record")
    def unexpected_dialog(_parent, title, message):
        pytest.fail(f"{title}: {message}")

    monkeypatch.setattr(calculation.QMessageBox, "warning", unexpected_dialog)
    monkeypatch.setattr(calculation.QMessageBox, "information", unexpected_dialog)
    assert captured["on_result_loaded"](
        SimpleNamespace(result=SimpleNamespace(potential=new_host)), request
    ) == "record"
    assert controller.atoms.embedding_host is new_host
    np.testing.assert_allclose(controller.atoms.positions, expected_positions)
    assert not controller.is_scf_converged()
    assert controller.atoms.sprkkr_scf["SCFSTATUS"] == "START"
    assert controller.atoms.potential.host is new_host

    # The result of an embedded calculation is not a valid replacement host.
    with pytest.raises(TypeError, match="periodic"):
        controller.replace_embedding_host_if_current(new_host, cluster.potential)
    assert controller.atoms.embedding_host is new_host

    # An independently changed host must not be overwritten by the old run.
    third_host = Potential.from_atoms(host.atoms.copy())
    current = controller.atoms.copy()
    current.embedding_host = third_host
    current._potential = None
    controller.replace_structure(current)
    assert not controller.replace_embedding_host_if_current(host, new_host)
    assert controller.atoms.embedding_host is third_host
