"""Reuse a native POTFIL by identity, not by re-serializing Atoms."""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from ase import Atoms
from ase2sprkkr import InputParameters
from kkrunner.backends.contracts import SubmissionNotStarted

from ase2sprkkr_gui.gui.application.execution_cancellation import RunCancellation
from ase2sprkkr_gui.gui.application.result_loading import PotentialVersionChanged
from ase2sprkkr_gui.gui.application.sprkkr_execution import SprkkrExecution
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.flows.calculation import _one_off_task_request


def _file_backed_workspace(tmp_path):
    source = tmp_path / "Fe2.pot_new"
    source.write_bytes(b"opaque native POTFIL bytes that must remain untouched\n")
    atoms = Atoms("Fe2", positions=[(0, 0, 0), (1.5, 0, 0)], cell=(3, 3, 3), pbc=True)
    parameters = InputParameters.create("SPLEED")
    parameters.CONTROL.DATASET = "Fe2"
    controller = WorkspaceController(
        WorkspaceState(
            atoms=atoms,
            potential_path=str(source),
            input_parameters=parameters,
            directory=str(tmp_path),
        )
    )
    assert controller.mark_structure_saved(controller.structure_generation)
    return source, controller


def _execution(request):
    return SprkkrExecution(request, RunCancellation())


def test_native_input_references_original_bytes_without_generating_fe2_pot(tmp_path):
    source, controller = _file_backed_workspace(tmp_path)
    parameters = InputParameters.create("DOS")
    parameters.CONTROL.DATASET = "Fe2"
    expert = controller.create_calculation_request()
    request = _one_off_task_request(controller, parameters,
                                    expected_structure_generation=controller.structure_generation, parent=None)
    assert request.source_versions == expert.source_versions
    assert request.input_parameters is parameters
    assert parameters.CONTROL.POTFIL() == str(source)
    assert controller.input_parameters.CONTROL.POTFIL() != str(source)
    execution = _execution(request)
    assert execution._input_source("Fe2.pot") == {"potential": False, "atoms": request.atoms}
    content, mtime = source.read_bytes(), source.stat().st_mtime_ns

    _written, input_name, potential_name, _output_name = execution.prepare_files()
    assert Path(potential_name) == source
    parsed_input = InputParameters.from_file(input_name)
    assert parsed_input.CONTROL.POTFIL() == source.name
    assert source.read_bytes() == content
    assert source.stat().st_mtime_ns == mtime
    assert not (tmp_path / "Fe2.pot").exists()


@pytest.mark.parametrize("edit", [False, True])
def test_restart_or_edit_invalidates_direct_file_reuse(tmp_path, edit):
    _source, controller = _file_backed_workspace(tmp_path)
    assert controller.create_calculation_request().source_versions
    if edit:
        def change_geometry(atoms):
            atoms.positions[0, 0] += 0.2
            return atoms
        controller.apply_structure_edit(
            change_geometry, expected_structure_generation=controller.structure_generation
        )
    else:
        controller.use_for_new_calculation()
    assert controller.restarted
    request = controller.create_calculation_request()
    assert request.restart_scf
    assert not request.source_versions
    assert _execution(request)._input_source("Fe2.pot") == {
        "atoms": request.atoms, "potential_file": "Fe2.pot"
    }


def test_staged_manifest_must_match_original_potential_version(tmp_path):
    source, controller = _file_backed_workspace(tmp_path)
    request = controller.create_calculation_request()
    (path, version), = request.source_versions
    assert path == source
    execution = _execution(request)
    from kkrunner.files import FileEntry, FileManifest
    good_manifest = FileManifest(input_declarations=None, input_members=(FileEntry(source, version=version),))
    execution._validate_file_input(good_manifest)

    missing_manifest = FileManifest(input_declarations=None)
    with pytest.raises(SubmissionNotStarted, match="does not match"):
        execution._validate_file_input(missing_manifest)

    # Even a correctly staged manifest cannot authorize bytes changed afterwards.
    source.write_bytes(b"replaced potential after staging\n")
    with pytest.raises(PotentialVersionChanged, match="Source potential changed"):
        execution.prepare_files()
    with pytest.raises(SubmissionNotStarted, match="does not match"):
        execution._validate_file_input(good_manifest)


@pytest.mark.parametrize("override", [{"potential": "other.pot"}, {"restart_scf": True}])
def test_request_cannot_combine_reused_files_and_replacement(tmp_path, override):
    _source, controller = _file_backed_workspace(tmp_path)
    with pytest.raises(ValueError, match="Reused potential files"):
        replace(controller.create_calculation_request(), **override)
