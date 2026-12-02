"""Freshly parsed potentials can be adopted without a second disk parse."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from ase import Atoms
from ase2sprkkr.outputs import TaskResult

from ase2sprkkr_gui.gui.application import result_loading
from kkrunner.files import FileVersion
from ase2sprkkr_gui.gui.application.result_loading import PotentialVersionChanged
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController


def _fresh_import(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot"
    potential.write_text("test potential", encoding="utf-8")
    parsed_atoms = Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True)
    reads = []

    def read(path, *, embedding_host=None, check_file_unchanged=True):
        reads.append(path)
        return parsed_atoms

    monkeypatch.setattr(result_loading, "load_potential_atoms", read)
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    result.files.add_file("potential", potential)
    # The result property may have been cached before the source was replaced.
    result.__dict__["potential"] = SimpleNamespace(atoms=Atoms("Cu"))
    monkeypatch.setattr(result_loading.ResultLoader, "potential",
                        lambda self, path, **kwargs: SimpleNamespace(atoms=read(Path(path))))
    result_loading.ResultLoader().associate_result(result)
    loaded = result_loading.load_result(result, fallback_directory=tmp_path)
    controller = WorkspaceController()
    record = controller.adopt_external_result(loaded).record
    assert record is not None
    return controller, record, loaded, potential, reads


def test_import_reuses_only_verified_current_atoms(tmp_path, monkeypatch):
    controller, record, loaded, potential, reads = _fresh_import(tmp_path, monkeypatch)
    state = controller.result_store.state_for_result(record)
    assert loaded.parsed_potential_version == state.potential_version
    assert loaded.atoms.get_chemical_formula() == "Fe"

    approved = (potential.resolve(), state.potential_version)
    controller.use_result_state(record.id, expected_potential=approved, reusable_loaded=loaded)
    assert controller.atoms is loaded.atoms
    assert reads == [potential.resolve()]

    controller.replace_structure(None)
    controller.use_result_state(record.id, reusable_loaded=replace(loaded, parsed_potential_version=None))
    assert reads == [potential.resolve(), potential.resolve()]

    controller.replace_structure(None)
    potential.write_text("changed potential with different size")
    with pytest.raises(PotentialVersionChanged, match="changed"):
        controller.use_result_state(record.id, reusable_loaded=loaded)
    assert controller.atoms is None
    assert len(reads) == 2


def test_host_dependency_checked_on_reuse(tmp_path, monkeypatch):
    controller, record, loaded, potential, reads = _fresh_import(tmp_path, monkeypatch)
    host = tmp_path / "host.pot"
    host.write_text("original host", encoding="utf-8")
    host_version = FileVersion.capture(host)
    loaded = replace(loaded, source_dependencies=((host, host_version),))
    # A new import records both the parsed potential and the host dependency.
    new_controller = WorkspaceController()
    new_record = new_controller.adopt_external_result(loaded).record
    host.write_text("overwritten host with new content", encoding="utf-8")
    with pytest.raises(PotentialVersionChanged, match="changed"):
        new_controller.use_result_state(new_record.id, reusable_loaded=loaded)
    assert new_controller.atoms is None
