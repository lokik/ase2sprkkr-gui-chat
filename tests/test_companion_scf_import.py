"""GUI-only companion integration; SCF matching is tested in ASE2SPRKKR."""
from __future__ import annotations

from types import SimpleNamespace

from PyQt6.QtCore import QThread
from PyQt6.QtWidgets import QApplication, QWidget

from ase2sprkkr_gui.gui.misc.modal_task import _ModalTaskDialog
from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.result_loading import (
    LoadedResult, load_companion_scf_result,
)
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.application import result_loading
from ase2sprkkr_gui.gui.flows import files as file_flows


def _loaded(path, *, task="dos", potential=None):
    return LoadedResult(
        result=SimpleNamespace(
            task_name=task, produces_potential=task == "scf", output_values={}
        ),
        output_path=path, potential_path=potential, atoms=None,
        potential_error=None, directory=str(path.parent),
    )


def test_companion_import_uses_captured_identity_and_one_publication(
    tmp_path, monkeypatch, native_output_result,
):
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dos_path, scf_path = tmp_path / "Fe_DOS.out", tmp_path / "Fe_SCF.out"
    dos_path.touch()
    scf_path.touch()
    potential = tmp_path / "Fe.pot_new"
    events, loaders = [], []
    controller = WorkspaceController()
    history = RecentFiles(tmp_path / "recent.json")

    def read(path, *, cache):
        assert QThread.currentThread() is not app.thread()
        loaders.append(cache)
        events.append("read")
        return LoadedResult(native_output_result(path, "DOS"), path, potential,
                            None, None, str(tmp_path))

    def companion(loaded, *, cache):
        assert QThread.currentThread() is not app.thread()
        assert cache is loaders[-1]
        events.append("companion")
        if not scf_path.exists():
            raise OSError("missing SCF")
        return LoadedResult(native_output_result(scf_path), scf_path, potential,
                            None, None, str(tmp_path))

    def check_publication(result_id):
        assert QThread.currentThread() is app.thread()
        assert any(dialog.isVisible() for dialog in parent.findChildren(_ModalTaskDialog))
        assert controller.result_store.result(result_id).task_name == "dos"
        events.append("publish")

    monkeypatch.setattr(file_flows, "load_result_file", read)
    monkeypatch.setattr(file_flows, "load_companion_scf_result", companion)
    controller.resultViewChanged.connect(check_publication)
    controller.resultSelectionRequested.connect(check_publication)

    def load():
        assert file_flows.load_output(controller, history, dos_path, parent)
        assert events[-3:] == ["read", "companion", "publish"]
        return [record.task_name for record in controller.result_store.results]

    assert load() == ["dos", "scf"]
    assert load() == ["dos", "scf"]  # Exact captured identities deduplicate.
    scf_path.write_text("new SCF using the same potential path")
    assert load() == ["scf", "dos", "scf"]
    scf_path.unlink()
    dos_path.write_text("new DOS without a companion")
    assert load() == ["dos", "scf", "dos", "scf"]
    assert len({id(loader) for loader in loaders}) == 4
    parent.close()


def test_companion_loading_delegates_to_backend_without_rereading_potential(
    tmp_path, monkeypatch,
):
    from dataclasses import replace
    from ase2sprkkr.outputs.task_result import TaskResult

    dos_path = tmp_path / "Fe_DOS.out"
    scf_path = tmp_path / "Fe_SCF.out"
    potential = tmp_path / "Fe.pot_new"
    dos_path.touch()
    scf_path.touch()
    potential.write_text("reusable")
    atoms = object()
    selected = replace(
        _loaded(dos_path, potential=potential), atoms=atoms,
        parsed_potential_version=result_loading.FileVersion.capture(potential),
    )

    scf = TaskResult(None, None, tmp_path, output_file=scf_path, task_name="SCF")
    scf.produces_potential = True
    scf.files.add_file("converged", potential)

    seen = []
    def companion(self, result):
        seen.append(result)
        return scf

    monkeypatch.setattr(result_loading.ResultLoader, "companion_scf", companion)
    cache = result_loading.ResultLoader()
    cache.associate_result(scf)
    parses = []

    def raw_potential(_cls, path, *, atoms, check_file_unchanged, host=None):
        parses.append(path)
        assert atoms is False and check_file_unchanged
        return SimpleNamespace(atoms=selected.atoms)

    monkeypatch.setattr(
        result_loading.Potential, "from_file", classmethod(raw_potential)
    )
    # An earlier result loaded this same POTFIL into the batch cache.
    assert cache.potential(potential).atoms is atoms

    companion_loaded = load_companion_scf_result(selected, cache=cache)
    assert companion_loaded is not None
    assert companion_loaded.output_path == scf_path.resolve()
    assert companion_loaded.atoms is atoms
    assert len(parses) == 1
    assert seen == [selected.result]
