"""GUI-only companion integration; SCF matching is tested in ASE2SPRKKR."""
from __future__ import annotations

from PyQt6.QtCore import QThread
from PyQt6.QtWidgets import QApplication, QWidget

from ase2sprkkr_gui.gui.misc.modal_task import _ModalTaskDialog
from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.result_loading import (
    LoadedResult,
)
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.flows import files as file_flows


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
        return LoadedResult(native_output_result(path, "DOS"), potential, None, None)

    def companion(loaded, *, cache):
        assert QThread.currentThread() is not app.thread()
        assert cache is loaders[-1]
        events.append("companion")
        if not scf_path.exists():
            raise OSError("missing SCF")
        return LoadedResult(native_output_result(scf_path), potential, None, None)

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
