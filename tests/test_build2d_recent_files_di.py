import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ase2sprkkr_gui-test-matplotlib")

import pytest
from ase import Atoms
from PyQt6.QtWidgets import QApplication, QDialog

from ase2sprkkr_gui.gui.dialogs.structures import build_2d as build_2d_module
from ase2sprkkr_gui.main import GuiApplication


@pytest.mark.parametrize("surface_mode", [False, True])
def test_workflow_threads_recent_files_to_build2d_dialog(tmp_path, monkeypatch, surface_mode):
    _application = QApplication.instance() or QApplication([])
    gui = GuiApplication(recent_files_path=tmp_path / "recent.json")
    workflow = gui.create_workflow_window()
    workflow.controller.replace_structure(
        Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True)
    )
    original = workflow.controller.atoms
    generation = workflow.controller.structure_generation
    captured = []

    class FakeDialog:
        def __init__(self, atoms, parent=None, *, recent_files, surface_mode=False):
            captured.append((atoms, parent, recent_files, surface_mode))

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(build_2d_module, "Build2DStructureDialog", FakeDialog)
    workflow._build_2d(surface_mode=surface_mode)
    assert captured == [(original, workflow, workflow.recent_history, surface_mode)]
    assert workflow.controller.atoms is original
    assert workflow.controller.structure_generation == generation
    workflow.close()
