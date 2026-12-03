"""Visualization progress shows until ASE subprocess signals window readiness."""
from __future__ import annotations

import pytest
from threading import Event, get_ident
from types import SimpleNamespace


from ase import Atoms
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from ase2sprkkr_gui.gui.flows import visualization
from ase2sprkkr_gui.gui.misc.modal_task import _ModalTaskDialog


def _application() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("viewer", ["ase", "ngl", "vmd"])
def test_visualization_uses_configured_viewer_and_detached_snapshot(monkeypatch, viewer):
    _application()
    parent = QWidget()
    class SpecializedAtoms(Atoms):
        pass
    atoms = SpecializedAtoms("Fe", positions=[(1, 2, 3)], cell=(4, 5, 6), pbc=(True, False, True))
    atoms.info["non_viewer_state"] = lambda: None
    controller = SimpleNamespace(atoms=atoms)
    settings = SimpleNamespace(viewer=viewer)
    ready = Event()
    calls = []
    dialog_visible = []

    def launch(snapshot):
        calls.append((get_ident(), snapshot))
        assert ready.wait(timeout=3)

    def inspect_dialog():
        dialog_visible.append(any(
            dialog.isVisible() for dialog in parent.findChildren(_ModalTaskDialog)
        ))
        ready.set()

    monkeypatch.setattr(visualization, "viewer_unavailability",
                        lambda name: "Executable 'vmd' was not found on PATH." if name == "vmd" else None)
    def view(snapshot, *, viewer):
        assert viewer in ("ngl", "vmd")
        calls.append((get_ident(), snapshot))
        if viewer == "vmd":
            raise OSError("Cannot launch requested viewer")

    monkeypatch.setattr(visualization, "launch_ase_gui", launch)
    monkeypatch.setattr("ase.visualize.view", view)
    messages, critical = [], []
    if viewer == "vmd":
        monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.StandardButton.No)
        assert not visualization.visualize_structure(controller, settings, parent)
        assert not calls
        monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, msg, *_:
                            messages.append(msg) or QMessageBox.StandardButton.Yes)
    if viewer != "ngl":
        QTimer.singleShot(0, inspect_dialog)
    try:
        assert visualization.visualize_structure(controller, settings, parent)
        assert dialog_visible == ([True] if viewer != "ngl" else [])
        assert len(calls) == 1
        thread_id, snapshot = calls[0]
        if viewer != "ngl":
            assert thread_id != get_ident()
        assert type(snapshot) is Atoms
        assert snapshot is not atoms
        assert snapshot.get_chemical_symbols() == atoms.get_chemical_symbols()
        assert (snapshot.positions == atoms.positions).all()
        assert (snapshot.cell.array == atoms.cell.array).all()
        assert (snapshot.pbc == atoms.pbc).all()
        assert snapshot.info == {}
        assert all(not dialog.isVisible()
                   for dialog in parent.findChildren(_ModalTaskDialog))
        if viewer == "vmd":
            assert all(word in messages[0] for word in ("vmd", "Settings", "PATH"))
            monkeypatch.setattr(visualization, "viewer_unavailability", lambda name: None)
            assert visualization.visualize_structure(controller, settings, parent)
            assert len(calls) == 3 and calls[-2][1] is calls[-1][1]
            assert "OSError: Cannot launch requested viewer" in messages[-1]
            def fail(_atoms):
                raise RuntimeError("Cannot open display")
            monkeypatch.setattr(visualization, "launch_ase_gui", fail)
            monkeypatch.setattr(QMessageBox, "critical", lambda _p, _t, msg: critical.append(msg))
            assert not visualization.visualize_structure(controller, settings, parent)
            settings.viewer = "ase"
            assert not visualization.visualize_structure(controller, settings, parent)
            assert len(critical) == 2 and all("Cannot open display" in msg for msg in critical)
    finally:
        ready.set()
        parent.close()


