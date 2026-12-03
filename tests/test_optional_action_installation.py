"""User confirmation is required before any optional package installation."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.dialogs import object_view
from ase2sprkkr_gui.gui.dialogs.structures import element_selector


@pytest.mark.parametrize("module, expected", [
    ("scipy", ["plot", "install:plot", "plot"]),
    ("internal_broken", ["plot"]),
])
def test_plot_installs_only_for_recognized_missing_module(monkeypatch, module, expected):
    app = QApplication.instance() or QApplication([])
    calls, errors = [], []

    class Plottable:
        def plot(self):
            calls.append("plot")
            if calls == ["plot"]:
                raise ModuleNotFoundError(f"No module named {module!r}", name=module)

    monkeypatch.setattr(object_view, "install_extra",
                        lambda extra, parent: calls.append("install:" + extra) or True)
    monkeypatch.setattr(object_view.QMessageBox, "critical",
                        lambda *args, **kwargs: errors.append(args))
    object_view.execute_value_action(Plottable(), "plot", None)
    assert calls == expected
    assert bool(errors) == (module == "internal_broken")


@pytest.mark.parametrize("outcome", ["success", "retry", "cancel"])
def test_nexus_export_uses_selected_destination_without_reopening_dialog(monkeypatch, tmp_path, outcome):
    app = QApplication.instance() or QApplication([])
    destination = str(tmp_path / "chosen.nxs")
    selections, calls, installations, errors = [], [], [], []

    class Spectrum:
        def path(self):
            return str(tmp_path / "spectrum.spc")

        def export_nexus(self, selected):
            calls.append(selected)
            if outcome == "retry" and len(calls) == 1:
                raise ModuleNotFoundError("No module named 'h5py'", name="h5py")

    monkeypatch.setattr(
        object_view.QFileDialog, "getSaveFileName",
        lambda *args: (selections.append(args) or ("" if outcome == "cancel" else destination), ""),
    )
    monkeypatch.setattr(object_view, "install_extra",
                        lambda extra, parent: installations.append(extra) or True)
    monkeypatch.setattr(object_view.QMessageBox, "critical",
                        lambda *args, **kwargs: errors.append(args))
    object_view.execute_value_action(Spectrum(), "export_nexus", None)
    assert selections == [(None, "Export Spectrum to NeXus", str(tmp_path / "spectrum.nxs"),
                           "NeXus files (*.nxs);;All files (*)")]
    assert calls == [destination] * {"cancel": 0, "success": 1, "retry": 2}[outcome]
    assert installations == (["nexus"] if outcome == "retry" else [])
    assert not errors


def test_element_information_uses_shared_core_provider(monkeypatch):
    from ase2sprkkr.physics import atomic_data

    seen = []
    monkeypatch.setattr(element_selector, "missing_modules", lambda extra: ())
    monkeypatch.setattr(
        atomic_data, "mendeleev_element",
        lambda z: seen.append(z) or SimpleNamespace(
            name="Nickel", symbol="Ni", atomic_weight=58.69,
        ),
        raising=False,
    )
    info = element_selector._load_element_info(28)
    assert seen == [28]
    assert info["name"] == "Nickel"
    assert info["atomic_weight"] == 58.69


def test_element_info_requires_no_mendeleev(monkeypatch):
    monkeypatch.setattr(element_selector, "missing_modules", lambda extra: ("mendeleev",))
    assert element_selector._load_element_info(28) is None
