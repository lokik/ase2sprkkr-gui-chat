"""ASE viewer readiness is delivered by an isolated child, never a Tk thread."""
from __future__ import annotations

from io import BytesIO
import pickle
from types import SimpleNamespace

import pytest
from ase import Atoms

from ase2sprkkr_gui.gui.viewers import ase_gui


class FakeWindow:
    def __init__(self, *, mapped=False):
        self.mapped = mapped
        self.callback = None

    def bind(self, name, callback, *, add):
        assert name == "<Map>" and add == "+"
        self.callback = callback

    def winfo_ismapped(self):
        return self.mapped

    def emit_map(self, widget):
        self.callback(SimpleNamespace(widget=widget))


def test_top_level_mapping_reports_ready_once():
    window = FakeWindow()
    notifications = []
    ase_gui._notify_when_mapped(window, lambda: notifications.append(True))
    window.emit_map(object())
    assert notifications == []
    window.emit_map(window)
    window.emit_map(window)
    assert notifications == [True]
    notifications.clear()
    ase_gui._notify_when_mapped(FakeWindow(mapped=True), lambda: notifications.append(True))
    assert notifications == [True]


class CapturedStdin(BytesIO):
    def close(self):
        self.payload = self.getvalue()
        super().close()


@pytest.mark.parametrize("outcome", ["ready", "startup_error", "crash"])
def test_launch_uses_stdin_and_reports_child_readiness(monkeypatch, outcome):
    instances = []
    class FakePopen:
        def __init__(self, argv, *, stdin, stdout):
            assert argv[1:] == ["-m", ase_gui.__name__, "--child"]
            assert stdin is stdout is ase_gui.subprocess.PIPE
            self.stdin = CapturedStdin()
            message = {
                "ready": ase_gui._READY + "\n",
                "startup_error": ase_gui._ERROR + "TclError: no display\n",
                "crash": "",
            }[outcome]
            self.stdout = BytesIO(message.encode())
            instances.append(self)

        def wait(self):
            return {"ready": 0, "startup_error": 1, "crash": -11}[outcome]

    monkeypatch.setattr(ase_gui.subprocess, "Popen", FakePopen)
    if outcome == "ready":
        ase_gui.launch_ase_gui(Atoms("Fe"))
        instance, = instances
        atoms = pickle.loads(instance.stdin.payload)
        assert isinstance(atoms, Atoms)
        assert atoms.get_chemical_symbols() == ["Fe"]
    else:
        message = "TclError: no display" if outcome == "startup_error" else "exit status -11"
        with pytest.raises(RuntimeError, match=message):
            ase_gui.launch_ase_gui(Atoms("Fe"))
