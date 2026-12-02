"""ASE viewer readiness is delivered by an isolated child, never a Tk thread."""
from __future__ import annotations

from io import BytesIO
import pickle
from threading import Event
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


def test_launch_uses_stdin_and_waits_for_child_mapping(monkeypatch):
    started = Event()

    class FakePopen:
        def __init__(self, argv, *, stdin, stdout):
            assert argv[1:] == ["-m", ase_gui.__name__, "--child"]
            assert stdin is ase_gui.subprocess.PIPE
            assert stdout is ase_gui.subprocess.PIPE
            self.stdin = CapturedStdin()
            self.stdout = BytesIO((ase_gui._READY + "\n").encode())
            self.waited = Event()
            started.set()

        def wait(self):
            self.waited.set()
            return 0

    instances = []
    def create_process(*args, **kwargs):
        process = FakePopen(*args, **kwargs)
        instances.append(process)
        return process

    monkeypatch.setattr(ase_gui.subprocess, "Popen", create_process)
    ase_gui.launch_ase_gui(Atoms("Fe"))
    assert started.is_set()
    assert len(instances) == 1
    assert isinstance(pickle.loads(instances[0].stdin.payload), Atoms)
    assert pickle.loads(instances[0].stdin.payload).get_chemical_symbols() == ["Fe"]


@pytest.mark.parametrize("startup_error", [False, True])
def test_launch_reports_startup_error_or_child_crash(monkeypatch, startup_error):
    class FakePopen:
        def __init__(self, *args, **kwargs):
            self.stdin = CapturedStdin()
            message = ase_gui._ERROR + "TclError: no display\n" if startup_error else ""
            self.stdout = BytesIO(message.encode())

        def wait(self):
            return 1 if startup_error else -11

    monkeypatch.setattr(ase_gui.subprocess, "Popen", FakePopen)
    with pytest.raises(RuntimeError, match="TclError: no display" if startup_error else "exit status -11"):
        ase_gui.launch_ase_gui(Atoms("Fe"))


