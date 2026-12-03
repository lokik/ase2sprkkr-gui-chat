"""The Ase2sprkkr CLI plug-in has the same contract as native commands."""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import subprocess
import sys
from types import ModuleType

import pytest


def test_gui_command_is_discoverable():
    command_package = importlib.import_module("ase2sprkkr_gui.cli")
    names = {entry.name for entry in pkgutil.iter_modules(command_package.__path__)}
    assert "gui" in names

    command = importlib.import_module("ase2sprkkr_gui.cli.gui")
    assert command.help
    assert command.description
    command_parser = argparse.ArgumentParser()
    command.parser(command_parser)
    assert command_parser.parse_args([]) == argparse.Namespace(
        file=None, open_last=False, structure=None, input=None, output=None, job=None
    )


def test_importing_gui_command_does_not_load_qt():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import ase2sprkkr_gui.cli.gui; "
            "assert 'ase2sprkkr_gui.main' not in sys.modules; "
            "assert 'PyQt6' not in sys.modules",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("arguments", "exit_code"),
    [
        ([], 0), ([], 3),
        (["Fe.cif"], 0),
        (["result.out"], 0),
        (["--open-last"], 0),
        (["--structure", "ambiguous.txt"], 0),
        (["--input", "ambiguous.txt"], 0),
        (["--output", "ambiguous.txt"], 0),
        (["--job", "run-17"], 0),
    ],
)
def test_gui_plugin_forwards_startup_options(monkeypatch, arguments, exit_code):
    command = importlib.import_module("ase2sprkkr_gui.cli.gui")
    command_parser = argparse.ArgumentParser()
    command.parser(command_parser)
    calls = []
    fake_main_module = ModuleType("ase2sprkkr_gui.main")
    fake_main_module.main = lambda *, argv: calls.append(argv) or exit_code
    monkeypatch.setitem(sys.modules, "ase2sprkkr_gui.main", fake_main_module)

    with pytest.raises(SystemExit) as exc:
        command.run(command_parser.parse_args(arguments), {})
    assert exc.value.code == exit_code
    assert calls == [arguments]


@pytest.mark.parametrize(
    "arguments",
    [
        ["Fe.cif", "--open-last"],
        ["Fe.cif", "--output", "result.out"],
        ["Fe.cif", "--structure", "other.cif"],
        ["Fe.cif", "--job", "run-17"],
        ["--job", "run-17", "--open-last"],
    ],
)
def test_gui_plugin_rejects_multiple_startup_targets(arguments):
    command = importlib.import_module("ase2sprkkr_gui.cli.gui")
    command_parser = argparse.ArgumentParser()
    command.parser(command_parser)
    if arguments == ["--job", "run-17", "--open-last"]:
        # Explicit options are mutually exclusive at argparse level; a
        # positional FILE conflict is checked by startup_selection instead.
        with pytest.raises(SystemExit) as exc:
            command_parser.parse_args(arguments)
        assert exc.value.code == 2
    else:
        args = command_parser.parse_args(arguments)
        with pytest.raises(ValueError, match="not more than one"):
            command.startup_selection(args)
