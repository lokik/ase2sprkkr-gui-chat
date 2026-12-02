"""Interactive ASE structure shell and workspace publication contracts."""
from __future__ import annotations



import pytest

from ase import Atoms
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog

from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.dialogs.structures import shell
from ase2sprkkr_gui.gui.dialogs.structures import source as source_dialog
from ase2sprkkr_gui.gui.flows import structures
from ase2sprkkr_gui.gui.workflow.model import CreateStructure, CreateStructureKind, WorkflowSection
from ase2sprkkr_gui.gui.workflow.planner import WorkflowPlanner



@pytest.fixture(autouse=True)
def isolated_shell_history(monkeypatch, tmp_path):
    """GUI tests must never touch the user's real Python command history."""
    from ase2sprkkr_gui.gui.application import shell_history

    monkeypatch.setattr(
        shell_history, "default_shell_history_path",
        lambda: tmp_path / "gui_history.json",
    )
    monkeypatch.setattr(
        shell_history, "python_repl_history_path",
        lambda: tmp_path / "python_history",
    )


def _flush():
    # Qonsole runs user commands via a queued connection on the GUI thread.
    for _ in range(10):
        QApplication.instance().processEvents()


def _enter(dialog, source):
    dialog.console.insert_input_text(source)
    QTest.keyClick(dialog.console.edit, Qt.Key.Key_Return)
    _flush()


def test_shell_pastes_and_executes_whole_python_block():
    dialog = shell.StructureShellDialog()
    block = (
        "from ase.build import bulk\n"
        "atoms = bulk('Ni', 'fcc', a=3.52)\n"
        "atoms *= (2, 1, 1)\n"
        "use_structure(atoms)"
    )
    QApplication.instance().clipboard().setText(block)
    QTest.keyClick(
        dialog.console.edit,
        Qt.Key.Key_V,
        Qt.KeyboardModifier.ControlModifier,
    )
    assert dialog.console.input_buffer() == block
    QTest.keyClick(dialog.console.edit, Qt.Key.Key_Return)
    _flush()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.candidate.get_chemical_symbols() == ["Ni", "Ni"]


def test_shell_shift_enter_edits_multiline_before_execution():
    dialog = shell.StructureShellDialog()
    dialog.console.insert_input_text("structure = Atoms('Ni')")
    QTest.keyClick(
        dialog.console.edit,
        Qt.Key.Key_Return,
        Qt.KeyboardModifier.ShiftModifier,
    )
    assert dialog.console.input_buffer() == "structure = Atoms('Ni')\n"
    dialog.console.insert_input_text("use_structure(structure)")
    QTest.keyClick(dialog.console.edit, Qt.Key.Key_Return)
    _flush()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.candidate.get_chemical_symbols() == ["Ni"]
    assert dialog.candidate is dialog.console.interpreter.locals["structure"]
    # Publication retains the selected structure as is.
    dialog.console.interpreter.locals["structure"].set_chemical_symbols(["Cu"])
    assert dialog.candidate.get_chemical_symbols() == ["Cu"]


def test_shell_python_exceptions_keep_dialog_open_and_console_usable():
    dialog = shell.StructureShellDialog()
    assert "use_structure(atoms)" in dialog.console.edit.toPlainText()
    assert "Shift+Enter" in dialog.console.edit.toPlainText()
    assert dialog.console.in_prompt().strip() == ">>>"
    commands = (
        ("", ""),
        ("x = 42", ""),
        ("use('Fe')", "expects an ase.Atoms"),
        ("raise ValueError('bad structure')", "ValueError: bad structure"),
        ("undefined_structure_name", "NameError"),
        ("raise KeyboardInterrupt", "KeyboardInterrupt"),
        ("if True print('invalid')", "SyntaxError"),
    )
    observations = []

    def interact():
        try:
            for statement, expected in commands:
                _enter(dialog, statement)
                observations.append((dialog.isVisible(), dialog.candidate is None,
                                     expected in dialog.console.edit.toPlainText()))
            _enter(dialog, "atoms = bulk('Fe', 'bcc', a=2.87, cubic=True)")
            _enter(dialog, "print(atoms.get_chemical_formula())")
            observations.append((dialog.isVisible(), dialog.candidate is None,
                                 "Fe2" in dialog.console.edit.toPlainText()))
            _enter(dialog, "use(atoms)")
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, interact)
    assert dialog.exec() == QDialog.DialogCode.Accepted
    assert observations == [(True, True, True)] * (len(commands) + 1)
    assert dialog.console.interpreter.locals["x"] == 42
    assert isinstance(dialog.candidate, Atoms)
    assert dialog.candidate.get_chemical_symbols() == ["Fe", "Fe"]


def test_shell_close_exit_quit_and_sys_exit_discard_session():
    for action in ("close", "exit()", "quit()", "import sys; sys.exit()"):
        dialog = shell.StructureShellDialog()
        _enter(dialog, "atoms = Atoms('Fe')")
        if action == "close":
            dialog.reject()
        else:
            _enter(dialog, action)
        assert dialog.candidate is None
        assert dialog.result() == QDialog.DialogCode.Rejected


def test_shell_flow_only_publishes_when_selected(monkeypatch):
    controller = WorkspaceController()
    generation = controller.structure_generation
    monkeypatch.setattr(shell, "select_shell_structure", lambda parent: None)
    assert structures.create_structure_by_shell(controller, None) is None
    assert controller.atoms is None
    assert controller.structure_generation == generation

    atoms = Atoms("Fe", cell=[2.9, 2.9, 2.9], pbc=True)
    monkeypatch.setattr(shell, "select_shell_structure", lambda parent: atoms)
    assert structures.create_structure_by_shell(controller, None) is atoms
    assert controller.atoms is atoms
    assert controller.structure_generation == generation.next()


def test_source_dialog_uses_shell_result_as_detached_candidate(monkeypatch, tmp_path):
    from ase2sprkkr_gui.gui.application.recent_files import RecentFiles

    dialog = source_dialog.StructureSourceDialog(
        recent_files=RecentFiles(tmp_path / "recent.json")
    )
    monkeypatch.setattr(shell, "select_shell_structure", lambda parent: None)
    dialog._create_from_shell()
    assert dialog.candidate() is None
    atoms = Atoms("Ni")
    monkeypatch.setattr(shell, "select_shell_structure", lambda parent: atoms)
    dialog._create_from_shell()
    assert dialog.candidate().atoms is atoms
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_guided_initial_plan_exposes_shell_only_without_structure():
    plan = WorkflowPlanner().initial_plan()
    create = plan.group(WorkflowSection.CREATE)
    assert create is not None
    assert CreateStructure(CreateStructureKind.SHELL) in tuple(
        action.command for action in create.actions
    )
    from ase2sprkkr_gui.gui.application.workspace import WorkspaceState

    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Fe")))
    active = WorkflowPlanner().for_workspace(controller)
    assert all(
        action.command != CreateStructure(CreateStructureKind.SHELL)
        for group in active.groups for action in group.actions
    )


def test_shell_history_is_part_of_console():
    dialog = shell.StructureShellDialog()
    _enter(dialog, "x = 1")
    _enter(dialog, "x = 2")
    QTest.keyClick(dialog.console.edit, Qt.Key.Key_Up)
    assert dialog.console.input_buffer() == "x = 2"
    QTest.keyClick(dialog.console.edit, Qt.Key.Key_Up)
    assert dialog.console.input_buffer() == "x = 1"
    QTest.keyClick(dialog.console.edit, Qt.Key.Key_Down)
    assert dialog.console.input_buffer() == "x = 2"
    dialog.reject()
