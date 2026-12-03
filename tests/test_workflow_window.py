

import pytest
from ase import Atoms
from types import SimpleNamespace
from PyQt6.QtCore import Qt, QPoint, QRect
from PyQt6.QtWidgets import QApplication, QAbstractButton, QLabel, QMessageBox, QToolButton, QWidget


from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.dialogs import workflow_window as workflow_module
from ase2sprkkr_gui.gui.workflow.model import (
    Build2D,
    Build2DKind,
    BuildEmbedding,
    ExplainEmbedding,
    ContinueRecent,
    CreateStructure,
    CreateStructureKind,
    EditStructure,
    Load,
    LoadKind,
    LoadHostPotential,
    AttachHostPotential,
    CreateHostPotential,
    RunTask,
    ReconvergeScf,
    CustomTask,
    SaveStructure,
    StartOver,
    UpdateEmptySpheres,
    UseForNewCalculation,
    VisualizeStructure,
)
from ase2sprkkr_gui.main import GuiApplication


def _workflow(tmp_path, *, workspace=None):
    gui = GuiApplication(
        workspace=workspace,
        recent_files_path=tmp_path / "recent.json",
        settings_path=tmp_path / "settings.json",
    )
    return gui, gui.create_workflow_window()


def _commands(window):
    return tuple(
        action.command
        for group in window.workflow_plan.groups
        for action in group.actions
    )



@pytest.mark.parametrize("button, flow", [
    ("load_result_button", "choose_and_load_output"),
    ("import_directory_button", "choose_and_load_output_directory"),
])
def test_results_import_buttons_dispatch_existing_flows(tmp_path, monkeypatch, button, flow):
    gui, guided = _workflow(tmp_path)
    imports = []
    monkeypatch.setattr(workflow_module.file_flows, flow,
                        lambda controller, history, parent: imports.append((controller, history, parent)))
    control = getattr(guided.result_actions_widget, button)
    assert control.isEnabled()
    control.click()
    assert imports == [(gui.controller, gui.recent_files, guided)]
    guided.close()


def test_action_columns_classify_embedded_and_restart_workflows():
    from ase2sprkkr_gui.gui.widgets.workflow_actions import _action_column
    from ase2sprkkr_gui.gui.workflow.model import (
        ActionIcon, AvailableAction, ConvergeHostScf,
    )

    def column(command):
        return _action_column(
            AvailableAction(command, "test", "", "neutral", ActionIcon.OPEN)
        )

    assert column(RunTask("dos")) == "calculate"
    assert column(ReconvergeScf()) == "calculate"
    assert column(UpdateEmptySpheres()) == "calculate"
    assert column(ConvergeHostScf()) == "calculate"
    assert column(ConvergeHostScf(restart_scf=True)) == "calculate"
    assert column(UseForNewCalculation()) == "calculate"
    assert column(EditStructure()) == "structure"
    assert column(Load(LoadKind.STRUCTURE)) == "structure"
    assert column(CreateStructure(CreateStructureKind.THREE_D)) == "structure"
    assert column(LoadHostPotential()) == "structure"
    assert column(AttachHostPotential()) == "structure"
    assert column(CreateHostPotential()) == "structure"
    assert column(BuildEmbedding()) == "structure"
    assert column(StartOver()) == "structure"
    assert column(CustomTask()) == "calculate"


def test_structure_and_calculation_columns_track_workspace_state(tmp_path):
    application = QApplication.instance() or QApplication([])
    _gui, window = _workflow(tmp_path)
    window.show()
    application.processEvents()
    inspector = window._structure_overview
    assert inspector.isHidden()

    def names(widget):
        return {
            button.accessibleName()
            for button in widget.findChildren(QAbstractButton)
        }

    assert window._structure_title.text() == "Start with..."
    assert CreateStructure(CreateStructureKind.THREE_D) in _commands(window)
    assert window._subtitle.isHidden()
    assert window.findChild(QLabel, "workflowCalculateTitle").text() == "Calculate"
    assert "Create a 3D Structure" in names(window._structure_actions)
    assert "Load a Structure" in names(window._structure_actions)
    assert not window._actions.has_actions
    assert window._calculate_notice.text() == (
        "First, create a structure or load an existing structure or potential."
    )
    assert window._custom_button.text() == "Custom Input File"
    assert not window._repeat_button.isEnabled()

    window.controller.replace_structure(
        Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True)
    )
    application.processEvents()

    assert window._structure_title.text() == "Structure"
    assert RunTask("scf") in _commands(window)
    assert CreateStructure(CreateStructureKind.THREE_D) not in _commands(window)
    assert not inspector.isHidden()
    assert "Type: Bulk (3D)" in inspector.details.text()
    assert "Elements: Fe" in inspector.details.text()
    assert "Periodicity: x, y, z (3D)" in inspector.details.text()
    assert "Cell (Å)" in inspector.details.text()
    assert inspector._view_selector.isHidden()
    assert inspector.preview.isVisible()
    assert not window._subtitle.isVisible()
    assert "Edit Structure" in names(window._structure_actions)
    assert "Save Structure" in names(window._structure_actions)
    assert window._actions.has_actions
    assert window._custom_button.text() == "Custom Calculation"
    assert "Visualize Structure" not in names(window._structure_actions)
    assert "Start Over" not in names(window._structure_actions)
    assert "Edit Structure" not in names(window._actions)
    assert "Visualize Structure" not in names(window._actions)
    assert all("SCF" not in name for name in names(window._structure_actions))

    from ase2sprkkr import InputParameters, SPRKKRAtoms
    import numpy as np

    alloy = Atoms("FeFeNi", cell=(3., 3., 3.), pbc=True)
    alloy.set_array("spacegroup_kinds", np.array([0, 0, 1], dtype=int))
    alloy.info["occupancy"] = {"0": {"Fe": .5, "Co": .5}, "1": {"Ni": 1.}}
    window.controller.replace_structure(alloy)
    assert "occupancy" not in alloy.arrays
    assert "Composition: (Fe|Co)2Ni" in inspector.details.text()
    assert window.workflow_plan.subtitle.startswith("Current structure: (Fe|Co)2Ni  •  ")

    for status in ("CONVERGED", "START"):
        atoms = SPRKKRAtoms.promote_ase_atoms(Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True), symmetry=False)
        atoms._potential = SimpleNamespace(
            SCF_INFO=SimpleNamespace(SCFSTATUS=lambda status=status: status),
            is_scf_converged=lambda _atoms, status=status: status == "CONVERGED",
        )
        window.controller.replace_structure(atoms)
        assert ("SCF status: CONVERGED" in inspector.details.text()) == (status == "CONVERGED")
    window.controller.replace_input_parameters(InputParameters.create("scf"))
    window.controller.change_directory(str(tmp_path))
    window.controller.reset()
    application.processEvents()
    assert window.controller.atoms is None
    assert window.controller.input_parameters is None
    assert window.controller.directory is None
    assert window.controller.potential_path is None
    assert window.controller.result is None
    assert inspector.details.text() == ""
    assert window._structure_title.text() == "Start with..."
    assert CreateStructure(CreateStructureKind.THREE_D) in _commands(window)
    assert not window._actions.has_actions
    assert window._custom_button.text() == "Custom Input File"
    assert inspector.isHidden()
    assert window._subtitle.isHidden()
    assert Load(LoadKind.STRUCTURE) in _commands(window)
    window.close()


def test_recent_potential_load_rebuilds_workflow_once(tmp_path, monkeypatch):
    """Changing a recent position must not rebuild the loaded structure twice."""
    gui, window = _workflow(tmp_path)
    old_path = tmp_path / "old.pot"
    other_path = tmp_path / "other.pot"
    old_path.touch()
    other_path.touch()
    gui.recent_files.remember("structure", old_path)
    gui.recent_files.remember("structure", other_path)

    atoms = Atoms("Fe", cell=(3, 3, 3), pbc=True)
    monkeypatch.setattr(
        workflow_module.file_flows.Potential, "is_cluster_file",
        staticmethod(lambda _path: False),
    )

    def load_candidate(_path, _parent, *, reader, on_loaded):
        candidate = SimpleNamespace(atoms=atoms)
        on_loaded(candidate)
        return candidate

    monkeypatch.setattr(
        workflow_module.file_flows, "load_structure_candidate", load_candidate,
    )

    rendered = []
    for widget in (window._structure_actions, window._actions):
        original = widget.set_plan

        def count(plan, *, original=original):
            rendered.append(plan)
            original(plan)

        monkeypatch.setattr(widget, "set_plan", count)

    window._continue_recent("structure", str(old_path))
    assert gui.controller.atoms is atoms
    assert gui.recent_files.paths("structure")[0] == str(old_path)
    assert len(rendered) == 2  # One refresh, two action columns.
    gui.controller.resultViewChanged.emit(None)
    assert len(rendered) == 2

    rendered.clear()
    path = tmp_path / "without-host.clu.pot"
    gui.controller.load_unresolved_cluster(object(), path)
    assert len(rendered) == 2
    assert gui.controller.unresolved_cluster_path == path.resolve()
    gui.recent_files.remember("structure", path)
    assert len(rendered) == 2
    window.close()



def test_python_bulk_keeps_embedding_action_reachable_in_small_window(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QPushButton, QScrollArea

    from ase2sprkkr_gui.gui.application.shell_history import PythonReplHistory, ShellHistory
    from ase2sprkkr_gui.gui.dialogs.structures import shell

    application = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        QMessageBox, "question", lambda *_args, **_kwargs: QMessageBox.StandardButton.Discard
    )
    _gui, window = _workflow(tmp_path)

    def select_from_python(parent, **kwargs):
        dialog = shell.StructureShellDialog(
            parent, **kwargs,
            history=ShellHistory(tmp_path / "shell.json"),
            python_history=PythonReplHistory(tmp_path / "python_history"),
        )
        dialog.show()
        dialog.console.process_input("use(bulk('Fe', 'bcc', a=2.87, cubic=True))")
        # Qonsole evaluates on a queued GUI connection. Dispatch pending
        # events without entering an unbounded modal loop on failure.
        for _ in range(10):
            application.processEvents()
            if dialog.result() == dialog.DialogCode.Accepted:
                break
        assert dialog.result() == dialog.DialogCode.Accepted
        return dialog.candidate

    monkeypatch.setattr(shell, "select_shell_structure", select_from_python)
    try:
        window.show()
        window.execute_workflow_command(CreateStructure(CreateStructureKind.SHELL))
        application.processEvents()
        assert window.controller.structure_kind() == "3d"
        assert BuildEmbedding() in _commands(window)

        window.resize(1120, 600)
        application.processEvents()
        assert window.height() == 600
        scroll = window.findChild(QScrollArea, "workflowStructureActionsScrollArea")
        assert scroll is not None
        buttons = window._structure_actions.findChildren(QPushButton)
        embedding = next(b for b in buttons if b.accessibleName() == "Build Embedded Cluster")
        assert scroll.verticalScrollBar().maximum() > 0
        scroll.ensureWidgetVisible(embedding, 0, 0)
        application.processEvents()
        top_left = embedding.mapTo(scroll.viewport(), embedding.rect().topLeft())
        assert scroll.viewport().rect().contains(top_left)
        assert scroll.viewport().rect().contains(
            embedding.mapTo(scroll.viewport(), embedding.rect().bottomRight())
        )
        # Scrolling must preserve complete cards and their spacing inside a group.
        siblings = embedding.parentWidget().findChildren(QPushButton)
        for above, below in zip(siblings, siblings[1:]):
            assert above.geometry().bottom() < below.geometry().top()
    finally:
        window.close()


def test_typed_commands_are_dispatched_without_title_interpretation(tmp_path, monkeypatch):
    _gui, window = _workflow(tmp_path)
    cases = (
        (RunTask("scf"), window, "_prepare_task", ("scf",), {}),
        (UpdateEmptySpheres(), window, "_update_empty_spheres", (), {}),
        (CreateStructure(CreateStructureKind.THREE_D), window, "_create_3d", (), {}),
        (CreateStructure(CreateStructureKind.PROTOTYPE), window, "_create_from_database", (), {}),
        (CreateStructure(CreateStructureKind.SHELL), window, "_create_shell", (), {}),
        (CreateStructure(CreateStructureKind.SURFACE), window, "_create_surface", (), {}),
        (CreateStructure(CreateStructureKind.TWO_D), window, "_create_transition", (), {}),
        (Build2D(Build2DKind.SURFACE), window, "_build_2d", (), {"surface_mode": True}),
        (Build2D(Build2DKind.STRUCTURE), window, "_build_2d", (), {"surface_mode": False}),
        (BuildEmbedding(), workflow_module.structure_flows, "build_embedding_structure", None, None),
        (Load(LoadKind.ONLINE_STRUCTURE), window, "_download_structure", (), {}),
        (Load(LoadKind.STRUCTURE), window, "_load_structure", (), {}),
        (Load(LoadKind.OUTPUT), window, "_load_output", (), {}),
        (ContinueRecent("output", "/tmp/result.out"), window, "_continue_recent", ("output", "/tmp/result.out"), {}),
        (VisualizeStructure(), window, "_visualize_structure", (), {}),
        (EditStructure(), workflow_module.structure_flows, "edit_structure", None, None),
        (SaveStructure(), window, "_save_structure", (), {}),
        (LoadHostPotential(), workflow_module.file_flows, "load_host_potential", None, None),
        (AttachHostPotential(), workflow_module.file_flows, "attach_host_potential", None, None),
        (CreateHostPotential(), workflow_module.file_flows, "create_host_potential", None, None),
        (UseForNewCalculation(), window, "_use_for_new_calculation", (), {}),
        (StartOver(), window, "_start_over", (), {}),
    )
    from unittest.mock import Mock
    mocks = {}
    for command, owner, method, args, kwargs in cases:
        key = (owner, method)
        if key not in mocks:
            mocks[key] = Mock(return_value=None)
            monkeypatch.setattr(owner, method, mocks[key])
    for command, owner, method, args, kwargs in cases:
        key = (owner, method)
        for mock in mocks.values():
            mock.reset_mock()
        window.execute_workflow_command(command)
        called = mocks[key]
        if args is None:
            called.assert_called_once()
        else:
            called.assert_called_once_with(*args, **kwargs)
        assert sum(mock.call_count for mock in mocks.values()) == 1
    window.close()


@pytest.mark.parametrize("outcome", [
    "cancel-create", "layer", "keep-bulk", "discard-bulk", "existing-surface", "existing-interface",
])
def test_create_2d_workflow_publishes_only_accepted_structure(tmp_path, monkeypatch, outcome):
    from PyQt6.QtWidgets import QDialog
    from ase2sprkkr_gui.gui.dialogs.structures import build_2d as build_2d_module
    from ase2sprkkr_gui.gui.flows.structure_candidates import StructureCandidate

    _gui, window = _workflow(tmp_path)
    existing = outcome.startswith("existing-")
    surface = outcome in ("cancel-create", "layer", "existing-surface")
    if outcome != "layer":
        window.controller.replace_structure(Atoms("Cu", cell=(2.8, 2.8, 2.8), pbc=True))
    original = window.controller.atoms
    generation = window.controller.structure_generation
    bulk = Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True)
    layer = Atoms("Ni", cell=(3, 3, 9), pbc=(True, True, False))
    calls, prompts = [], []
    flows = workflow_module.structure_flows
    monkeypatch.setattr(flows, "create_structure_candidate", lambda *a, **kw:
                        None if outcome == "cancel-create" else StructureCandidate(bulk))

    class FakeDialog:
        def __init__(self, atoms, parent=None, *, recent_files, surface_mode=False):
            calls.append(atoms)
            assert atoms is (original if existing else bulk)
            assert parent is window
            assert recent_files is window.recent_history
            assert surface_mode is surface
            assert window.controller.atoms is original
            assert window.controller.structure_generation == generation

        def exec(self):
            return QDialog.DialogCode.Accepted if outcome == "layer" else QDialog.DialogCode.Rejected

        def result_atoms(self):
            return layer

    def ask(*args, **kwargs):
        prompts.append(args)
        assert window.controller.atoms is original
        return QMessageBox.StandardButton.Yes if outcome == "keep-bulk" else QMessageBox.StandardButton.No

    monkeypatch.setattr(build_2d_module, "Build2DStructureDialog", FakeDialog)
    monkeypatch.setattr(flows.QMessageBox, "question", ask)
    if existing:
        window._build_2d(surface_mode=surface)
    elif surface:
        window._create_surface()
    else:
        window._create_transition()

    assert len(calls) == (outcome != "cancel-create")
    assert len(prompts) == (outcome in ("keep-bulk", "discard-bulk"))
    expected = {"layer": layer, "keep-bulk": bulk}.get(outcome, original)
    assert window.controller.atoms is expected
    assert window.controller.structure_generation == (generation.next() if expected is not original else generation)
    window.close()


def test_workflow_has_fixed_header_actions_and_results_utility_footer(
    tmp_path, monkeypatch
):
    application = QApplication.instance() or QApplication([])
    gui, window = _workflow(tmp_path)

    window.showNormal()
    window.resize(2140, 900)
    application.processEvents()

    structure_column = window.findChild(QWidget, "workflowStructureColumn")
    calculate_column = window.findChild(QWidget, "workflowCalculateColumn")
    results_column = window.findChild(QWidget, "workflowResultsColumn")
    controls = (
        (structure_column, window._recent_structures_button),
        (calculate_column, window._repeat_button),
        (calculate_column, window._load_input_button),
        (calculate_column, window._custom_button),
        (results_column, window._recent_results_button),
        (results_column, window._result_actions_widget.load_result_button),
        (results_column, window._result_actions_widget.import_directory_button),
        (results_column, window._project_browser_button),
        (results_column, window._settings_button),
        (results_column, window._close_button),
    )

    for width in (2140, 1600, 1100, 2140):
        window.resize(width, 850)
        application.processEvents()
        if width == 1100:
            assert window.width() < 1350  # Controls must not force a wide window.
        for column in (structure_column, calculate_column, results_column):
            rectangles = []
            for owner, button in controls:
                if owner is not column:
                    continue
                assert button.isVisible()
                rect = QRect(button.mapTo(column, QPoint()), button.size())
                assert column.rect().contains(rect)
                assert not any(rect.intersects(other) for other in rectangles)
                rectangles.append(rect)

    # Check ownership and action availability, independently of screen width.
    results = window.findChild(QWidget, "workflowResultsColumn")
    nav = window.findChild(QWidget, "workflowResultsNavigation")
    footer = window._results_footer
    assert nav.parentWidget() is results
    assert footer.parentWidget() is results
    for button in (
        window._recent_results_button,
        window._result_actions_widget.load_result_button,
        window._result_actions_widget.import_directory_button,
    ):
        assert nav.isAncestorOf(button)
    for button in (
        window._project_browser_button, window._settings_button, window._close_button,
    ):
        assert footer.isAncestorOf(button)

    for button, shortcut in ((window._settings_button, "Ctrl+,"), (window._close_button, "Ctrl+Q")):
        assert button.shortcut().toString() == shortcut
        assert shortcut in button.toolTip()
    assert window._start_over_button.isHidden()
    assert not window._start_over_button.isEnabled()
    assert not window._recent_structures_button.isEnabled()
    assert not window._recent_results_button.isEnabled()
    assert not window._repeat_button.isEnabled()

    actions = []
    monkeypatch.setattr(
        workflow_module.custom_flow, "choose_custom_input",
        lambda *_args, **_kwargs: actions.append("load"),
    )
    monkeypatch.setattr(
        workflow_module.custom_flow, "choose_custom_task",
        lambda *_args, **_kwargs: actions.append("custom"),
    )
    from ase2sprkkr_gui.gui.dialogs import settings as settings_dialog

    monkeypatch.setattr(
        settings_dialog, "edit_settings",
        lambda settings, parent: actions.append(("settings", settings, parent)),
    )
    window.projectBrowserRequested.connect(lambda: actions.append("projects"))
    window._project_browser_button.click()
    window._load_input_button.click()
    window._custom_button.click()
    window._settings_button.click()
    assert actions == [
        "projects", "load", "custom", ("settings", gui.settings, window),
    ]
    first = gui._project_browser
    assert first.isVisible()
    assert first._repository is gui.projects
    assert first._persistent_jobs_controller is gui.persistent_jobs_controller
    assert first._active_project_id is None
    assert first.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    from unittest.mock import Mock
    from PyQt6.QtCore import QCoreApplication, QEvent
    with monkeypatch.context() as m:
        for method in ("show", "raise_", "activateWindow"):
            m.setattr(first, method, Mock())
        window._project_browser_button.click()
        assert gui._project_browser is first
        for method in ("show", "raise_", "activateWindow"):
            getattr(first, method).assert_called_once_with()
    first.close()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert gui._project_browser is None
    window._project_browser_button.click()
    assert gui._project_browser is not first
    assert gui._project_browser._persistent_jobs_controller is gui.persistent_jobs_controller
    window.show()
    application.processEvents()
    confirmations = []
    monkeypatch.setattr(gui, "_confirm_unsaved_work", lambda: confirmations.append(False) or False)
    window._close_button.click()
    application.processEvents()
    assert confirmations == [False]
    assert window.isVisible()
    assert gui._project_browser is not None
    assert gui._project_browser.isVisible()

    monkeypatch.setattr(gui, "_confirm_unsaved_work", lambda: True)
    window.close()
    application.processEvents()
    assert not window.isVisible()
    assert gui._project_browser is None or not gui._project_browser.isVisible()


def test_footer_recent_shortcuts_and_menus_react_to_history(tmp_path, monkeypatch):
    application = QApplication.instance() or QApplication([])
    gui, window = _workflow(tmp_path)
    paths = {
        "structure": [tmp_path / "older.pot", tmp_path / "newer.pot"],
        "input": [tmp_path / "older.inp", tmp_path / "newer.inp"],
        "output": [tmp_path / "older.out", tmp_path / "newer.out"],
    }
    from ase2sprkkr_gui.gui.workflow.model import WorkflowSection, RepeatRecentInput
    from ase2sprkkr_gui.gui.flows import custom_calculation

    load = window.workflow_plan.group(WorkflowSection.LOAD)
    assert load is not None
    assert not any(isinstance(action.command, ContinueRecent) for action in load.actions)
    assert window.workflow_plan.group(WorkflowSection.CUSTOM).actions[1].command == RepeatRecentInput(None)
    saved = paths["input"][0]
    saved.touch()
    gui.recent_files.remember("input", saved)
    application.processEvents()
    repeat = window.workflow_plan.group(WorkflowSection.CUSTOM).actions[1]
    assert repeat.command == RepeatRecentInput(str(saved.resolve()))
    assert repeat.menu[0].items[0].command == repeat.command
    opened = []
    monkeypatch.setattr(custom_calculation, "load_custom_input",
                        lambda controller, history, parent, file_path, **kw: opened.append(
                            (controller, history, parent, file_path)) or True)
    window.execute_workflow_command(repeat.command)
    assert opened == [(gui.controller, gui.recent_files, window, str(saved.resolve()))]
    assert gui.controller.input_parameters is None
    assert not any(isinstance(action.command, ContinueRecent)
                   for action in window.workflow_plan.group(WorkflowSection.LOAD).actions)

    structure = paths["structure"][0]
    structure.touch()
    rendered = []
    original = window._structure_actions.set_plan

    def count(plan):
        rendered.append(plan)
        original(plan)

    with monkeypatch.context() as patch:
        patch.setattr(window._structure_actions, "set_plan", count)
        gui.recent_files.remember("structure", structure)
        application.processEvents()
    assert len(rendered) == 1
    recent = next(a for a in window.workflow_plan.group(WorkflowSection.LOAD).actions
                  if isinstance(a.command, ContinueRecent))
    assert recent.command == ContinueRecent("structure", str(structure.resolve()))
    assert recent.tooltip == str(structure.resolve())
    assert tuple(group.title for group in recent.menu) == ("Structures", "Results")
    assert recent.menu[0].items[0].command == recent.command
    assert recent.menu[1].items == ()

    for kind, entries in paths.items():
        for entry in entries:
            entry.write_text("test")
            gui.recent_files.remember(kind, entry)
    window.showNormal()
    window.resize(2140, 900)
    application.processEvents()
    events = []
    monkeypatch.setattr(
        window, "_continue_recent",
        lambda kind, path: events.append((kind, path)),
    )
    monkeypatch.setattr(
        window, "execute_workflow_command",
        lambda command: events.append(command),
    )
    for kind, button in (
        ("structure", window._recent_structures_button),
        ("input", window._repeat_button),
        ("output", window._recent_results_button),
    ):
        assert button.isEnabled()
        assert button.popupMode() == QToolButton.ToolButtonPopupMode.MenuButtonPopup
        assert button.text().split("\n", 1)[0] == {
            "structure": "Recent Structures",
            "input": "Repeat Calculation",
            "output": "Recent Results",
        }[kind]
        assert "\n" in button.text()
        assert paths[kind][1].name in button.text()
        assert "…/" not in button.text()
        assert str(tmp_path) not in button.text()
        assert str(paths[kind][1]) in button.toolTip()
        button.click()
        button.menu().actions()[1].trigger()

    assert events[:2] == [
        ("structure", str(paths["structure"][1])),
        ("structure", str(paths["structure"][0])),
    ]
    from ase2sprkkr_gui.gui.workflow.model import (
        LoadAllRecentResults,
    )
    assert events[2:4] == [
        RepeatRecentInput(str(paths["input"][1])),
        RepeatRecentInput(str(paths["input"][0])),
    ]
    assert events[4:6] == [
        ("output", str(paths["output"][1])),
        ("output", str(paths["output"][0])),
    ]
    output_menu = window._recent_results_button.menu()
    assert output_menu.actions()[-2].isSeparator()
    assert output_menu.actions()[-1].text() == "Load all results"
    output_menu.actions()[-1].trigger()
    assert events[-1] == LoadAllRecentResults()

    window.showNormal()
    window.resize(1600, 800)
    application.processEvents()
    assert str(paths["output"][1]) in window._recent_results_button.toolTip()
    assert window._repeat_button.toolTip().find(str(paths["input"][1])) > 0

    gui.controller.replace_structure(Atoms("Fe", cell=(3, 3, 3), pbc=True))
    application.processEvents()
    assert window.workflow_plan.group(WorkflowSection.CUSTOM).actions[1].command == RepeatRecentInput(str(paths["input"][1].resolve()))
    assert window._start_over_button.isEnabled()
    assert not window._start_over_button.isHidden()
    assert window._custom_button.accessibleName() == "Custom Calculation"
    assert window._custom_button.text() == "Custom Calculation"
    gui.controller.reset()
    window.close()


def test_external_structure_viewer_dispatches_current_structure(tmp_path, monkeypatch):
    application = QApplication.instance() or QApplication([])
    gui, window = _workflow(tmp_path)
    gui.controller.replace_structure(Atoms("Fe", cell=(3, 3, 3), pbc=True))
    application.processEvents()
    calls = []
    monkeypatch.setattr(
        workflow_module.visualization_flow, "visualize_structure",
        lambda *args: calls.append(args),
    )
    window._structure_overview.external_viewer_button.click()
    assert calls == [(gui.controller, gui.settings, window)]
    gui.controller.reset()
    window.close()


def test_guided_save_structure_writes_normal_atoms_without_running(tmp_path, monkeypatch):
    from ase2sprkkr_gui.gui.flows import files as file_flows
    from ase2sprkkr_gui.gui.workflow.model import WorkflowSection

    gui, window = _workflow(tmp_path)
    structure = Atoms("Fe", cell=[2.87] * 3, pbc=True)
    window.controller.replace_structure(structure)
    expected = tmp_path / "bulk.xyz"
    monkeypatch.setattr(
        file_flows.QFileDialog, "getSaveFileName",
        lambda *_args: (str(expected), "XYZ (*.xyz)"),
    )
    commands = tuple(
        action.command
        for action in window.workflow_plan.group(WorkflowSection.VIEW).actions
    )
    assert SaveStructure() in commands
    writes = []
    write = file_flows.ase_write

    def observe(path, atoms):
        writes.append((path, atoms))
        return write(path, atoms)

    monkeypatch.setattr(file_flows, "ase_write", observe)
    window.execute_workflow_command(SaveStructure())
    assert writes == [(expected.resolve(), structure)]
    assert gui.recent_files.paths("structure") == (str(expected.resolve()),)
    assert expected.is_file()
    assert not window.controller.has_unsaved_structure
    assert window.controller.atoms is structure
    window.close()


def test_save_embedded_cluster_from_shutdown_keeps_host_and_writes_both_files(
    tmp_path, monkeypatch,
):
    from ase2sprkkr_gui.ase.embedding import EmbeddingDraft
    from ase2sprkkr_gui.gui.flows import files as file_flows

    gui, workflow = _workflow(tmp_path)
    periodic_host = Atoms("Fe", cell=[2.87] * 3, pbc=True)
    draft = EmbeddingDraft(periodic_host)
    draft.include([draft.center])
    cluster = draft.to_atoms()
    gui.controller.replace_structure(cluster)
    assert gui.controller.has_unsaved_structure
    assert gui.controller.atoms.embedding_host is periodic_host

    destination = tmp_path / "embedded.clu"
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Save,
    )
    monkeypatch.setattr(
        file_flows.QFileDialog, "getSaveFileName",
        lambda *_args: (str(destination), "SPR-KKR cluster potential (*.clu *.pot)"),
    )

    assert gui._confirm_unsaved_work()
    assert destination.is_file()
    assert (tmp_path / "embedded.host.pot").is_file()
    assert not gui.controller.has_unsaved_structure
    assert gui.controller.atoms.embedding_host is periodic_host
    workflow.close()


def test_introductory_cluster_action_appears_without_structure_and_can_be_hidden(
    tmp_path, monkeypatch,
):
    gui, window = _workflow(tmp_path)
    assert ExplainEmbedding() in _commands(window)
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *_args: QMessageBox.StandardButton.No,
    )

    window.execute_workflow_command(ExplainEmbedding())

    assert gui.settings.show_embedded_cluster_hint is False
    assert ExplainEmbedding() not in _commands(window)
    saved = gui.settings.__class__(gui.settings.path)
    saved.load()
    assert saved.show_embedded_cluster_hint is False
    window.close()
