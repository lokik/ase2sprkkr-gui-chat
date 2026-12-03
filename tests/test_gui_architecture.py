"""Stable architectural and component-contract checks for the GUI."""
import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path


import numpy as np
import pytest
from ase import Atoms
from ase2sprkkr.common.grammar_types import Energy, Real
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.ase.element_assignment import ElementAssignmentDraft
from ase2sprkkr_gui.gui.misc.resources import icon_path
from ase2sprkkr_gui.gui.widgets.input_parameters.registry import editor_for_type
from ase2sprkkr_gui.gui.widgets.structures.element_assignment import QLetterRow

ROOT = Path(__file__).resolve().parents[1]
GUI = ROOT / "ase2sprkkr_gui" / "gui"


def _gui_graph():
    """Return the static import graph between modules inside ``ase2sprkkr_gui.gui``."""
    modules = {}
    for path in GUI.rglob("*.py"):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        package = path.name == "__init__.py"
        if package:
            module = module.removesuffix(".__init__")
        modules[module] = (path, package)

    graph = {module: set() for module in modules}
    for module, (path, package) in modules.items():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = importlib.util.resolve_name(
                        "." * node.level + base,
                        module if package else module.rpartition(".")[0],
                    )
                targets = [base] + [
                    base + "." + alias.name for alias in node.names
                ]
            else:
                continue
            graph[module].update(target for target in targets if target in modules)
    return graph


def _reachable(graph, start):
    """Return all GUI modules reachable from ``start`` in the import graph."""
    reached = set()
    pending = list(graph[start])
    while pending:
        module = pending.pop()
        if module in reached:
            continue
        reached.add(module)
        pending.extend(graph[module] - reached)
    return reached


def test_gui_dependencies_are_acyclic_and_follow_layers():
    """Keep broad layer boundaries without pinning individual implementations."""
    graph = _gui_graph()
    prefix = "ase2sprkkr_gui.gui."
    ui = ("controllers", "dialogs", "widgets", "flows")
    restrictions = {
        "widgets": ("controllers", "dialogs", "flows"),
        "flows": ("dialogs.main_window", "dialogs.workflow_window"),
        "input_parameters": ("dialogs", "widgets"),
        "application": ui + ("workflow", "presentation", "recent_presentation"),
        "workflow": ui,
        "presentation": ui + ("application", "workflow", "input_parameters"),
        "recent_presentation": ui + ("application", "workflow", "input_parameters"),
    }
    for module, targets in graph.items():
        for layer, forbidden in restrictions.items():
            if module.startswith(prefix + layer):
                assert not any(target.startswith(tuple(prefix + item for item in forbidden))
                               for target in targets), module
        if module == prefix + "workspace_semantics":
            assert not targets, module
    assert not any(module.startswith(prefix + "application")
                   for module in _reachable(graph, prefix + "widgets.workflow_actions"))

    visited = set()

    def visit(module, trail):
        assert module not in trail, " -> ".join((*trail, module))
        if module in visited:
            return
        for target in graph[module]:
            visit(target, (*trail, module))
        visited.add(module)

    for module in graph:
        visit(module, ())


def test_editor_registry_dispatches_known_grammar_types():
    assert editor_for_type(Energy()) == "energy"
    assert editor_for_type(Real()) == "real"


@pytest.mark.parametrize("statement, forbidden", [
    (
        "from ase2sprkkr_gui.gui.input_parameters.expert_fields import EXPERT_FIELDS; "
        "from ase2sprkkr_gui.gui.input_parameters.tasks import guided_task_definition; "
        "assert EXPERT_FIELDS; assert guided_task_definition('scf').backend_task == 'scf'",
        ("dialogs.",),
    ),
    (
        "from ase2sprkkr_gui.gui.workflow.model import RunTask; assert RunTask('SCF').backend_task == 'SCF'",
        ("input_parameters",),
    ),
    (
        "from ase2sprkkr_gui.gui.recent_presentation import RecentLaunch; "
        "from ase2sprkkr_gui.gui.workflow.model import RunTask; "
        "from ase2sprkkr_gui.gui.workflow.planner import WorkflowPlanner; "
        "assert RecentLaunch and RunTask and WorkflowPlanner",
        ("controllers.", "dialogs.", "widgets.", "flows."),
    ),
    ("from ase2sprkkr_gui.gui.application.execution_cancellation import RunCancellation; assert RunCancellation", ("dialogs.",)),
    ("import ase2sprkkr_gui.gui.application.execution_profiles", ("dialogs.", "widgets.")),
    ("import ase2sprkkr_gui.ase.element_assignment", None),
    ("import ase2sprkkr_gui.cli.gui; assert 'ase2sprkkr_gui.main' not in sys.modules", None),
])
def test_lightweight_imports_do_not_load_ui_layers(statement, forbidden):
    prefixes = ["PyQt6"] + (["ase2sprkkr_gui.gui"] if forbidden is None else [
        "ase2sprkkr_gui.gui." + prefix for prefix in forbidden
    ])
    program = "import sys; " + statement + "; assert not any(name.startswith(" + repr(tuple(prefixes)) + ") for name in sys.modules)"
    subprocess.run([sys.executable, "-c", program], cwd=ROOT, check=True, timeout=30)


@pytest.mark.parametrize("program", [
    """from ase2sprkkr_gui.gui.dialogs.structures import spacegroup_selector
assert spacegroup_selector.SpaceGroupSelectorDialog is not None
assert "pyxtal" not in sys.modules
assert "pyxtal.symmetry" not in sys.modules""",
    """import traceback
def trace_integrate(event, args):
    if event == "import" and args[0] == "scipy.integrate":
        traceback.print_stack(file=sys.stderr)
sys.addaudithook(trace_integrate)
from ase2sprkkr_gui.gui.application.viewers import viewer_unavailability
assert "ase.visualize.viewers" not in sys.modules
assert viewer_unavailability("ase") is None
assert "ase.visualize.viewers" not in sys.modules
from ase2sprkkr_gui.gui.dialogs.workflow_window import WorkflowWindow
assert WorkflowWindow is not None
assert "ase2sprkkr_gui.gui.dialogs.settings" not in sys.modules
assert "ase.visualize.viewers" not in sys.modules
assert "scipy.integrate" not in sys.modules""",
])
def test_ui_import_does_not_eagerly_load_optional_dependencies(program):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg",
               ASE2SPRKKR_NO_USER_PROFILE="1")
    subprocess.run([sys.executable, "-c", "import sys\n" + program],
                   cwd=ROOT, env=env, check=True, timeout=90)


def test_all_gui_modules_import_in_a_fresh_process():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import pkgutil
import ase2sprkkr_gui.gui
for module in pkgutil.walk_packages(ase2sprkkr_gui.gui.__path__, 'ase2sprkkr_gui.gui.'):
    importlib.import_module(module.name)
""",
        ],
        cwd=ROOT,
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    "name",
    ["system-run.svg", "run-build-clean.svg", "labplot-xy-interpolation-curve.svg"],
)
def test_icons_are_found_after_relocation(name):
    assert icon_path(name).is_file()


def test_element_rows_use_callbacks_without_a_parent_dialog():
    app = QApplication.instance() or QApplication([])
    parents, messages = [], []

    def pick_element(parent):
        parents.append(parent)
        return "Co"

    atoms = Atoms("Fe", cell=np.eye(3), pbc=True)
    atoms.set_array("labels", np.asarray(["a"], dtype=object))
    draft = ElementAssignmentDraft(atoms)
    row = QLetterRow(
        draft,
        draft.sites[0],
        select_element=pick_element,
        on_validation=lambda label, message: messages.append((label, message)),
    )
    row.rows[0]["pick"].click()
    app.processEvents()
    assert parents == [row.occupation_editor]
    assert row.rows[0]["elem"].text() == "Co"
    row.add_row()
    row.rows[1]["elem"].setText("Fe")
    # New rows start at zero and normalization is enabled by default.
    assert messages[-1] == ("a", None)
    row.normalize_check.setChecked(False)
    row.rows[1]["occ"].setValue(0.25)
    assert messages[-1] == ("a", "Occupation exceeds 1")
    row.normalize_check.setChecked(True)
    assert messages[-1] == ("a", None)
    row.close()
