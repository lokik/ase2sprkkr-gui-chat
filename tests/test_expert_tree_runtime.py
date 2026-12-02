import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtWidgets import QApplication, QLabel, QTreeWidget, QTreeWidgetItem

from ase2sprkkr_gui.gui.input_parameters.specs.schema import FieldPlacement
from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree_runtime import ExpertTreeRuntime
from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree_structure import ValueShape
from ase2sprkkr_gui.gui.widgets.input_parameters.scalar import RealEditor


@pytest.fixture
def application():
    return QApplication.instance() or QApplication([])


def make_tree():
    tree = QTreeWidget()
    tree.setColumnCount(3)
    root = QTreeWidgetItem(["root"])
    child = QTreeWidgetItem(["child"])
    tree.addTopLevelItem(root)
    root.addChild(child)
    return tree, root, child


def make_editor(tree, dependencies=()):
    editor = RealEditor(nullable=True, parent=tree)
    editor.dependencies = dependencies
    return editor


def test_runtime_keeps_row_and_shape_together(application):
    tree, root, child = make_tree()
    runtime = ExpertTreeRuntime(tree)
    first, second = ("SCF", "NITER"), ("SCF", "MIX")
    shape = ValueShape("leaf", "real")
    runtime.register_option(first, child, ValueShape("leaf", "integer"))
    runtime.register_option(second, child, shape)
    assert runtime.option_row(first) is None
    assert runtime.option_row(second) == (child, shape)
    runtime.unregister_subtree(root, include_root=False)
    assert runtime.option_row(second) is None
    tree.close()


@pytest.mark.parametrize("extra_dependencies", [False, True])
def test_runtime_registers_editor_dependencies(application, extra_dependencies):
    tree, _root, child = make_tree()
    editor = RealEditor(nullable=True, parent=tree)
    if extra_dependencies:
        editor.dependencies = (("ENERGY", "GRID"),)
    placement = FieldPlacement(("ENERGY", "NE"), "NE")
    runtime = ExpertTreeRuntime(tree)

    runtime.install_editor(editor, child, placement)

    assert runtime.editors_depending_on((("ENERGY", "NE"),))[0].editor is editor
    grid_editors = runtime.editors_depending_on((("ENERGY", "GRID"),))
    assert tuple(item.editor for item in grid_editors) == ((editor,) if extra_dependencies else ())
    assert runtime.editors_depending_on((("SCF", "NITER"),)) == ()
    tree.close()


def test_runtime_retires_editors_and_errors_at_replacement_and_teardown(application):
    messages = []
    tree, root, child = make_tree()
    runtime = ExpertTreeRuntime(tree, errors_changed=messages.append)
    placement = FieldPlacement(("SCF", "MIX"), "MIX")
    first = make_editor(tree)
    runtime.install_editor(first, child, placement)
    first.validationChanged.emit("bad value")
    first.validationChanged.emit("bad value")
    assert messages == [("child: bad value",)]

    runtime.set_value_widget(child, QLabel("summary"))
    assert not runtime.has_errors and not runtime.live_editors()
    assert messages[-1] == ()

    replacement = make_editor(tree)
    runtime.install_editor(replacement, child, placement)
    replacement.validationChanged.emit("another error")
    assert runtime.has_errors
    assert runtime.live_editors()[0].editor is replacement
    runtime.unregister_subtree(root, include_root=False)
    assert not runtime.has_errors and not runtime.live_editors()
    assert messages == [("child: bad value",), (), ("child: another error",), ()]
    tree.close()
