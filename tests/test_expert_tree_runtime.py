

import pytest
from PyQt6.QtWidgets import QApplication, QLabel, QTreeWidget, QTreeWidgetItem, QToolButton, QWidget

from ase2sprkkr_gui.gui.input_parameters.specs.schema import FieldPlacement
from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree_runtime import ExpertTreeRuntime
from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree_structure import ValueShape
from ase2sprkkr_gui.gui.widgets.input_parameters.value_editor import ParameterValueEditorWidget


def make_tree():
    tree = QTreeWidget()
    tree.setColumnCount(4)
    root = QTreeWidgetItem(["root"])
    child = QTreeWidgetItem(["child"])
    tree.addTopLevelItem(root)
    root.addChild(child)
    return tree, root, child


def test_runtime_retires_editors_and_errors_at_replacement_and_teardown(application):
    messages = []
    tree, root, child = make_tree()
    runtime = ExpertTreeRuntime(tree, errors_changed=messages.append)
    grandchild = QTreeWidgetItem(["grandchild"])
    child.addChild(grandchild)
    runtime.set_value_widget(grandchild, QWidget(tree))
    runtime.register_option(("GRANDCHILD",), grandchild, ValueShape("leaf", "integer"))
    runtime.register_option(("SCF", "NITER"), child, ValueShape("leaf", "integer"))
    shape = ValueShape("leaf", "real")
    runtime.register_option(("SCF", "MIX"), child, shape)
    assert runtime.option_row(("SCF", "NITER")) is None
    assert runtime.option_row(("SCF", "MIX")) == (child, shape)
    tree.setItemWidget(child, 3, QToolButton(tree))
    assert tree.itemWidget(child, 3) is not None
    placement = FieldPlacement(("SCF", "MIX"), "MIX")
    first = ParameterValueEditorWidget(tree)
    runtime.install_editor(first, child, placement)
    assert runtime.editors_depending_on((("SCF", "MIX"),))[0].editor is first
    assert not runtime.editors_depending_on((("ENERGY", "GRID"),))
    first._set_error("bad value")
    first._set_error("bad value")
    assert messages == [("child: bad value",)]

    runtime.set_value_widget(child, QLabel("summary"))
    assert not runtime.has_errors and not runtime.live_editors()
    assert messages[-1] == ()

    replacement = ParameterValueEditorWidget(tree)
    replacement.dependencies = (("ENERGY", "GRID"),)
    replacement._set_error("another error")
    runtime.install_editor(replacement, child, placement)
    assert runtime.has_errors
    assert runtime.live_editors()[0].editor is replacement
    assert runtime.editors_depending_on((("ENERGY", "GRID"),))[0].editor is replacement
    assert not runtime.editors_depending_on((("SCF", "NITER"),))
    runtime.unregister_subtree(root, include_root=False)
    assert not runtime.editors_depending_on((("ENERGY", "GRID"),))
    assert not runtime.has_errors and not runtime.live_editors()
    assert messages == [("child: bad value",), (), ("child: another error",), ()]
    for path in (("SCF", "MIX"), ("GRANDCHILD",)):
        assert runtime.option_row(path) is None
    for row, column in ((child, 2), (child, 3), (grandchild, 2)):
        assert tree.itemWidget(row, column) is None
    root.removeChild(child)
    assert child.parent() is None
    tree.close()
