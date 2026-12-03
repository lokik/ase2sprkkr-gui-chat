"""Structure creation uses distinct packaged icons."""
import pytest

from ase2sprkkr_gui.gui.misc.resources import icon_path
from ase2sprkkr_gui.gui.widgets.workflow_actions import WorkflowActionsWidget
from ase2sprkkr_gui.gui.workflow.model import ActionIcon, CreateStructure, CreateStructureKind, WorkflowSection
from ase2sprkkr_gui.gui.workflow.planner import WorkflowPlanner


@pytest.mark.parametrize("kind, name, icon", [
    (CreateStructureKind.THREE_D, "bulk_crystal.png", ActionIcon.BULK_CRYSTAL),
    (CreateStructureKind.PROTOTYPE, "database.svg", ActionIcon.DATABASE),
    (CreateStructureKind.SURFACE, "surface_2d.svg", ActionIcon.SURFACE),
    (CreateStructureKind.TWO_D, "structure_interface.png", ActionIcon.INTERFACE),
])
def test_planned_structure_icons_render(kind, name, icon):
    plan = WorkflowPlanner().initial_plan()
    action, = (a for a in plan.group(WorkflowSection.CREATE).actions
               if a.command == CreateStructure(kind))
    assert action.icon is icon
    assert icon_path(name).is_file()
    renderer = WorkflowActionsWidget()
    qt_icon = renderer._icon(action.icon)
    assert not qt_icon.isNull()
    assert not qt_icon.pixmap(32, 32).isNull()
    renderer.close()
