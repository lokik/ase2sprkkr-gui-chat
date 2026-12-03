from __future__ import annotations




from ase2sprkkr_gui.gui.workflow.model import ContinueRecent, WorkflowSection
from ase2sprkkr_gui.main import GuiApplication
from gui_test_support import wait_until


def test_background_cleanup_replaces_initial_recent_menus_once(tmp_path):
    from ase2sprkkr_gui.gui.application.recent_files import RecentFiles

    recent_path = tmp_path / "recent.json"
    history = RecentFiles(recent_path)
    missing = tmp_path / "deleted.cif"
    existing = tmp_path / "present.cif"
    existing.touch()
    history.remember("structure", missing)
    history.remember("structure", existing)

    gui = GuiApplication(recent_files_path=recent_path)
    window = gui.create_workflow_window()
    load = window.workflow_plan.group(WorkflowSection.LOAD)
    assert load is not None
    assert any(isinstance(a.command, ContinueRecent) for a in load.actions)

    wait_until(lambda: gui.recent_files.paths("structure") == (str(existing),), timeout=2)
    recent = next(
        a for a in window.workflow_plan.group(WorkflowSection.LOAD).actions
        if isinstance(a.command, ContinueRecent)
    )
    assert tuple(item.command.path for item in recent.menu[0].items) == (str(existing),)
    window.close()



