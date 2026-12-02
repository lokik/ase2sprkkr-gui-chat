"""Keep job browsing free of worker orchestration."""
import ast
from pathlib import Path


def test_job_browsers_do_not_own_modal_work_or_attachment():
    gui = Path(__file__).resolve().parents[1] / "ase2sprkkr_gui" / "gui"
    forbidden = {"ase2sprkkr_gui.gui.misc.modal_task", "ase2sprkkr_gui.gui.dialogs.attached_run"}
    for path in ("widgets/persistent_jobs.py", "dialogs/calculation_history.py", "dialogs/project_browser.py"):
        tree = ast.parse((gui / path).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in forbidden, path
                if path.startswith("widgets/") and node.module == "ase2sprkkr_gui.gui.application.persistent_jobs":
                    assert {alias.name for alias in node.names} == {"PersistentJob"}
            elif isinstance(node, ast.Import):
                assert not any(alias.name in forbidden for alias in node.names), path
