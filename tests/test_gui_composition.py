"""Composition-root and shared GUI-session regressions."""
import json
import os

import pytest

from ase2sprkkr import TaskResult

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/ase2sprkkr_gui-test-matplotlib')


from ase2sprkkr_gui.main import GuiApplication


@pytest.mark.parametrize("session", [False, True])
def test_workspace_result_window_routes_to_shared_controller(monkeypatch, tmp_path, session):
    from dataclasses import replace
    from types import SimpleNamespace
    from kkrunner import RunFileState, RunState
    from kkrunner.runs import RunRecord
    from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJob

    history = tmp_path / "recent.json"
    history.write_text(json.dumps({"recent_files": {"structure": ["/tmp/Fe.cif"], "input": [], "output": []}, "last_recent_kind": "structure"}))
    gui = GuiApplication(recent_files_path=history,
                         settings_path=tmp_path / "settings.json")
    assert gui.recent_files.paths("structure") == ("/tmp/Fe.cif",)
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    record = SimpleNamespace(result=result, persistent_ref=None)
    opened = []
    looked_up = []
    if session:
        run = RunRecord.new(directory=tmp_path, detached=True,
                            metadata={"ase2sprkkr": {"task": "DOS"}})
        run = gui.session_store.save(replace(
            run, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0,
            execution=run.execution.submitted("native-42"),
        ))
        result.run_record = run
        job = PersistentJob.from_run_record(run)
        monkeypatch.setattr(gui.persistent_jobs, "job", lambda key: looked_up.append(key) or job)
    monkeypatch.setattr(gui.controller.result_store, "result", lambda _id: record)
    monkeypatch.setattr(gui.persistent_jobs_controller, "open_result_window",
                        lambda key, parent, **kwargs: opened.append((key, kwargs)))
    gui._show_result_window(42)
    if session:
        assert looked_up == ["session/" + run.id]
        assert opened == [("session/" + run.id, {})]
    else:
        assert not looked_up
        assert opened == [(42, {"record": record})]
