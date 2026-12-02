"""Saved stdout can be replayed without trusting overwritten historical data."""
from __future__ import annotations

from types import SimpleNamespace
from ase2sprkkr import TaskResult
from ase2sprkkr_gui.gui.application.result_store import ResultRecord
from ase2sprkkr_gui.gui.application.operation_results import EmptySpheresResult

from kkrunner.files import FileVersion

from ase2sprkkr_gui.gui.application.saved_output import read_saved_output


def test_saved_output_replays_native_out_then_rejects_overwritten_record_version(tmp_path):
    path = tmp_path / "Fe_SCF.out"
    path.write_text("first line\nsecond line\n", encoding="utf-8")
    version = FileVersion.capture(path)
    result = TaskResult(None, None, tmp_path, output_file=path, task_name="SCF")
    record = ResultRecord(
        1, result, "scf", None, None, None, None, str(tmp_path), {},
        output_path=path, output_version=version,
    )
    replay = read_saved_output(result)
    assert replay.warning is None
    assert not replay.truncated
    assert replay.text == "first line\nsecond line\n"
    assert read_saved_output(result, record=record).text == replay.text

    path.write_text("current overwritten contents", encoding="utf-8")
    replay = read_saved_output(result, record=record)
    assert replay.text == ""
    assert "overwritten" in replay.warning
    assert "current overwritten contents" not in replay.text


def test_saved_output_rejects_overwritten_manifest(tmp_path, monkeypatch):
    path = tmp_path / "Fe_SCF.out"
    path.write_text("current contents", encoding="utf-8")

    result = TaskResult(None, None, tmp_path, output_file=path, task_name="SCF")

    def require_current_file(_path):
        raise OSError("Not the historical output version")

    monkeypatch.setattr(result, "require_current_file", require_current_file)
    replay = read_saved_output(result)
    assert replay.text == ""
    assert "historical output version" in replay.warning


def test_saved_output_bounds_tail_and_skips_partial_line(tmp_path):
    path = tmp_path / "big.out"
    path.write_text("discard this line\nkeep this line\nlast line\n")
    replay = read_saved_output(SimpleNamespace(output_file=path), max_bytes=27)

    assert replay.warning is None
    assert replay.truncated
    assert "discard" not in replay.text
    assert replay.text.endswith("last line\n")


def test_saved_output_without_path_reports_unavailable():
    replay = read_saved_output(EmptySpheresResult(1))
    assert replay.text == ""
    assert "No saved" in replay.warning
