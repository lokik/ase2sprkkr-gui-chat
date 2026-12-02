"""Saved stdout can be replayed without trusting overwritten historical data."""
from __future__ import annotations

from ase2sprkkr import TaskResult
from ase2sprkkr_gui.gui.application.result_store import ResultRecord
from ase2sprkkr_gui.gui.application.operation_results import EmptySpheresResult

from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles

from ase2sprkkr_gui.gui.application.saved_output import read_saved_output


def test_saved_output_uses_record_version_when_supplied(tmp_path):
    path = tmp_path / "Fe_SCF.out"
    path.write_text("historical", encoding="utf-8")
    version = FileVersion.capture(path)
    result = TaskResult(None, None, tmp_path, output_file=path, task_name="SCF")
    record = ResultRecord(
        1, result, "scf", None, None, None, None, str(tmp_path),
        FileManifest(outputs=OutputFiles(declarations=None,
            members=(FileEntry(path, version=version),), stdout_index=0)),
    )
    replay = read_saved_output(result)
    assert (replay.text, replay.warning, replay.truncated) == ("historical", None, False)
    assert read_saved_output(result, record=record) == replay
    entry = FileEntry(path, version=version, availability_state="available")
    assert read_saved_output(entry) == replay
    assert not read_saved_output(FileEntry(path, version=version, availability_state="failed")).text
    path.write_text("current overwritten contents", encoding="utf-8")
    replay = read_saved_output(result, record=record)

    assert replay.text == ""
    assert "changed" in replay.warning
    assert read_saved_output(entry) == replay


def test_saved_output_rejects_replacement_after_verification(tmp_path, monkeypatch):
    path = tmp_path / "Fe_SCF.out"
    path.write_text("historical", encoding="utf-8")
    result = TaskResult(None, None, tmp_path, output_file=path, task_name="SCF")
    verify = result.require_current_file

    def replace_after_verification(source):
        fingerprint = verify(source)
        path.write_text("current contents", encoding="utf-8")
        return fingerprint

    monkeypatch.setattr(result, "require_current_file", replace_after_verification)
    replay = read_saved_output(result)
    assert replay.text == ""
    assert "changed before" in replay.warning


def test_saved_output_bounds_tail_and_skips_partial_line(tmp_path):
    path = tmp_path / "big.out"
    path.write_text("discard this line\nkeep this line\nlast line\n")
    replay = read_saved_output(TaskResult(None, None, tmp_path, output_file=path, task_name="SCF"), max_bytes=27)

    assert replay.warning is None
    assert replay.truncated
    assert "discard" not in replay.text
    assert replay.text.endswith("last line\n")


def test_saved_output_without_path_reports_unavailable():
    replay = read_saved_output(EmptySpheresResult(1))
    assert replay.text == ""
    assert "No saved" in replay.warning
