"""Saved stdout can be replayed without trusting overwritten historical data."""
from __future__ import annotations

from ase2sprkkr import ResultLoader, TaskResult
from ase2sprkkr_gui.gui.application.result_store import ResultRecord
from ase2sprkkr_gui.gui.application.operation_results import EmptySpheresResult

from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles

from ase2sprkkr_gui.gui.application.saved_output import read_saved_output


def test_saved_output_replays_native_and_record_versions_and_rejects_replacement(tmp_path, monkeypatch):
    path = tmp_path / "Fe_SCF.out"
    historical = "discard this line\nkeep this line\nlast line\n"
    path.write_text(historical, encoding="utf-8")
    version = FileVersion.capture(path)
    result = TaskResult(None, None, tmp_path, output_file=path, task_name="SCF")
    ResultLoader().associate_result(result)
    record = ResultRecord(
        1, result, "scf", None, None, None, str(tmp_path),
        FileManifest(outputs=OutputFiles(declarations=None,
            members=(FileEntry(path, version=version),), stdout_index=0)),
    )
    replay = read_saved_output(result)
    assert (replay.text, replay.warning, replay.truncated) == (historical, None, False)
    assert read_saved_output(result, record=record) == replay
    for kwargs in ({}, {"record": record}):
        tail = read_saved_output(result, max_bytes=27, **kwargs)
        assert tail.warning is None and tail.truncated
        assert "discard" not in tail.text and tail.text.endswith("last line\n")
    verify = result.require_current_file

    def replace_after_verification(source):
        fingerprint = verify(source)
        path.write_text("current contents", encoding="utf-8")
        return fingerprint

    with monkeypatch.context() as patch:
        patch.setattr(result, "require_current_file", replace_after_verification)
        changed = read_saved_output(result)
    assert changed.text == "" and "changed before" in changed.warning
    path.write_text("current overwritten contents", encoding="utf-8")
    replay = read_saved_output(result, record=record)

    assert replay.text == ""
    assert "changed" in replay.warning
    native = read_saved_output(result)
    assert not native.text and native.warning


def test_saved_output_without_path_reports_unavailable():
    replay = read_saved_output(EmptySpheresResult(1))
    assert replay.text == ""
    assert "No saved" in replay.warning
