from __future__ import annotations

import os
from pathlib import Path

import pytest
from ase2sprkkr.outputs import TaskResult
from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ase import Atoms

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.result_presentation import (
    present_result_record,
)
from ase2sprkkr_gui.gui.application.result_store import ResultStore


def _add_result(store: ResultStore, path: Path):
    if not store.structures:
        _, state_id = store.new_structure_state(
            Atoms("Fe"), potential_path=None
        )
    else:
        state_id = store.results[-1].input_state_id
        assert state_id is not None

    result = TaskResult(None, None, path.parent, task_name="DOS")
    value = result.files.add_file("dos", str(path), "dos")
    members = (FileEntry(path, version=FileVersion.capture(path)),) if path.exists() else ()
    result.file_manifest = FileManifest(outputs=OutputFiles(
        declarations=None, members=members, captured_at="2026-11-22T00:00:00+00:00",
    ))
    record = store.add_result(
        LoadedResult(result),
        input_state_id=state_id,
        input_parameters=None,
        directory=str(path.parent),
    )
    return record, value


@pytest.mark.parametrize("replacement", [False, True])
def test_historical_file_presentation_never_substitutes_current_bytes(tmp_path, replacement):
    path = tmp_path / "Fe.dos"
    path.write_text("historical")
    store = ResultStore()
    old_record, old_value = _add_result(store, path)

    def present(record):
        return present_result_record(
            store, record, current_structure_id=store.state_for_result(record).structure_id,
            current_state_id=record.input_state_id,
        )

    if replacement:
        path.write_text("new current contents")
        new_record, new_value = _add_result(store, path)
        new, = present(new_record).values
        assert new.value is new_value and new.warning is None and "open" in new.actions
    else:
        path.unlink()

    presentation = present(old_record)
    old, = presentation.values
    assert presentation.file_warning and "no longer available" in presentation.file_warning.lower()
    assert old.value is old_value and old.name.endswith("⚠")
    if replacement:
        assert old.actions == ("open_unverified", "open_directory", "plot_unverified")
        assert "overwritten" in old.warning and "separately" in old.warning
    else:
        assert old.actions == ("open_directory",)
        assert "no longer exists" in old.warning.lower()
