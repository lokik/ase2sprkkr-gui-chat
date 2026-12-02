from __future__ import annotations

import os
from pathlib import Path
from ase2sprkkr.outputs import TaskResult
from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ase import Atoms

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
        result,
        input_state_id=state_id,
        input_parameters=None,
        directory=str(path.parent),
    )
    return record, value


def _result_store(path: Path):
    store = ResultStore()
    record, value = _add_result(store, path)
    return store, record, value


def test_missing_historical_result_file_disables_value_actions(tmp_path):
    path = tmp_path / "Fe.dos"
    path.write_text("historical")
    store, record, _value = _result_store(path)
    path.unlink()

    presentation = present_result_record(
        store,
        record,
        current_structure_id=store.state_for_result(record).structure_id,
        current_state_id=record.input_state_id,
    )

    assert presentation.file_warning is not None
    assert "no longer available" in presentation.file_warning.lower()
    assert len(presentation.values) == 1
    value = presentation.values[0]
    assert value.actions == ("open_directory",)
    assert value.warning is not None
    assert value.name.endswith("⚠")
    assert "no longer exists" in value.warning.lower()


def test_historical_result_never_substitutes_a_different_calculation(tmp_path):
    path = tmp_path / "Fe.dos"
    path.write_text("historical")
    store, old_record, old_value = _result_store(path)
    path.write_text("new current contents")
    new_record, new_value = _add_result(store, path)

    def present(record):
        return present_result_record(
            store, record, current_structure_id=store.state_for_result(record).structure_id,
            current_state_id=record.input_state_id,
        )

    old, = present(old_record).values
    assert old.value is old_value
    assert old.actions == ("open_unverified", "open_directory", "plot_unverified")
    assert "overwritten" in old.warning and "separately" in old.warning
    new, = present(new_record).values
    assert new.value is new_value
    assert new.warning is None
    assert "open" in new.actions


def test_uncaptured_file_cannot_be_adopted_by_old_gui_result(tmp_path):
    path = tmp_path / "missing.dos"
    store = ResultStore()
    record, value = _add_result(store, path)
    path.write_text("later run")
    presentation = present_result_record(
        store, record, current_structure_id=store.state_for_result(record).structure_id,
        current_state_id=record.input_state_id,
    )
    native = next(item for item in presentation.values if item.value is value)
    assert native.actions == ("open_unverified", "open_directory", "plot_unverified")
    assert "separately" in native.warning
