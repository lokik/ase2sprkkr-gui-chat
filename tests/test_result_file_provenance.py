from __future__ import annotations

import os
from pathlib import Path
from ase2sprkkr.outputs import TaskResult

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ase import Atoms
from PyQt6.QtWidgets import QApplication, QToolButton

from kkrunner.files import FileState
from ase2sprkkr_gui.gui.application.result_presentation import (
    present_result_record,
    present_result_tree,
)
from ase2sprkkr_gui.gui.application.result_store import ResultStore
from ase2sprkkr_gui.gui.widgets.result_actions import ResultActionsWidget


def _add_result(store: ResultStore, path: Path, context: str):
    if not store.structures:
        structure_id, state_id = store.new_structure_state(
            Atoms("Fe"), potential_path=None
        )
    else:
        structure_id = store.structures[0].id
        state_id = store.results[-1].input_state_id
        assert state_id is not None

    result = TaskResult(None, None, path.parent, task_name="DOS")
    value = result.files.add_file("dos", str(path), "dos")
    record = store.add_result(
        result,
        structure_id=structure_id,
        input_state_id=state_id,
        input_parameters=None,
        directory=str(path.parent),
    )
    return record, value


def _result_store(path: Path):
    store = ResultStore()
    record, value = _add_result(store, path, "old")
    return store, record, value


def test_result_store_remembers_file_version_after_overwrite(tmp_path):
    path = tmp_path / "Fe.dos"
    path.write_text("historical")
    _store, record, _value = _result_store(path)

    result_file = record.file_version(record.result.files["dos"])
    assert result_file.path == path.resolve()
    assert result_file.state() is FileState.CURRENT

    path.write_text("new current contents")
    assert result_file.state() is FileState.OVERWRITTEN

    path.unlink()
    assert result_file.state() is FileState.MISSING


def test_missing_historical_result_file_disables_value_actions(tmp_path):
    path = tmp_path / "Fe.dos"
    path.write_text("historical")
    store, record, _value = _result_store(path)
    path.unlink()

    presentation = present_result_record(
        store,
        record,
        current_structure_id=record.structure_id,
        current_state_id=record.input_state_id,
    )

    assert presentation.file_warning is not None
    assert "no longer available" in presentation.file_warning.lower()
    assert len(presentation.values) == 1
    value = presentation.values[0]
    assert value.actions == ("open_directory",)
    assert value.warning is not None
    assert "no longer exists" in value.warning.lower()


def test_historical_result_uses_known_current_result_with_clear_warning(tmp_path):
    _application = QApplication.instance() or QApplication([])
    path = tmp_path / "Fe.dos"
    path.write_text("historical")
    store, old_record, old_value = _result_store(path)
    seen = []

    widget = ResultActionsWidget(
        lambda value, action: seen.append((value, action)),
        show_values_without_actions=True,
    )
    widget.set_model(
        present_result_tree(
            store,
            current_structure_id=old_record.structure_id,
            current_state_id=old_record.input_state_id,
            selected_result_id=old_record.id,
        )
    )
    assert widget.selected_result_id == old_record.id
    assert widget._result_file_warning.isHidden()

    path.write_text("new current contents")
    new_record, new_value = _add_result(store, path, "new")
    assert new_record.file_version(new_value).state() is FileState.CURRENT
    assert store.current_value_for_result_file(path) is new_value
    assert new_value is not old_value

    widget.set_model(
        present_result_tree(
            store,
            current_structure_id=old_record.structure_id,
            current_state_id=old_record.input_state_id,
            selected_result_id=old_record.id,
        )
    )
    assert widget.selected_result_id == old_record.id

    assert not widget._result_file_warning.isHidden()
    warning = widget._result_file_warning.text().lower()
    assert "historical result" in warning
    assert "current contents" in warning
    assert "not the original data" in warning

    name = widget._grid.itemAtPosition(0, 0).widget()
    assert "⚠" in name.text()
    assert "overwritten" in name.toolTip().lower()

    buttons = widget._grid.itemAtPosition(0, 1).widget()
    action_button = buttons.findChild(QToolButton)
    assert action_button is not None
    assert "current contents" in action_button.toolTip().lower()
    action_button.click()
    assert len(seen) == 1
    assert seen[0][0] is new_value
    widget.close()


def test_missing_native_output_preserves_only_folder_navigation(tmp_path):
    source = tmp_path / "historical.dos"
    source.write_text("previous run", encoding="utf-8")
    result = TaskResult(None, None, str(tmp_path), task_name="DOS")
    value = result.files.add_file("DOS", str(source), "dos")
    store = ResultStore()
    record = store.add_result(
        result,
        structure_id=None, input_state_id=None,
        input_parameters=None, directory=str(tmp_path),
    )
    assert "open" in value.actions()
    source.unlink()

    presentation = present_result_record(
        store, record, current_structure_id=None, current_state_id=None,
    )
    native = next(item for item in presentation.values if item.value is value)
    assert native.warning is not None
    assert native.actions == ("open_directory",)
    assert native.name.endswith("⚠")


def test_uncaptured_file_cannot_be_adopted_by_old_gui_result(tmp_path):
    path = tmp_path / "missing.dos"
    store = ResultStore()
    record, value = _add_result(store, path, "old")
    path.write_text("later run")
    presentation = present_result_record(
        store, record, current_structure_id=record.structure_id,
        current_state_id=record.input_state_id,
    )
    native = next(item for item in presentation.values if item.value is value)
    assert native.actions == ("open_directory",)
    assert native.warning is not None


def test_reimport_with_same_out_and_changed_auxiliary_creates_new_result(tmp_path):
    output = tmp_path / "run.out"
    auxiliary = tmp_path / "run.dos"
    output.write_text("unchanged OUT")
    auxiliary.write_text("first DOS")
    store = ResultStore()

    def adopt():
        result = TaskResult(None, None, tmp_path, output_file=output, task_name="DOS")
        result.files.add_file("DOS", auxiliary, "dos")
        return store.add_external_result(
            result, atoms=None, input_parameters=None, directory=str(tmp_path),
            output_path=output, potential_path=None,
        )

    old = adopt()
    assert store.result_for_external_source(output) is old
    auxiliary.write_text("replacement DOS")
    assert store.result_for_external_source(output) is None
    new = adopt()
    assert new.id != old.id
    assert adopt().id == new.id


def test_cache_hit_cannot_publish_after_auxiliary_changes(tmp_path):
    import pytest
    from ase2sprkkr_gui.gui.application.result_loading import OutputVersionChanged

    output, auxiliary = tmp_path / "run.out", tmp_path / "run.dos"
    output.write_text("unchanged OUT")
    auxiliary.write_text("first DOS")
    result = TaskResult(None, None, tmp_path, output_file=output, task_name="DOS")
    result.files.add_file("DOS", auxiliary, "dos")
    store = ResultStore()
    arguments = dict(atoms=None, input_parameters=None, directory=str(tmp_path),
                     output_path=output, potential_path=None)
    record = store.add_external_result(result, **arguments)
    assert store.result_for_external_source(output) is record
    auxiliary.write_text("replacement DOS")
    with pytest.raises(OutputVersionChanged, match="Cached result sources changed"):
        store.add_external_result(result, cached_record_id=record.id, **arguments)
    assert store.results == (record,)


def test_cache_hit_cannot_publish_after_structure_source_changes(tmp_path):
    import pytest
    from ase2sprkkr_gui.gui.application.result_loading import OutputVersionChanged
    from types import SimpleNamespace

    output, potential = tmp_path / "run.out", tmp_path / "Fe.pot"
    output.write_text("unchanged OUT")
    potential.write_text("first potential")
    result = SimpleNamespace(task_name="DOS", produces_potential=False, output_values={})
    store = ResultStore()
    arguments = dict(input_parameters=None, directory=str(tmp_path),
                     output_path=output, potential_path=potential)
    record = store.add_external_result(result, atoms=Atoms("Fe"), **arguments)
    assert store.result_for_external_source(output) is record
    potential.write_text("replacement potential")
    with pytest.raises(OutputVersionChanged, match="Cached result structure changed"):
        store.add_external_result(result, atoms=None, cached_record_id=record.id, **arguments)
    assert store.results == (record,)
