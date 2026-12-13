from dataclasses import replace

import pytest
from ase import Atoms
from ase2sprkkr.outputs import TaskResult
from kkrunner import RunFileState, RunState
from kkrunner.runs import RunRecord
from kkrunner.targets import LocalTarget
from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult, load_result
from ase2sprkkr_gui.gui.application.result_presentation import present_result_record
from ase2sprkkr_gui.gui.application.result_store import ResultStore


@pytest.mark.parametrize("tracked,replacement", [(False, False), (False, True), (True, True)])
def test_historical_file_presentation_never_substitutes_current_bytes(tmp_path, tracked, replacement):
    path = tmp_path / ("curve.agr" if tracked else "Fe.dos")
    output, potential = tmp_path / "run.out", tmp_path / "run.pot"
    path.write_text("@type xy\n0 1\n&\n" if tracked else "historical")
    output.write_text("original stdout")
    potential.write_text("original potential")
    store = ResultStore()
    state_id = None if tracked else store.new_structure_state(Atoms("Fe"), potential_path=None)[1]

    def capture():
        result = TaskResult(None, None, tmp_path, task_name="DOS", output_file=output if tracked else None)
        value = result.files.add_file("curve" if tracked else "dos", str(path), "agr" if tracked else "dos")
        paths = (output, path, potential) if tracked else (path,)
        if tracked:
            result.files.add_file("potential", str(potential))
        manifest = FileManifest(outputs=OutputFiles(
            declarations=None,
            members=tuple(FileEntry(p, version=FileVersion.capture(p, strict=tracked)) for p in paths),
            stdout_index=0 if tracked else None, captured_at="2026-11-22T00:00:00+00:00",
        ))
        if tracked:
            run = RunRecord.new(directory=tmp_path, target=LocalTarget(), files=manifest,
                                metadata={"ase2sprkkr": {"task": "DOS", "dataset": "Fe-DOS"}})
            result.run_record = replace(run, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0)
        else:
            result.file_manifest = manifest
        return result, value, manifest

    def adopt(loaded):
        return store.add_result(loaded, input_state_id=state_id, input_parameters=None, directory=str(tmp_path))

    def present(record):
        return present_result_record(store, record, current_structure_id=store.state_for_result(record).structure_id,
                                     current_state_id=record.input_state_id)

    result, old_value, manifest = capture()
    old_record = None
    if not tracked:
        outputs = replace(manifest.outputs,
            members=(*manifest.outputs.members, FileEntry(tmp_path / "other.dat", availability_state="failed")),
            failed_declarations=(("output", FileEntry(tmp_path / "spectra", kind="tree",
                availability_state="failed", availability_message="Cannot read subtree")),))
        result.file_manifest = replace(manifest, outputs=outputs)
        old_record = adopt(LoadedResult(result))
        presentation = present(old_record)
        assert "other.dat: File collection failed" in presentation.file_warning
        assert "spectra: Cannot read subtree" in presentation.file_warning
        assert presentation.values[0].warning is None and "open" in presentation.values[0].actions
    if replacement:
        path.write_text("@type xy\n0 999\n&\n" if tracked else "new current contents")
    else:
        path.unlink()
    if tracked:
        potential.write_text("new potential")
        loaded = load_result(result, fallback_directory=None)
        assert loaded.atoms is None and isinstance(loaded.potential_error, OSError)
        record = adopt(loaded)
        assert record.files is result.run_record.files
        assert record.output_version == manifest.outputs.stdout.version
        assert result.files["potential"].recorded_version == manifest.outputs.members[2].version
        assert old_value.recorded_version == manifest.outputs.members[1].version
        return

    if replacement:
        new_result, new_value, _ = capture()
        new, = present(adopt(LoadedResult(new_result))).values
        assert new.value is new_value and new.warning is None and "open" in new.actions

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
