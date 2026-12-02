"""Result-file freshness checks for persistent calculation history."""
from __future__ import annotations

from dataclasses import replace
from kkrunner import RunFileState, RunState
from kkrunner.runs import RunRecord
from kkrunner.files import FileManifest, OutputFiles
from kkrunner.targets import LocalTarget

from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJob


def _record(*, result_files=None):
    record = RunRecord.new(
        directory="/tmp/calc",
        target=LocalTarget(), files=result_files or FileManifest(),
        metadata={"ase2sprkkr": {"task": "DOS", "dataset": "Fe-DOS"}},
    )
    return replace(record, state=RunState.FINISHED,
                   file_state=RunFileState.DONE, return_code=0)



def test_gui_adoption_preserves_historical_auxiliary_file_identity(tmp_path):
    from ase2sprkkr.outputs.task_result import TaskResult
    from kkrunner.files import FileEntry, FileManifest, FileVersion

    from ase2sprkkr_gui.gui.application.result_loading import load_result
    from ase2sprkkr_gui.gui.application.result_store import ResultStore

    output, auxiliary, potential = (tmp_path / name for name in ("run.out", "curve.agr", "run.pot"))
    output.write_text("old OUT")
    auxiliary.write_text("@type xy\n0 1\n&\n")
    potential.write_text("old potential")
    versions = tuple(FileVersion.capture(path, strict=True)
                     for path in (output, auxiliary, potential))
    result = TaskResult(None, None, str(tmp_path), output_file=str(output), task_name="DOS")
    result.files.add_file("curve", str(auxiliary), "agr")
    result.files.add_file("potential", str(potential))
    result.run_record = _record(result_files=FileManifest(
        outputs=OutputFiles(
            declarations=None,
            members=(FileEntry(output, version=versions[0]),
                     FileEntry(auxiliary, version=versions[1]),
                     FileEntry(potential, version=versions[2])),
            stdout_index=0, captured_at="2026-11-16T00:00:00+00:00",
        ),
    ))
    auxiliary.write_text("@type xy\n0 999\n&\n")
    potential.write_text("new potential")

    loaded = load_result(result, fallback_directory=None)
    assert loaded.atoms is None
    assert isinstance(loaded.potential_error, OSError)
    record = ResultStore().add_result(
        result, input_state_id=None, input_parameters=None,
        directory=str(tmp_path), output_path=output,
    )
    assert record.output_version == versions[0]
    assert record.files is result.run_record.files
    assert result.files["curve"].recorded_version == versions[1]
    assert result.files["potential"].recorded_version == versions[2]
    assert result.files["curve"].recorded_version.state(auxiliary).value == "overwritten"
    assert result.files["curve"].actions() == ("open_unverified", "open_directory", "plot_unverified")


def test_unavailable_execution_keeps_local_history_visible(tmp_path):
    from dataclasses import replace

    from kkrunner.backends import BackendConfig
    from kkrunner.targets import target_from_dict

    record = _record()
    record = replace(
        record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
        execution=replace(record.execution, backend=BackendConfig("unknown-backend"),
                          target=target_from_dict({"kind": "unknown-connection", "host": "old-host"}),
                          backend_id="saved-id"),
    )
    job = PersistentJob.from_run_record(record)
    assert not job.attachable
    assert not job.cancelable
    assert "unavailable" in job.target

