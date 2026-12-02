"""Incomplete native output remains inspectable without inventing parsed data."""
from __future__ import annotations

from dataclasses import replace

import pytest
from kkrunner import RunFileState, RunManager, RunState, RunStore
from kkrunner.execution import FailurePhase
from kkrunner.files import FileManifest
from kkrunner.files.availability import capture_local_manifest
from kkrunner.runs import RunRecord

from ase2sprkkr.outputs import OutputOnlyResult
from ase2sprkkr_gui.gui.application.result_presentation import present_result


@pytest.fixture
def failed_run(tmp_path):
    output = tmp_path / "crashed.out"
    output.write_text("VERSION SPR-KKR\nSCF iteration 1\n", encoding="utf-8")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = RunRecord.new(
        directory=tmp_path, metadata={"ase2sprkkr": {"task": "SCF"}},
        files=capture_local_manifest(FileManifest.from_declarations(output_file=output)),
    )
    record = manager.store.save(replace(
        record, state=RunState.FAILED, file_state=RunFileState.DONE,
        failure_phase=FailurePhase.EXECUTION, return_code=139,
    ))
    return manager, record


def test_output_only_result_exposes_just_captured_output(failed_run, make_job_source, monkeypatch):
    manager, record = failed_run
    result = OutputOnlyResult(record, EOFError("Unexpected end of output"))

    def load_backend(owner, run_id, *, allow_unparsed=False):
        assert (owner, run_id, allow_unparsed) == (manager, record.id, True)
        return result

    monkeypatch.setattr("ase2sprkkr_gui.gui.application.persistent_jobs.load_project_result", load_backend)
    assert make_job_source(manager).load_result(record.id) is result
    assert result.task_name == "scf"
    assert result.return_code == 139
    assert not result.produces_potential
    assert result.input_parameters is None
    assert tuple(result.output_values) == ("output",)
    output = result.output_values["output"]
    assert str(output.path()) == record.files.outputs.stdout.local_path
    assert "open" in output.actions()
    assert "plot" not in output.actions()

    presentation = present_result(result)
    assert len(presentation.values) == 1
    assert presentation.values[0].name == "Output file"
    assert "captured output file only" in presentation.file_warning
    assert "Unexpected end of output" in presentation.file_warning


@pytest.mark.parametrize("error", [ValueError("Bug"), EOFError("Truncated")])
def test_persistent_source_does_not_translate_backend_errors(failed_run, make_job_source, monkeypatch, error):
    manager, record = failed_run

    def load_backend(_manager, _run_id, *, allow_unparsed=False):
        assert allow_unparsed
        raise error

    monkeypatch.setattr(
        "ase2sprkkr_gui.gui.application.persistent_jobs.load_project_result",
        load_backend,
    )
    with pytest.raises(type(error)) as caught:
        make_job_source(manager).load_result(record.id)
    assert caught.value is error
