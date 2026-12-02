from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ase import Atoms
from ase2sprkkr import InputParameters
from types import SimpleNamespace
import pytest
from dataclasses import replace
from kkrunner import ExecutionOutcome, RunFileState
from kkrunner.files import FileEntry, FileManifest, FileVersion
from kkrunner.runs import RunRecord

from ase2sprkkr_gui.gui.application import sprkkr_execution as execution_module
from ase2sprkkr_gui.gui.application.execution_cancellation import ExecutionCancelled
from ase2sprkkr_gui.gui.application.sprkkr_execution import SprkkrExecution
from ase2sprkkr_gui.gui.application.workspace_controller import CalculationRequest


def _manifest_with_input_versions(versions):
    return FileManifest(input_declarations=None, input_members=tuple(FileEntry(path, version=version) for path, version in versions))


class _Cancellation:
    def __init__(self, *, requested: bool = False, register: bool = True):
        self.requested = requested
        self._register = register
        self.runner = None

    def register(self, runner):
        self.runner = runner
        return self._register and not self.requested


@pytest.mark.parametrize("state, code, withdrawn", [
    ("failed", 1, False), ("failed", None, False), ("failed", 0, False),
    ("cancelled", 1, False), ("unknown", None, True),
    ("unknown", None, False), ("failed", 1, True),
])
def test_raw_execution_outcome_is_reported_before_result_loading(monkeypatch, tmp_path, state, code, withdrawn):
    from kkrunner import RunState
    from kkrunner.files.availability import capture_local_manifest

    stdout = tmp_path / "Fe_SCF.out"
    stderr = tmp_path / "Fe_SCF.out.err"
    stdout.write_text("partial output")
    stderr.write_text("native diagnostics")
    files = capture_local_manifest(FileManifest.from_declarations(output_file=stdout, error_file=stderr))
    outcome = ExecutionOutcome(files=files, return_code=code, state=RunState(state))
    cancellation = _Cancellation()

    def run(**kwargs):
        cancellation.requested = withdrawn
        return outcome

    runner = SimpleNamespace(record=SimpleNamespace(message="Native execution stopped"), run=run, id="failed-run")
    statuses = []
    execution = SprkkrExecution(_request(tmp_path), cancellation, status=statuses.append)
    monkeypatch.setattr(execution, "_calculator", lambda: object())
    monkeypatch.setattr(execution, "_create_runner", lambda _calculator: runner)

    def forbid_load(*_args, **_kwargs):
        raise AssertionError("Raw execution diagnostics must not be adopted as TaskResult")

    monkeypatch.setattr(execution_module, "load_result", forbid_load)
    if state == "cancelled" or (state == "unknown" and withdrawn):
        with pytest.raises(ExecutionCancelled):
            execution.run()
        return
    with pytest.raises(RuntimeError) as caught:
        execution.run()
    message = str(caught.value)
    assert "Native execution stopped" in message
    assert str(outcome.output_file) in message
    assert str(outcome.error_file) in message
    if code == 1:
        assert "exit code 1" in message
    assert "Loading result…" not in statuses
    assert "Finished" not in statuses


def _request(tmp_path, *, restart_scf: bool = False, clear_cache: bool = False) -> CalculationRequest:
    return CalculationRequest(
        atoms=Atoms("Fe"),
        input_parameters=InputParameters.for_task("SCF"),
        directory=str(tmp_path),
        structure_id=1,
        state_id=1,
        restart_scf=restart_scf,
        clear_cache=clear_cache,
    )


def test_file_based_submission_uses_geometry_from_validated_launch_files(tmp_path, monkeypatch):
    from pathlib import Path
    from shutil import copyfile

    import ase2sprkkr
    from ase2sprkkr import InputParameters
    from ase2sprkkr.sprkkr.input_sources import load_existing_potential_input
    from kkrunner.backends.contracts import SubmissionNotStarted
    from kkrunner.files import FileManifest

    path = tmp_path / "host.pot"
    examples = Path(ase2sprkkr.__file__).parent / "potentials" / "examples"
    copyfile(examples / "Fe3CoFe3.host.pot", path)
    parameters = InputParameters.for_task("SCF")
    parameters.CONTROL.POTFIL = str(path)
    source = load_existing_potential_input(parameters, tmp_path)
    manifest = _manifest_with_input_versions(source.versions)
    request = CalculationRequest(
        Atoms("Cu"), parameters, str(tmp_path), None, None,
        potential=False, file_source=source,
    )
    execution = SprkkrExecution(request, _Cancellation())
    launched = []

    def run(*, validate_inputs, on_submitted):
        validate_inputs(manifest)
        launched.append(True)
        return object()

    monkeypatch.setattr(
        execution, "_create_runner", lambda _calculator: SimpleNamespace(record=None, run=run),
    )
    execution._execute(object())
    assert set(execution._file_backed_input.atoms.get_chemical_symbols()) == {"Fe"}
    assert execution._file_backed_input.input_versions == source.versions

    path.write_text("changed after staging")
    with pytest.raises(SubmissionNotStarted, match="does not match the launch input"):
        execution._execute(object())
    assert launched == [True]


def test_embedded_submission_keeps_both_input_versions(tmp_path, native_embedded_potentials):
    from ase2sprkkr import InputParameters
    from ase2sprkkr.sprkkr.input_sources import load_existing_potential_input
    from kkrunner.backends.contracts import SubmissionNotStarted
    from kkrunner.files import FileManifest

    params = InputParameters.for_task("DOS")
    params.CONTROL.CLUTYPE = "embedded"
    params.CONTROL.POTFIL = "host.pot"
    params.CONTROL.POTFIL_CLU = "cluster.pot"
    source = load_existing_potential_input(params, tmp_path)
    request = CalculationRequest(
        source.potential.atoms, source.parameters, str(tmp_path), None, None,
        potential=False, file_source=source,
    )
    execution = SprkkrExecution(request, _Cancellation())
    execution._validate_file_input(_manifest_with_input_versions(source.versions))
    assert execution._file_backed_input.input_versions == source.versions
    assert execution._file_backed_input.input_versions[-1][0] == tmp_path / "cluster.pot"
    with pytest.raises(SubmissionNotStarted, match="does not match the launch input"):
        execution._validate_file_input(_manifest_with_input_versions((source.versions[0],)))

    # The source may remain unchanged locally while the remote staging target
    # contains different bytes (for example under a CHANGED synchronization policy).
    from kkrunner.files import FileVersion
    path, version = source.versions[1]
    different_staged_cluster = (path, FileVersion(fingerprint=None, digest="0" * 64))
    assert version.is_current(path)
    with pytest.raises(SubmissionNotStarted, match="does not match the launch input"):
        execution._validate_file_input(
            _manifest_with_input_versions((source.versions[0], different_staged_cluster)),
        )




def test_embedded_source_round_trips_through_backend_file_manifest(tmp_path, native_embedded_potentials):
    """Real calculator execution spec stages both potential files unchanged."""
    from dataclasses import replace
    from ase2sprkkr import InputParameters, SPRKKR
    from ase2sprkkr.sprkkr.input_sources import load_existing_potential_input
    from ase2sprkkr.sprkkr.profile import SPRKKRProfile
    from kkrunner.files import FileManifest
    from kkrunner.backends.contracts import SubmissionNotStarted

    parameters = InputParameters.for_task("DOS")
    parameters.CONTROL.CLUTYPE = "embedded"
    parameters.CONTROL.POTFIL = "host.pot"
    parameters.CONTROL.POTFIL_CLU = "cluster.pot"
    source = load_existing_potential_input(parameters, tmp_path)

    calculator = SPRKKR(profile=SPRKKRProfile(mpi=False))
    prepared = calculator.prepare(
        atoms=source.potential.atoms,
        input_parameters=source.parameters, potential=False,
        directory=tmp_path, input_file="dos.inp", output_file=False,
        empty_spheres=False,
    )
    runner = None
    try:
        runner = prepared.create_run(
            result_context=calculator, profile=calculator.profile,
        )
        # This comes from the actual SPRKKR -> KKRunner execution spec, not
        # a test-authored SimpleNamespace with manually selected input paths.
        manifest = runner.spec.files
        for path, _version in source.versions:
            assert str(path) in {entry.local_path for entry in manifest.inputs}

        staged = replace(
            manifest, input_declarations=None, input_members=tuple(
                replace(entry, version=FileVersion.capture(entry.local_path, require_digest=True))
                for entry in manifest.inputs if entry.local_path is not None
            ),
        )
        request = CalculationRequest(
            source.potential.atoms, source.parameters, str(tmp_path),
            None, None, potential=False, file_source=source,
        )
        execution = SprkkrExecution(request, _Cancellation())
        execution._validate_file_input(staged)
        assert execution._file_backed_input.input_versions == source.versions

        (tmp_path / "host.pot").write_text("overwritten after staging")
        with pytest.raises(SubmissionNotStarted, match="does not match the launch input"):
            execution._validate_file_input(staged)
    finally:
        if runner is not None:
            runner.close()
        prepared.close()


def test_execution_constructs_sprkkr_with_selected_profile(monkeypatch, tmp_path):
    captured = {}

    class Calculator:
        def create_run(self, **_kwargs):
            return Runner()

    class Runner:
        record = None
        id = "run-1"

        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):
            pass

        def wait(self):
            return object()

    def make_calculator(*, profile):
        captured["profile"] = profile
        return Calculator()

    monkeypatch.setattr(execution_module, "SPRKKR", make_calculator)
    monkeypatch.setattr(execution_module, "load_result", lambda *_args, **_kwargs: object())

    SprkkrExecution(
        _request(tmp_path),
        _Cancellation(),
        profile_name="cluster",
    ).run()

    assert captured == {"profile": "cluster"}


def test_execution_retains_request_structure_without_copying(monkeypatch, tmp_path):
    request = _request(tmp_path)

    def forbid_copy():
        raise AssertionError("Execution must use the authoritative structure as is")

    monkeypatch.setattr(request.atoms, "copy", forbid_copy)
    execution = SprkkrExecution(request, _Cancellation())
    assert execution.request is request
    captured = []

    class Calculator:
        def create_run(self, **kwargs):
            captured.append(kwargs["atoms"])
            return object()

        def save_input(self, **kwargs):
            captured.append(kwargs["atoms"])
            return object()

    calculator = Calculator()
    monkeypatch.setattr(execution, "_calculator", lambda: calculator)
    execution._create_runner(calculator)
    execution.prepare_files()
    assert all(atoms is request.atoms for atoms in captured)


def test_execution_requests_persistent_backend_run(monkeypatch, tmp_path):
    captured = {}

    class Runner:
        record = None
        id = "run-1"

        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):
            pass

        def wait(self):
            return object()

    class Calculator:
        def create_run(self, **kwargs):
            captured.update(kwargs)
            return Runner()

    execution = SprkkrExecution(_request(tmp_path, clear_cache=True), _Cancellation())
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    monkeypatch.setattr(execution_module, "load_result", lambda *_args, **_kwargs: object())

    execution.run()

    assert captured["project"] is None
    assert captured["print_output"] is False
    assert captured["empty_spheres"] is False
    assert captured["clear_cache"] is True


def test_execution_passes_manager_and_project_separately(monkeypatch, tmp_path):
    captured = {}
    manager = object()

    class Runner:
        id = "run-1"
        record = SimpleNamespace(
            execution=SimpleNamespace(
                target=SimpleNamespace(is_local=True, host=None)
            )
        )

        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):
            pass

        def wait(self):
            return object()

    class Calculator:
        def create_run(self, **kwargs):
            captured.update(kwargs)
            return Runner()

    execution = SprkkrExecution(
        _request(tmp_path),
        _Cancellation(),
        execution_manager=manager,
        project_id="project-17",
    )
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    monkeypatch.setattr(execution_module, "load_result", lambda *_args, **_kwargs: object())

    execution.run()

    assert captured["project"] == "project-17"
    assert captured["execution_manager"] is manager


def test_cancel_before_registration_never_submits(monkeypatch, tmp_path):
    cancellation = _Cancellation(requested=True)
    events = []

    class Runner:
        record = None
        def cancel(self):
            events.append("cancel")

        def close(self):
            events.append("close")

        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):  # pragma: no cover - contract forbids this
            events.append("submit")

    class Calculator:
        def create_run(self, **_kwargs):
            return Runner()

    execution = SprkkrExecution(_request(tmp_path), cancellation)
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())

    try:
        execution.run()
    except ExecutionCancelled:
        pass
    else:  # pragma: no cover - assertion helper
        raise AssertionError("cancelled execution must not continue")

    assert events == ["close"]


def test_cancel_racing_with_submit_is_not_cancelled_twice(monkeypatch, tmp_path):
    cancellation = _Cancellation()
    events = []

    class Runner:
        record = None
        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):
            events.append("submit")
            self.cancel()

        def cancel(self):
            events.append("cancel")

        def wait(self):
            from asyncio import CancelledError
            events.append("wait")
            raise CancelledError

    class Calculator:
        def create_run(self, **_kwargs):
            return Runner()

    execution = SprkkrExecution(_request(tmp_path), cancellation)
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())

    try:
        execution.run()
    except ExecutionCancelled:
        pass
    else:  # pragma: no cover - assertion helper
        raise AssertionError("cancelled execution must not continue")

    assert events == ["submit", "cancel", "wait"]


def test_persistent_reference_is_forwarded_to_result_loader(monkeypatch, tmp_path):
    backend_result = object()
    loaded_result = object()
    calls = []

    class Runner:
        record = None
        id = "persistent-run-42"

        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):
            pass

        def wait(self):
            return backend_result

    class Calculator:
        def create_run(self, **_kwargs):
            return Runner()

    def load_result(result, *, fallback_directory, persistent_ref):
        calls.append((result, fallback_directory, persistent_ref))
        return loaded_result

    execution = SprkkrExecution(_request(tmp_path), _Cancellation())
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    monkeypatch.setattr(execution_module, "load_result", load_result)

    assert execution.run() is loaded_result
    assert calls == [(backend_result, str(tmp_path), None)]


def test_execution_notifies_persistent_job_id_after_submit_and_completion(
    monkeypatch, tmp_path
):
    changes = []

    from kkrunner import MemoryRunStore, RunManager, RunState
    manager = RunManager(MemoryRunStore())

    class Runner:
        record = RunRecord.new(directory=tmp_path)
        id = record.id

        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):
            self.record = manager.store.save(replace(self.record, state=RunState.RUNNING,
                                                     file_state=RunFileState.WAITING))

        def wait(self):
            self.record = manager.store.update(
                self.record, lambda current: replace(
                    current, state=RunState.FINISHED, file_state=RunFileState.DONE,
                ),
            )
            return object()

    class Calculator:
        def create_run(self, **_kwargs):
            return Runner()

    execution = SprkkrExecution(
        _request(tmp_path),
        _Cancellation(),
        persistent_job_changed=changes.append,
    )
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    monkeypatch.setattr(execution_module, "load_result", lambda *_args, **_kwargs: object())

    execution.run()

    assert [record.state for record in changes] == [RunState.RUNNING, RunState.FINISHED]


def test_persistent_job_observer_failure_does_not_fail_calculation(
    monkeypatch, tmp_path
):
    from kkrunner import MemoryRunStore, RunManager, RunState
    manager = RunManager(MemoryRunStore())

    class Runner:
        record = RunRecord.new(directory=tmp_path)
        id = record.id

        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):
            self.record = manager.store.save(replace(self.record, state=RunState.RUNNING,
                                                     file_state=RunFileState.WAITING))

        def wait(self):
            self.record = manager.store.update(
                self.record, lambda current: replace(
                    current, state=RunState.FINISHED, file_state=RunFileState.DONE,
                ),
            )
            return object()

    class Calculator:
        def create_run(self, **_kwargs):
            return Runner()

    def broken_observer(_job_id):
        raise RuntimeError("observer failure")

    execution = SprkkrExecution(
        _request(tmp_path),
        _Cancellation(),
        persistent_job_changed=broken_observer,
    )
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    monkeypatch.setattr(execution_module, "load_result", lambda *_args, **_kwargs: object())

    assert execution.run() is not None


def test_embedded_execution_uses_native_result_interpretation(
    monkeypatch, tmp_path
):
    from ase2sprkkr import SPRKKRAtoms

    host = Atoms("Cu", positions=[[0, 0, 0]], cell=[2, 2, 2], pbc=True)
    cluster = SPRKKRAtoms.from_embedding(
        host, [(0, (0, 0, 0), "Fe")]
    )
    request = CalculationRequest(
        atoms=cluster, input_parameters=InputParameters.for_task("SCF"), directory=str(tmp_path),
        structure_id=1, state_id=1,
    )
    calls = []

    class Runner:
        record = None
        id = "cluster-run"

        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):
            pass

        def wait(self):
            return object()

    class Calculator:
        def create_run(self, **kwargs):
            assert kwargs["atoms"].embedding_host is host
            assert kwargs["empty_spheres"] is False
            return Runner()

    execution = SprkkrExecution(request, _Cancellation())
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())

    def read_result(_result, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(execution_module, "load_result", read_result)
    execution.run()
    assert calls == [{"fallback_directory": str(tmp_path), "persistent_ref": None}]


def test_prepare_only_uses_save_input_without_creating_a_runner(monkeypatch, tmp_path):
    captured = {}

    class Calculator:
        def save_input(self, **kwargs):
            captured.update(kwargs)
            return ("parameters", "input.inp", "host.pot", None)

        def create_run(self, **kwargs):
            raise AssertionError("Preparing files must not launch a runner")

    from kkrunner import RunManager, RunStore

    manager = RunManager(RunStore(tmp_path / "history"))
    execution = SprkkrExecution(_request(tmp_path, restart_scf=True), _Cancellation(),
                                execution_manager=manager)
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    assert execution.prepare_files() == ("parameters", "input.inp", "host.pot", None)
    assert captured["directory"] == str(tmp_path)
    assert captured["empty_spheres"] is False
    assert captured["restart_scf"] is True
    assert captured["output_file"] is False
    assert captured["run_manager"] is manager
    assert captured["input_file"] == "%a_%T.inp"
    assert captured["potential_file"] == "%a.pot"


@pytest.mark.parametrize("failure_point", ["none", "submit", "wait"])
def test_submission_acknowledgement_precedes_completion_and_ignores_rejected_launches(
    monkeypatch, tmp_path, failure_point,
):
    """A confirmed backend submission saves inputs regardless of later outcome."""
    events = []

    class Runner:
        record = None
        files = FileManifest.from_declarations(input_file=tmp_path / "Fe_SCF.inp")

        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):
            events.append("submit")
            if failure_point == "submit":
                raise RuntimeError("submission rejected")

        def wait(self):
            events.append("wait")
            if failure_point == "wait":
                raise RuntimeError("calculation failed")
            return object()

    class Calculator:
        def create_run(self, **_kwargs):
            return Runner()

    execution = SprkkrExecution(
        _request(tmp_path), _Cancellation(),
        submitted=lambda path: events.append(("acknowledged", path)),
    )
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    monkeypatch.setattr(
        execution_module, "load_result",
        lambda *_args, **_kwargs: events.append("loaded") or object(),
    )
    if failure_point == "none":
        execution.run()
        assert events == ["submit", ("acknowledged", str(tmp_path / "Fe_SCF.inp")), "wait", "loaded"]
    else:
        with pytest.raises(RuntimeError):
            execution.run()
        assert events == (
            ["submit"] if failure_point == "submit"
            else ["submit", ("acknowledged", str(tmp_path / "Fe_SCF.inp")), "wait"]
        )


def test_run_monitor_forwards_worker_submit_signal_on_gui_thread(tmp_path):
    from dataclasses import replace
    from ase2sprkkr import InputParameters
    from PyQt6.QtWidgets import QApplication
    from ase2sprkkr_gui.gui.dialogs.run_calculation import SprkkrRunWindow

    app = QApplication.instance() or QApplication([])
    observed = []
    window = SprkkrRunWindow(
        replace(_request(tmp_path), input_parameters=InputParameters.for_task("DOS")),
        on_submitted=lambda path: observed.append(path),
    )
    assert window._tabs.tabText(0) == "INFO"
    worker = window._worker_factory(window._cancellation)
    worker.submitted.emit(str(tmp_path / "Fe_SCF.inp"))
    app.processEvents()
    assert observed == [str(tmp_path / "Fe_SCF.inp")]
    window.close()


@pytest.mark.parametrize("clear_cache", [False, True])
def test_unassigned_gui_run_uses_session_manager(tmp_path, monkeypatch, clear_cache):
    from kkrunner import MemoryRunStore, RunManager
    manager = RunManager(MemoryRunStore())
    captured = {}

    class Runner:
        record = None
        id = "run-1"

        def run(self, *, validate_inputs=None, on_submitted=None):
            self.submit()
            if on_submitted is not None:
                on_submitted(self)
            return self.wait()

        def submit(self):
            pass

        def wait(self):
            return object()

    class Calculator:
        def create_run(self, **kwargs):
            captured.update(kwargs)
            return Runner()

    execution = SprkkrExecution(
        _request(tmp_path, clear_cache=clear_cache), _Cancellation(),
        execution_manager=manager,
    )
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    monkeypatch.setattr(execution_module, "load_result", lambda *_args, **_kwargs: object())
    execution.run()
    assert captured["project"] is None
    assert captured["execution_manager"] is manager
    assert captured["clear_cache"] is clear_cache


def test_execution_notifies_with_authoritative_run_record(tmp_path):
    from kkrunner import MemoryRunStore, RunManager
    manager = RunManager(MemoryRunStore())
    from kkrunner import RunState
    record = manager.store.save(replace(RunRecord.new(directory=tmp_path),
                                        state=RunState.RUNNING, file_state=RunFileState.WAITING))
    changes = []
    execution = SprkkrExecution(_request(tmp_path), _Cancellation(),
                                persistent_job_changed=changes.append)
    execution._notify_persistent_job_changed(SimpleNamespace(id=record.id, record=record))
    assert changes == [record]
    assert changes[0].store is manager.store
