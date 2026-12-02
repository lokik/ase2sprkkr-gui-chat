from __future__ import annotations



from ase import Atoms
from ase2sprkkr import InputParameters
from types import SimpleNamespace
import pytest
from kkrunner import ExecutionOutcome, ExecutionSpec

from ase2sprkkr_gui.gui.application import sprkkr_execution as execution_module
from ase2sprkkr_gui.gui.application.execution_cancellation import ExecutionCancelled
from ase2sprkkr_gui.gui.application.sprkkr_execution import SprkkrExecution
from ase2sprkkr_gui.gui.application.workspace_controller import CalculationRequest


class _Cancellation:
    def __init__(self, *, requested: bool = False, register: bool = True):
        self.requested = requested
        self._register = register
        self.runner = None

    def register(self, runner):
        self.runner = runner
        return self._register and not self.requested


@pytest.mark.parametrize("code", [1, None, 0])
def test_raw_execution_outcome_is_reported_before_result_loading(monkeypatch, tmp_path, code):
    outcome = ExecutionOutcome(
        output_file=str(tmp_path / "Fe_SCF.out"),
        error_file=str(tmp_path / "Fe_SCF.out.err"),
        return_code=code,
    )
    runner = SimpleNamespace(record=None, wait=lambda: outcome, id="failed-run", failure_message="Native execution stopped")
    statuses = []
    execution = SprkkrExecution(_request(tmp_path), _Cancellation(), status=statuses.append)
    monkeypatch.setattr(execution, "_calculator", lambda: object())
    monkeypatch.setattr(execution, "_submit", lambda _calculator: runner)

    def forbid_load(*_args, **_kwargs):
        raise AssertionError("Raw execution diagnostics must not be adopted as TaskResult")

    monkeypatch.setattr(execution_module, "load_result", forbid_load)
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
    manifest = FileManifest(input_versions=source.versions)
    request = CalculationRequest(
        Atoms("Cu"), parameters, str(tmp_path), None, None,
        potential=False, file_source=source,
    )
    execution = SprkkrExecution(request, _Cancellation())
    launched = []

    def submit(*, validate_inputs):
        validate_inputs(manifest)
        launched.append(True)

    monkeypatch.setattr(
        execution, "_create_runner", lambda _calculator: SimpleNamespace(record=None, submit=submit),
    )
    execution._submit(object())
    assert set(execution._file_backed_input.atoms.get_chemical_symbols()) == {"Fe"}
    assert execution._file_backed_input.input_versions == source.versions

    path.write_text("changed after staging")
    with pytest.raises(SubmissionNotStarted, match="does not match the launch input"):
        execution._submit(object())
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
    execution._validate_file_input(FileManifest(input_versions=source.versions))
    assert execution._file_backed_input.input_versions == source.versions
    assert execution._file_backed_input.potential_version.path == tmp_path / "cluster.pot"
    with pytest.raises(SubmissionNotStarted, match="does not match the launch input"):
        execution._validate_file_input(FileManifest(input_versions=(source.versions[0],)))

    # The source may remain unchanged locally while the remote staging target
    # contains different bytes (for example under a CHANGED synchronization policy).
    from kkrunner.files import FileVersion
    different_staged_cluster = FileVersion(
        source.versions[1].path, fingerprint=None, digest="0" * 64,
    )
    assert source.versions[1].is_current()
    with pytest.raises(SubmissionNotStarted, match="does not match the launch input"):
        execution._validate_file_input(
            FileManifest(input_versions=(source.versions[0], different_staged_cluster)),
        )




def test_embedded_source_round_trips_through_backend_file_manifest(tmp_path, native_embedded_potentials):
    """Real calculator execution spec stages both potential files unchanged."""
    from dataclasses import replace
    from ase2sprkkr import InputParameters, SPRKKR
    from ase2sprkkr.sprkkr.input_sources import load_existing_potential_input
    from ase2sprkkr.sprkkr.profile import SPRKKRProfile
    from kkrunner.client import EndpointClient
    from kkrunner.files import FileManifest
    from kkrunner.runs.files import snapshot_file_entries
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
            executor=EndpointClient(),
        )
        # This comes from the actual SPRKKR -> KKRunner execution spec, not
        # a test-authored SimpleNamespace with manually selected input paths.
        manifest = FileManifest.from_spec(runner.spec)
        for expected in source.versions:
            assert str(expected.path) in manifest.input_files

        staged = replace(
            manifest, input_versions=snapshot_file_entries(manifest.input_entries),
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
        if runner is None:
            prepared.close()
        else:
            runner.close()


@pytest.mark.parametrize("project_id", [None, "project-17", "standalone"])
@pytest.mark.parametrize("clear_cache", [False, True])
def test_execution_passes_profile_and_launch_context_to_backend(monkeypatch, tmp_path, project_id, clear_cache):
    from kkrunner import MemoryRunStore, RunManager
    manager = RunManager(MemoryRunStore())
    bound_manager = object()
    project_ids = []
    captured = {}
    backend_result, loaded_result = object(), object()

    class Manager:
        def for_project(self, selected):
            project_ids.append(selected)
            return bound_manager

    class Runner:
        record = None
        id = "run-1"

        def submit(self):
            pass

        def wait(self):
            return backend_result

    class Calculator:
        def create_run(self, **kwargs):
            captured.update(kwargs)
            return Runner()

    def make_calculator(*, profile):
        assert profile == "cluster"
        return Calculator()

    def load_result(result, *, fallback_directory, persistent_ref):
        assert result is backend_result
        assert fallback_directory == str(tmp_path)
        assert persistent_ref == ("run-1" if selected else None)
        return loaded_result

    monkeypatch.setattr(execution_module, "SPRKKR", make_calculator)
    monkeypatch.setattr(execution_module, "load_result", load_result)
    standalone = project_id == "standalone"
    selected = None if standalone else project_id
    execution = SprkkrExecution(
        _request(tmp_path, clear_cache=clear_cache), _Cancellation(),
        profile_name="cluster",
        execution_manager=None if standalone else Manager() if selected else manager,
        project_id=selected,
    )
    assert execution.run() is loaded_result
    assert captured["project"] is (None if standalone else bound_manager if selected else manager)
    assert project_ids == ([selected] if selected else [])
    assert captured["print_output"] is False
    assert captured["empty_spheres"] is False
    assert captured["clear_cache"] is clear_cache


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


@pytest.mark.parametrize("before_registration", [True, False])
def test_cancellation_before_or_during_submission_is_handled_once(monkeypatch, tmp_path, before_registration):
    cancellation = _Cancellation(requested=before_registration)
    events = []

    class Runner:
        record = None

        def submit(self):
            events.append("submit")
            cancellation.requested = True
            self.cancel()

        def cancel(self):
            events.append("cancel")

        def wait(self):
            events.append("wait")

    class Calculator:
        def create_run(self, **_kwargs):
            return Runner()

    execution = SprkkrExecution(_request(tmp_path), cancellation)
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    with pytest.raises(ExecutionCancelled):
        execution.run()
    assert events == (["cancel"] if before_registration else ["submit", "cancel", "wait"])


@pytest.mark.parametrize("broken_observer", [False, True])
def test_execution_notifies_authoritative_records_even_if_observer_fails(
    monkeypatch, tmp_path, broken_observer,
):
    changes = []

    from kkrunner import MemoryRunStore, RunManager, RunState
    manager = RunManager(MemoryRunStore())

    class Runner:
        record = manager.new_record(directory=tmp_path)
        id = record.id

        def submit(self):
            self.record = manager.transition(self.record, state=RunState.RUNNING)

        def wait(self):
            self.record = manager.transition(self.record, state=RunState.FINISHED)
            return object()

    class Calculator:
        def create_run(self, **_kwargs):
            return Runner()

    def observer(record):
        changes.append(record)
        if broken_observer:
            raise RuntimeError("observer failure")

    execution = SprkkrExecution(
        _request(tmp_path), _Cancellation(), persistent_job_changed=observer,
    )
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    monkeypatch.setattr(execution_module, "load_result", lambda *_args, **_kwargs: object())

    assert execution.run() is not None

    assert [record.state for record in changes] == [RunState.RUNNING, RunState.FINISHED]
    assert all(record.store is manager.store for record in changes)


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

    execution = SprkkrExecution(_request(tmp_path, restart_scf=True), _Cancellation())
    monkeypatch.setattr(execution, "_calculator", lambda: Calculator())
    assert execution.prepare_files() == ("parameters", "input.inp", "host.pot", None)
    assert captured["directory"] == str(tmp_path)
    assert captured["empty_spheres"] is False
    assert captured["restart_scf"] is True
    assert captured["output_file"] is False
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
        spec = ExecutionSpec(
            argv=("unused-test-executable",),
            directory=str(tmp_path),
            input_file=str(tmp_path / "Fe_SCF.inp"),
        )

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


