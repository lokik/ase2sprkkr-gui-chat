from __future__ import annotations

import pytest

from ase2sprkkr_gui.gui.application.attached_run_execution import AttachedRunExecution
from ase2sprkkr_gui.gui.application.execution_cancellation import ExecutionCancelled, RunCancellation


class _Source:
    def __init__(self, runner):
        self.runner = runner
        self.calls = []
        self.changed = []

    def job_changed(self, job_id):
        self.changed.append(job_id)

    def attach(self, job_id, *, output_listener):
        self.calls.append(job_id)
        output_listener("replayed\n", "out")
        return self.runner


def test_attached_execution_honors_cancellation_before_registration():
    events = []

    class Runner:
        def wait(self):
            raise AssertionError("An abandoned attachment must not start observation")

        def close(self):
            events.append("close")

        def cancel(self):
            raise AssertionError("An attached observer must not kill the job")

    cancellation = RunCancellation(observation_only=True)
    source = _Source(Runner())
    attach = source.attach

    def request_during_attach(*args, **kwargs):
        runner = attach(*args, **kwargs)
        cancellation.request()
        return runner

    source.attach = request_during_attach
    with pytest.raises(ExecutionCancelled):
        AttachedRunExecution(source, "run-1", cancellation).run()

    assert events == ["close"]
    assert source.changed == ["run-1"]


@pytest.mark.parametrize("failure", ["attach", "wait", "cancelled"])
def test_attached_execution_distinguishes_backend_failure_from_cancellation(failure):
    cancellation = RunCancellation(observation_only=True)

    class Runner:
        def wait(self):
            if failure == "cancelled":
                cancellation.request()()
            raise RuntimeError("backend failed")

        def stop_observation(self):
            pass

    source = _Source(Runner())
    if failure == "attach":
        def attach(*args, **kwargs):
            raise OSError("connection lost")
        source.attach = attach
    error, message = {
        "attach": (OSError, "connection lost"),
        "wait": (RuntimeError, "backend failed"),
        "cancelled": (RuntimeError, "backend failed"),
    }[failure]
    with pytest.raises(error, match=message):
        AttachedRunExecution(source, "run-1", cancellation).run()
    assert source.changed == ["run-1"]


@pytest.mark.parametrize("files_only", [False, True])
def test_pre_cancelled_worker_does_not_open_or_refresh_run(files_only):
    source = _Source(None)

    def unexpected(*args, **kwargs):
        pytest.fail("A stopped worker must not acquire file or observation ownership")

    source.attach = source.finish_files = source.job_changed = unexpected
    if files_only:
        result, calls = object(), []
        source.finish_files = lambda job_id: calls.append(job_id) or result
        cancellation = RunCancellation(observation_only=True)
        assert AttachedRunExecution(source, "run-1", cancellation, files_only=True).run() is result
        assert calls == ["run-1"] and cancellation.runner is None
        source.finish_files = unexpected
    cancellation = RunCancellation(observation_only=True)
    cancellation.request()
    with pytest.raises(ExecutionCancelled):
        AttachedRunExecution(source, "run-1", cancellation, files_only=files_only).run()
