from __future__ import annotations

from ase2sprkkr_gui.gui.application.execution_cancellation import RunCancellation


def test_native_cancel_is_a_caller_owned_operation_not_a_confirmed_outcome():
    calls = []

    class Runner:
        def cancel(self):
            calls.append("cancel")

    cancellation = RunCancellation()
    assert cancellation.register(Runner())
    operation = cancellation.request()
    assert not calls and not cancellation.requested
    operation()
    assert calls == ["cancel"] and not cancellation.requested


def test_cancellation_requested_before_runner_registration_is_latched():
    cancellation = RunCancellation()

    cancellation.request()

    assert cancellation.requested
    assert not cancellation.register(object())
    assert cancellation.runner is None


def test_observation_stop_never_cancels_underlying_job():
    detached = []

    class Runner:
        def cancel(self):
            raise AssertionError("An attached monitor cannot cancel its job")

        def stop_observation(self):
            detached.append(True)

    cancellation = RunCancellation(observation_only=True)
    assert cancellation.register(Runner())
    cancellation.request()()
    assert detached == [True]
    assert cancellation.requested


def test_failed_observation_stop_can_be_retried():
    import pytest

    class Runner:
        detached = True
        attempts = 0

        def stop_observation(self):
            self.attempts += 1
            if self.attempts == 1:
                raise OSError("stop failed")

    runner = Runner()
    cancellation = RunCancellation()
    assert cancellation.register(runner)
    with pytest.raises(OSError):
        cancellation.request(shutdown=True)()
    assert not cancellation.requested
    cancellation.request()()
    assert runner.attempts == 2
    assert cancellation.requested
