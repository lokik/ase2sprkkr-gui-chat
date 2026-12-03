from __future__ import annotations

import pytest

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


@pytest.mark.parametrize("shutdown", [False, True])
def test_observation_stop_is_retryable_and_never_cancels_native_job(shutdown):
    class Runner:
        detached = True
        attempts = 0

        def cancel(self):
            pytest.fail("An attached monitor cannot cancel its job")

        def stop_observation(self):
            self.attempts += 1
            if self.attempts == 1:
                raise OSError("stop failed")

    runner = Runner()
    cancellation = RunCancellation(observation_only=not shutdown)
    assert cancellation.register(runner)
    with pytest.raises(OSError, match="stop failed"):
        cancellation.request(shutdown=shutdown)()
    assert not cancellation.requested
    cancellation.request()()
    assert runner.attempts == 2 and cancellation.requested
