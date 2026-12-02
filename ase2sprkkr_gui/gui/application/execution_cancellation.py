"""Thread-safe cancellation contract shared by backend execution services."""
from __future__ import annotations

import asyncio
from threading import Lock
from typing import Any, Protocol

from kkrunner import ExecutionOutcome, Run, RunState


class ExecutionCancelled(Exception):
    """Execution was cancelled before a result could be delivered."""


class Cancellation(Protocol):
    """Cancellation state required by backend execution services."""

    @property
    def requested(self) -> bool: ...

    def register(self, runner: Run) -> bool: ...


def register_runner(cancellation: Cancellation, runner: Run) -> None:
    """Register a runner or release it if the worker will not submit it."""
    if cancellation.register(runner):
        return
    runner.close()
    raise ExecutionCancelled


def wait_for_runner(cancellation: Cancellation, runner: Run, operation=None) -> Any:
    """Wait for an interpreted result, reporting raw failures before adoption."""
    try:
        result = runner.wait() if operation is None else operation()
    except asyncio.CancelledError as exc:
        raise ExecutionCancelled from exc
    if isinstance(result, ExecutionOutcome):
        if result.state == RunState.CANCELLED or (
            cancellation.requested and not result.state.is_terminal
        ):
            raise ExecutionCancelled
        # No parsed task result is available for this execution.
        # Their raw facts are diagnostics, not a result the workspace can adopt.
        code = result.return_code
        message = (
            f"SPR-KKR execution failed (exit code {code})." if code not in (None, 0)
            else "SPR-KKR execution ended without a parsed calculation result."
        )
        reason = runner.record.message
        if reason:
            message += f"\n{reason}"
        for label, path in (("Output", result.output_file), ("Error output", result.error_file)):
            if path is not None:
                message += f"\n{label}: {path}"
        raise RuntimeError(message)
    return result


class RunCancellation:
    """Bridge a cancellation request to a runner that may not exist yet."""

    def __init__(self, *, observation_only: bool = False) -> None:
        self._observation_only = observation_only
        self._lock = Lock()
        self._requested = False
        self._runner: Run | None = None

    @property
    def requested(self) -> bool:
        with self._lock:
            return self._requested

    @property
    def observation_only(self) -> bool:
        with self._lock:
            return self._observation_only

    @property
    def runner(self) -> Any | None:
        with self._lock:
            return self._runner

    def register(self, runner: Run) -> bool:
        """Register the runner unless cancellation was already requested."""
        with self._lock:
            if self._requested:
                return False
            self._runner = runner
            return True

    def request(self, *, shutdown=False):
        """Latch withdrawal before registration, or return the runner operation.

        The caller owns execution of the returned operation. A native cancel
        request alone does not withdraw the result or establish cancellation.
        """
        with self._lock:
            runner = self._runner
            if runner is None:
                self._requested = True
                return None
            if shutdown and runner.detached:
                self._observation_only = True
            if self._observation_only:
                return self._stop_observation
            return runner.cancel

    def _stop_observation(self) -> None:
        # Record withdrawal before invoking the runner: its observer may
        # return an active outcome before stop_observation() returns.
        with self._lock:
            self._requested = True
            runner = self._runner
        try:
            runner.stop_observation()
        except BaseException:
            with self._lock:
                self._requested = False
            raise
