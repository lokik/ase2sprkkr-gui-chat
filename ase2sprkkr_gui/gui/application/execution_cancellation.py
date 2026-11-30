"""Thread-safe cancellation contract shared by backend execution services."""
from __future__ import annotations

import asyncio
import logging
from threading import Lock, Thread
from typing import Any, Protocol

from kkrunner import ExecutionOutcome, Run


logger = logging.getLogger(__name__)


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
    try:
        runner.cancel()
    finally:
        # A prelaunch cancellation does not own application resources.
        runner.close()
    raise ExecutionCancelled


def wait_for_runner(cancellation: Cancellation, runner: Run, operation=None) -> Any:
    """Wait for an interpreted result, reporting raw failures before adoption."""
    try:
        result = runner.wait() if operation is None else operation()
    except asyncio.CancelledError as exc:
        raise ExecutionCancelled from exc
    except Exception as exc:
        if cancellation.requested:
            raise ExecutionCancelled from exc
        raise

    if cancellation.requested:
        raise ExecutionCancelled
    if isinstance(result, ExecutionOutcome):
        # No parsed task result is available for this execution.
        # Their raw facts are diagnostics, not a result the workspace can adopt.
        code = result.return_code
        message = (
            f"SPR-KKR execution failed (exit code {code})." if code not in (None, 0)
            else "SPR-KKR execution ended without a parsed calculation result."
        )
        reason = runner.failure_message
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

    def _cancel_runner(self, runner: Run) -> None:
        try:
            if self._observation_only:
                runner.stop_observation()
            else:
                runner.cancel()
        except Exception:  # noqa: BLE001 - backend observer/cancellation boundary
            logger.exception(
                "Failed to stop observing calculation" if self._observation_only
                else "Failed to cancel calculation"
            )

    def request(self, *, shutdown=False) -> None:
        """Latch cancellation; on shutdown only observe-stop detached jobs."""
        with self._lock:
            if self._requested:
                return
            self._requested = True
            runner = self._runner
            if shutdown and runner is not None and runner.detached:
                self._observation_only = True

        if runner is not None:
            Thread(
                target=self._cancel_runner,
                args=(runner,),
                name="run-cancel",
                daemon=True,
            ).start()
