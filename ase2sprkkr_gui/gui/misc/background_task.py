"""Execute one Future on its caller's thread or a disposable daemon thread."""
from __future__ import annotations

from concurrent.futures import Future
from functools import partial
from threading import Thread


def run_future(future, operation):
    if not future.set_running_or_notify_cancel():
        return
    try:
        result = operation()
    except BaseException as exc:
        future.set_exception(exc)
    else:
        future.set_result(result)


def start_future(future, operation, *, name, thread_factory=Thread):
    """Run one operation without an interpreter-owned pool or idle worker."""
    try:
        thread_factory(target=partial(run_future, future, operation), daemon=True, name=name).start()
    except Exception as exc:
        future.set_exception(exc)


def resolve_operation(operation):
    """Obtain the result of an unstarted operation or an existing Future."""
    return operation.result() if isinstance(operation, Future) else operation()
