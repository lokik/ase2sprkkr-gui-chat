"""Execute one Future on its caller's thread or a disposable daemon thread."""
from __future__ import annotations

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


def start_future(future, operation, *, name):
    """Start an optional read without an interpreter-owned pool or idle worker."""
    try:
        Thread(target=run_future, args=(future, operation), daemon=True, name=name).start()
    except RuntimeError as exc:
        future.set_exception(exc)
