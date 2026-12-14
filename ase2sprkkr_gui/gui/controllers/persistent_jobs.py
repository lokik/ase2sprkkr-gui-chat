"""GUI workflow coordination for persistent calculation jobs."""
from __future__ import annotations

import logging
from threading import Thread
from concurrent.futures import Future
from functools import partial
from collections.abc import Callable
from typing import Any
from weakref import ReferenceType, ref

from ase2sprkkr import TaskResult

from PyQt6.QtCore import QObject, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QMessageBox, QWidget

from ase2sprkkr_gui.gui.application.persistent_jobs import (
    PersistentJob, PersistentJobSource, is_session_job_id, job_id_for_record,
)
from ase2sprkkr_gui.gui.application.result_cache import ResultLRU, ResultReadError
from ase2sprkkr_gui.gui.application.result_presentation import present_result
from ase2sprkkr_gui.gui.application.result_store import ResultRecord
from ase2sprkkr_gui.gui.application.saved_output import read_saved_output
from ase2sprkkr_gui.gui.dialogs.attached_run import create_attached_run_monitor_window
from ase2sprkkr_gui.gui.dialogs.delete_run_record import DeleteRunRecordDialog
from ase2sprkkr_gui.gui.dialogs.run_calculation import SprkkrRunWindow
from ase2sprkkr_gui.gui.dialogs.run_monitor import RunMonitorWindow
from ase2sprkkr_gui.gui.dialogs.run_results import CompletedResultWindow
from ase2sprkkr_gui.gui.misc.background_task import run_future, start_future
from ase2sprkkr_gui.gui.misc.modal_task import run_modal_task
from ase2sprkkr_gui.gui.widgets.persistent_jobs import PersistentJobsWidget


logger = logging.getLogger(__name__)
PersistentResultAdopter = Callable[[str, Any, bool], None]


def _can_load_result(job: PersistentJob | None) -> bool:
    return bool(
        job is not None and job.is_final and not job.can_retry_download
    )


class PersistentJobsController(QObject):
    """Coordinate persistent-job GUI workflows across all registered views.

    The job source owns metadata, cache/recovery semantics and backend operations.
    This controller owns the Qt-facing workflow across both stores: one source
    subscription, one result cache, lazy result-file checks and exactly one
    monitor window per tracked run. History views are a filtered projection.

    A newly launched monitor is owned here *before* its worker starts. Once its
    runner exists, its stable id can promote that pending monitor even before a
    queued lifecycle notification reaches the GUI. Because runner registration
    precedes persistent submission, a browser cannot legitimately create an
    attached monitor for the same newly launched process first. Any remaining
    two-window collision is therefore an invariant violation, not a recovery
    case to paper over.

    Registered views are weakly referenced because their Qt parents own their
    lifetime. Monitor windows are strongly referenced because this controller,
    not any particular browser or workspace window, owns their GUI lifetime.
    """

    _historyChanged = pyqtSignal(object)
    _readCompleted = pyqtSignal(str, object, object)
    launchUpdated = pyqtSignal(str, object)
    resultOpened = pyqtSignal(str)

    def __init__(
        self,
        source: PersistentJobSource,
        *,
        result_adopter: PersistentResultAdopter | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._source = source
        self._result_adopter = result_adopter
        self._views: set[ReferenceType[PersistentJobsWidget]] = set()
        self._monitor_windows: dict[RunMonitorWindow, str | None] = {}
        self._result_windows: dict[str | int, CompletedResultWindow] = {}
        self._result_cache = ResultLRU()
        self._loads: dict[tuple[str, tuple[Any, ...] | None], Future] = {}
        self._readCompleted.connect(self._complete_read, Qt.ConnectionType.QueuedConnection)

        self._historyChanged.connect(self._source_changed)
        self._unsubscribe = self._source.subscribe(self._historyChanged.emit)
        self.destroyed.connect(lambda *_args: self._unsubscribe())

    def bind_view(self, view: PersistentJobsWidget) -> None:
        """Register one persistent-jobs view with this shared controller."""
        if any(bound_view() is view for bound_view in self._views):
            raise ValueError("persistent-jobs view is already bound")
        view_ref = ref(view)
        self._views.add(view_ref)
        view.destroyed.connect(
            lambda *_args, bound_view=view_ref: self._views.discard(bound_view)
        )
        view.refreshRequested.connect(
            lambda bound_view=view: self._refresh_requested(bound_view)
        )
        view.monitorRequested.connect(self.open_monitor_window)
        view.showResultWindowRequested.connect(
            lambda job_id, bound_view=view: self.open_result_window(job_id, bound_view)
        )
        view.cancelRequested.connect(lambda job_id, bound_view=view: self._cancel_requested(bound_view, job_id))
        view.forgetRequested.connect(lambda job_id, bound_view=view: self._forget_requested(bound_view, job_id))
        view.retryDownloadRequested.connect(self.retry_download)
        view.retryPostprocessingRequested.connect(
            lambda job_id, bound_view=view: self._retry_postprocessing_requested(bound_view, job_id)
        )
        view.loadResultRequested.connect(
            lambda job_id, bound_view=view: self._load_result_requested(
                bound_view, job_id
            )
        )
        view.refreshResultRequested.connect(
            lambda job_id, bound_view=view: self._load_result_requested(
                bound_view, job_id, refresh=True
            )
        )
        view.jobSelected.connect(
            lambda job_id, bound_view=view_ref: self._job_selected(job_id, bound_view())
        )
        self.refresh_views(view)

    def unbind_view(self, view: PersistentJobsWidget) -> None:
        """Release a closed browser\'s background result-loading interest."""
        self._views = {view_ref for view_ref in self._views if view_ref() is not view}

    def _live_views(self) -> tuple[PersistentJobsWidget, ...]:
        return tuple(
            view
            for view_ref in tuple(self._views)
            if (view := view_ref()) is not None
        )

    def refresh_views(self, *views: PersistentJobsWidget) -> None:
        """Publish the complete cached history to the requested or all views."""
        jobs = tuple(job for job in self._source.jobs() if not is_session_job_id(job.id))
        warning = self._source.history_warning
        for view in views or self._live_views():
            view.set_jobs(jobs, history_warning=warning)

    def load_result(self, job_id: str, *, select_result: bool = True) -> Any:
        """Synchronously obtain and publish a cached or persisted result."""
        job_id = str(job_id)
        job = self._source.job(job_id)
        if job is not None and job.can_retry_download:
            raise RuntimeError(
                f"Persistent job {job_id} requires download retry before loading"
            )
        future = self._result_future(job_id, job, synchronous=True)
        try:
            result = future.result()
        except BaseException:
            self._complete_read(job_id, job.result_version if job is not None else None, future)
            raise
        self._accept_read(job_id, job, future)
        self._adopt_result(job_id, result, select_result=select_result)
        return result

    @staticmethod
    def _result_current(job, result):
        if isinstance(result, TaskResult):
            return (result.native_result_version == job.native_version
                    and result.captured_sources_are_current())
        return job.native_version is None and job.imported_key is None

    def _cached_result(self, job, *, inspect=True):
        found, result = self._result_cache.lookup(job.id, job.result_version)
        if (inspect and found and not isinstance(result, ResultReadError)
                and not self._result_current(job, result)):
            self._result_cache.invalidate(job.id)
            self._set_result_in_views(job.id, None)
            return False, None
        return found, result

    def _result_future(self, job_id, job, *, refresh=False, synchronous=False):
        """Return the read receipt for an explicit consumer."""
        version = job.result_version if job is not None else None
        if refresh:
            self._result_cache.invalidate(job_id)
        future = self._loads.get((job_id, version))
        if future is not None and (not future.done() or future.exception() is None):
            return future
        if not refresh and _can_load_result(job):
            found, result = self._cached_result(job)
            if found and not isinstance(result, ResultReadError):
                self._set_result_in_views(job_id, result)
                future = Future()
                future.set_result(result)
                return future
            if found:
                self._result_cache.invalidate(job_id)
        return self._start_read(job_id, version, synchronous=synchronous)

    def _start_read(self, job_id, version, *, synchronous=False):
        future = Future()
        self._loads[(job_id, version)] = future

        def notify(completed):
            try:
                self._readCompleted.emit(job_id, version, completed)
            except RuntimeError:
                pass  # The application may have closed during an optional read.

        future.add_done_callback(notify)
        operation = partial(self._source.load_result, job_id)
        if synchronous:
            run_future(future, operation)
        else:
            start_future(future, operation, name="ase2sprkkr_gui-result")
        return future

    def _accept_read(self, job_id, job, future):
        version = job.result_version if job is not None else None
        if not self._complete_read(job_id, version, future, explicit=True):
            raise RuntimeError(f"Calculation {job_id} changed while loading its result")

    def _load_in_background(self, job_id: str, *, resume=False, cached_only=False) -> None:
        job = self._source.job(job_id)
        if not _can_load_result(job):
            return
        version = job.result_version
        found, result = self._cached_result(job, inspect=not resume)
        if found:
            if not resume:
                self._set_result_in_views(job_id, result)
            return
        if cached_only:
            return
        for view in self._live_views():
            if view.auto_load_results:
                view.set_result_pending(job_id)
        monitor = self._monitor_for_job(job_id)
        if not self._loads and (monitor is None or not monitor.result_pending):
            self._start_read(job_id, version)

    @pyqtSlot(str, object, object)
    def _complete_read(self, job_id, version, future, *, explicit=False):
        """Publish a read once; explicit consumers also check their current sources."""
        key = (job_id, version)
        pending = self._loads.get(key) is future and future.done()
        if not pending and not explicit:
            return
        if pending:
            del self._loads[key]
        job = self._source.job(job_id)
        accepted = False
        if _can_load_result(job) and job.result_version == version:
            failure = "Calculation changed while loading its result"
            try:
                result = future.result()
                accepted = (self._publish_result(job, result) if pending
                            else self._result_current(job, result))
            except BaseException as exc:
                failure = str(exc)
            if pending and not accepted and not self._result_cache.lookup(job_id, version)[0]:
                self._publish_result(job, ResultReadError(failure))
        if pending:
            self._resume_previews()
        return version is None or accepted

    @pyqtSlot(object)
    def _source_changed(self, job_ids: tuple[str, ...]) -> None:
        """Apply one batch using current projections, never queued snapshots."""
        changes = {}
        for job_id in job_ids:
            job = self._source.job(job_id)
            if job is None or not job.can_inspect_output:
                self._close_partial_result_window(job_id)
            if job is None:
                self._result_cache.invalidate(job_id)
            else:
                self._result_cache.invalidate(job_id, unless_version=job.result_version)
            if not is_session_job_id(job_id):
                changes[job_id] = job
        warning = self._source.history_warning
        refresh = {job_id for view in self._live_views()
                   if (job_id := view.update_jobs(changes, history_warning=warning)) is not None}
        self._refresh_cached_presentations(refresh)

    def _refresh_cached_presentations(self, job_ids):
        for job_id in job_ids:
            self._load_in_background(job_id, cached_only=True)

    def monitor_windows(self):
        """Own every live launch and attached monitor, including hidden ones."""
        return tuple(self._monitor_windows)

    @staticmethod
    def _runner_job_id(runner):
        if runner is None or runner.record is None:
            return None
        return job_id_for_record(runner.record)

    def visible_window_ids(self):
        """Return the identities of visible monitors and result windows."""
        visible = {key for key, window in self._result_windows.items() if window.isVisible()}
        for window, job_id in self._monitor_windows.items():
            job_id = job_id or self._runner_job_id(window.runner)
            if job_id is not None and window.isVisible():
                visible.add(job_id)
        return tuple(visible)

    def restore_window(self, job_id, parent):
        """Reopen a recorded result or attach without launching a new job."""
        job = self._source.job_changed(job_id)
        if job is None:
            return
        if job.file_state == "ready":
            # A saved visible window was explicitly requested for restoration.
            # Process prepared files locally instead of reattaching a backend.
            if self._retry_postprocessing_requested(parent, job_id):
                self.open_result_window(job_id, parent)
        elif job.is_final:
            # Restore verified OUT without implicitly retrying a failed download.
            if not job.can_retry_download or job.can_inspect_output:
                self.open_result_window(job_id, parent)
        elif job.attachable:
            self.open_monitor_window(job_id)
        else:
            logger.warning("Cannot restore monitor %s: %s", job_id,
                           job.reattach_unavailable_reason)

    def track_launch_window(self, monitor_window: SprkkrRunWindow) -> None:
        """Own and observe a launch monitor before its worker is started."""
        if monitor_window in self._monitor_windows:
            raise ValueError("launch monitor window is already tracked")
        monitor_ref = ref(monitor_window)
        self._watch_monitor_window(monitor_window)
        self._monitor_windows[monitor_window] = None
        monitor_window.persistentJobChanged.connect(
            lambda job_id: self.register_launch_job(job_id, monitor_ref())
        )

    def _monitor_for_job(self, job_id: str):
        return next((window for window, key in self._monitor_windows.items()
                     if key == job_id or (key is None and self._runner_job_id(window.runner) == job_id)), None)

    def register_launch_job(self, job_id: str, monitor_window: SprkkrRunWindow) -> None:
        """Associate the already owned launch with its recorded run."""
        if monitor_window not in self._monitor_windows:
            raise ValueError("launch monitor window was not registered before start")
        job_id = str(job_id)
        key = self._monitor_windows[monitor_window]
        if key is not None and key != job_id:
            raise ValueError("launch monitor window is already bound to another persistent job")
        if any(window is not monitor_window and key == job_id
               for window, key in self._monitor_windows.items()):
            raise ValueError(f"persistent job {job_id!r} already has another monitor window")
        self._monitor_windows[monitor_window] = job_id
        if self._reload_job(job_id) is not None:
            self.launchUpdated.emit(job_id, monitor_window)

    def _reload_job(self, job_id: str) -> PersistentJob | None:
        try:
            return self._source.job_changed(str(job_id))
        except (OSError, RuntimeError, ValueError):
            logger.exception("Failed to reload persistent job %s", job_id)
            return None

    def _watch_monitor_window(self, monitor_window: RunMonitorWindow) -> None:
        monitor_window.destroyed.connect(lambda: self._monitor_windows.pop(monitor_window, None))
        monitor_window.accept_result = self._publish_native_result
        monitor_window.workerSettled.connect(self._resume_previews)

    def _publish_native_result(self, result) -> bool:
        """Use the producer's record, not the current history to label its result."""
        record = getattr(result, "run_record", None)
        if record is None:
            return False
        current = self._source.job(job_id_for_record(record))
        return self._publish_result(current, result)

    def _resume_previews(self):
        for job_id in {view.selected_persistent_ref for view in self._live_views()
                       if view.auto_load_results and view.selected_persistent_ref is not None}:
            self._load_in_background(job_id, resume=True)

    def _job_selected(
        self, job_id: object, view: PersistentJobsWidget | None = None
    ) -> None:
        if job_id is not None and view is not None and view.auto_load_results:
            self._load_in_background(str(job_id))

    def _refresh_requested(self, view: PersistentJobsWidget) -> None:
        try:
            run_modal_task(
                view,
                self._source.refresh,
                title="Refreshing Calculations",
                label="Checking active calculation statuses…",
            )
        except Exception as exc:  # noqa: BLE001 - execution backend boundary
            QMessageBox.warning(view, "Status Refresh Failed", str(exc))
        else:
            self._refresh_cached_presentations({
                view.selected_persistent_ref for view in self._live_views()
                if view.selected_persistent_ref is not None
            })
            self.recover_incomplete()

    def _cancel_requested(self, view: PersistentJobsWidget, job_id: str) -> None:
        """Cancel a native process, not its historical metadata."""
        job = self._source.job(job_id)
        if job is None or not job.cancelable:
            return
        answer = QMessageBox.question(
            view,
            "Cancel calculation process?",
            f"Request termination of {job.dataset or job.id}? "
            "The calculation may be running on another computer. "
            "Its history and result files will be preserved.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            run_modal_task(
                view,
                lambda: self._source.cancel(job_id),
                title="Cancelling Calculation",
                label="Requesting process termination…",
            )
        except Exception as exc:  # noqa: BLE001 - remote execution boundary
            QMessageBox.warning(view, "Cancellation Failed", str(exc))

    def _forget_requested(self, view: PersistentJobsWidget, job_id: str) -> None:
        """Local removal is independent of the optional, background SSH cleanup."""
        job = self._source.job(job_id)
        if job is None:
            return
        active = not job.is_final
        plan = None
        if job.can_delete_files:
            try:
                plan = self._source.referenced_file_deletion(job_id)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                QMessageBox.warning(view, "Cannot Review Referenced Files", str(exc))
                return

        dialog = DeleteRunRecordDialog(job, plan, view)
        if plan is not None and plan.host:
            future = Future()
            dialog_ref = ref(dialog)

            def notify(completed):
                try:
                    if (target := dialog_ref()) is not None:
                        target.remote_preview_ready.emit(completed)
                except RuntimeError:
                    pass  # The application may already have closed.

            future.add_done_callback(notify)
            start_future(future, partial(self._source.remote_file_review, job_id),
                         name="ase2sprkkr_gui-remote-file-preview", thread_factory=Thread)
        try:
            if dialog.exec() != dialog.DialogCode.Accepted:
                return
            local, remote = dialog.confirmed
        finally:
            dialog.deleteLater()

        kwargs = {"force": active}
        if local is not None:
            kwargs["confirmed"] = local
        try:
            removed = run_modal_task(
                view,
                lambda: self._source.forget(job_id, **kwargs),
                title="Removing Calculation Record",
                label=(
                    "Removing selected local files and saved calculation history…"
                    if local is not None else "Removing saved calculation history…"
                ),
            )
        except Exception as exc:  # noqa: BLE001 - filesystem/persistent storage boundary
            QMessageBox.warning(view, "Delete Run Record Failed", str(exc))
            return

        # Only after local cleanup and history removal succeeded. SSH errors
        # never propagate back into this workflow, including lost connections.
        if remote is not None and removed is not None:
            def cleanup() -> None:
                try:
                    results = self._source.cleanup_remote_files(
                        removed, remote,
                    )
                    for item in results:
                        logger.info(
                            "SSH file cleanup: %s: %s",
                            item["path"], item["status"],
                        )
                except Exception:  # noqa: BLE001 - log, never block local deletion
                    logger.exception("SSH cleanup failed for removed run %s", job_id)

            Thread(
                target=cleanup, daemon=True, name="ase2sprkkr_gui-remote-file-cleanup",
            ).start()

    @staticmethod
    def _show_monitor_window(monitor_window: QWidget) -> None:
        monitor_window.show()
        monitor_window.raise_()
        monitor_window.activateWindow()

    def recover_incomplete(self) -> None:
        """Resume interrupted finalization through ordinary monitor ownership.

        Only call after startup/session restore or explicit status refresh.
        Ordinary source notifications may refer to a still-live local worker.
        """
        for job in self._source.jobs():
            if not job.is_finalizing or not job.attachable:
                continue
            if self._monitor_for_job(job.id) is not None:
                continue
            try:
                self._create_attached_monitor(job, visible=False)
            except Exception:
                logger.exception("Could not resume finalization for %s", job.id)
                self._reload_job(job.id)

    def _create_attached_monitor(self, job: PersistentJob, *, visible: bool = True) -> None:
        job_id = job.id

        def finished(result: Any) -> None:
            # Unseen recovery must not adopt a result into the workspace.
            if visible or monitor_window.isVisible():
                self._adopt_result(job_id, result, select_result=False)

        monitor_window = create_attached_run_monitor_window(
            job,
            self._source,
            parent=None,
            on_finished=finished,
            autostart=False,
        )
        try:
            self._watch_monitor_window(monitor_window)
            self._monitor_windows[monitor_window] = job_id
            if visible:
                monitor_window.show()
                monitor_window.start()
            else:
                monitor_window.start(hidden=True)
        except BaseException:
            self._monitor_windows.pop(monitor_window, None)
            monitor_window.close()
            raise

    @pyqtSlot(str)
    def open_monitor_window(self, job_id: str) -> None:
        """Show the single active monitor window for ``job_id``."""
        job_id = str(job_id)
        monitor_window = self._monitor_for_job(job_id)
        if monitor_window is not None and self._monitor_windows[monitor_window] is None:
            self.register_launch_job(job_id, monitor_window)
        if monitor_window is not None:
            self._show_monitor_window(monitor_window)
            return

        job = self._source.job(job_id)
        if job is None or not job.attachable:
            return
        self._create_attached_monitor(job)

    def open_result_window(self, key: str | int, parent: QWidget, *, record: ResultRecord | None = None) -> None:
        """Show one window for a recorded run or an already loaded workspace result."""
        job = self._source.job(key) if record is None else None
        inspect_only = job is not None and job.can_inspect_output
        if not inspect_only:
            self._close_partial_result_window(key)
        window = self._monitor_for_job(key) or self._result_windows.get(key)
        if window is not None:
            self._show_monitor_window(window)
            return
        if record is None and not (inspect_only or _can_load_result(job)):
            return

        def display(loaded):
            result, saved_output = loaded
            if inspect_only:
                current = self._source.job(key)
                if current is None or not current.can_inspect_output:
                    return
            elif job is not None:
                self._accept_read(key, job, future)
            # Another nested GUI operation may already have opened this result.
            window = self._monitor_for_job(key) or self._result_windows.get(key)
            if window is None:
                task = job.task if job is not None else record.task_name
                label = (job.dataset or job.id) if job is not None else task.upper()
                window = CompletedResultWindow(
                    result, title=(f"Saved OUT — {label} (collection incomplete)" if inspect_only
                                   else f"Results — {label}"), record=record,
                    saved_output=saved_output, task_name=task,
                )
                self._result_windows[key] = window
                window.destroyed.connect(
                    lambda *_args, key=key, target=window:
                        self._result_window_destroyed(key, target)
                )
            self._show_monitor_window(window)

        try:
            if inspect_only:
                run_modal_task(
                    parent, lambda: (None, read_saved_output(self._source.record(key))),
                    title="Inspecting saved output", label="Verifying the recorded output…",
                    on_success=display,
                )
                return
            if record is None:
                future = self._result_future(key, job)
            else:
                future = Future()
                future.set_result(record.result)
            output = Future()

            def load_output(completed):
                try:
                    result = completed.result()
                except BaseException as exc:
                    output.set_exception(exc)
                else:
                    start_future(output, lambda: (result, read_saved_output(result, record=record)),
                                 name="ase2sprkkr_gui-saved-output")

            future.add_done_callback(load_output)
            run_modal_task(
                parent, output,
                title="Loading Calculation Results",
                label="Loading result files and output…",
                on_success=display,
            )
        except Exception as exc:  # noqa: BLE001 - saved-result presentation boundary
            QMessageBox.warning(parent, "Cannot Open Result Window", str(exc))

    def _close_partial_result_window(self, key: str | int) -> None:
        window = self._result_windows.get(key)
        if window is not None and window.is_partial_output:
            self._result_windows.pop(key).close()

    def _result_window_destroyed(self, key: str | int, window: CompletedResultWindow) -> None:
        if self._result_windows.get(key) is window:
            self._result_windows.pop(key, None)

    def open_job(self, job_id: str, parent: QWidget) -> bool:
        """Open a saved job by ID, following active runs and loading final results.

        This is the same lifecycle/monitor ownership used by the project browser.
        It never launches a second native calculation.
        """
        job_id = str(job_id)
        try:
            job = self._source.job_changed(job_id)
        except Exception as exc:  # noqa: BLE001 - saved run/backend boundary
            QMessageBox.warning(
                parent, "Cannot Open Job",
                f"Cannot read persistent job {job_id}:\n{exc}",
            )
            return False
        if job is None:
            QMessageBox.warning(
                parent, "Cannot Open Job", f"Persistent job not found: {job_id}",
            )
            return False

        if job.file_state == "ready":
            if self._retry_postprocessing_requested(parent, job_id):
                self.open_result_window(job_id, parent)
                return True
            return False

        if job.is_final:
            if job.can_retry_download:
                QMessageBox.warning(
                    parent, "Cannot Open Job",
                    "The calculation finished, but downloading its results failed. "
                    "Use Retry download in the project browser.",
                )
                return False
            # The existing handler loads in the modal worker, adopts the result
            # on the GUI thread and emits resultOpened to display the workspace.
            self._load_result_requested(parent, job_id)
            return True

        if not job.attachable:
            QMessageBox.warning(
                parent, "Cannot Follow Job",
                job.reattach_unavailable_reason
                or f"Persistent job {job_id} cannot be reattached.",
            )
            return False
        try:
            self.open_monitor_window(job_id)
        except Exception as exc:  # noqa: BLE001 - backend/Qt attachment boundary
            QMessageBox.warning(
                parent, "Cannot Follow Job",
                f"Cannot follow persistent job {job_id}:\n{exc}",
            )
            return False
        return True

    @pyqtSlot(str)
    def retry_download(self, job_id: str) -> None:
        """Explicitly retry a terminal download failure through file collection."""
        job_id = str(job_id)
        monitor_window = self._monitor_for_job(job_id)
        if monitor_window is not None:
            self._show_monitor_window(monitor_window)
            return

        job = self._source.job(job_id)
        if (
            job is None
            or not job.can_retry_download
        ):
            return
        self._close_partial_result_window(job_id)
        self._create_attached_monitor(job)

    def _retry_postprocessing_requested(self, view: QWidget, job_id: str) -> bool:
        job = self._source.job(str(job_id))
        if job is None or not job.can_retry_postprocessing:
            return False
        try:
            result = run_modal_task(
                view, lambda: self._source.retry_postprocessing(job.id),
                title="Retrying Postprocessing", label="Reading preserved calculation results…",
            )
            if not self._publish_native_result(result):
                raise RuntimeError("Calculation changed while processing its result.")
        except Exception as exc:  # noqa: BLE001 - application result boundary
            QMessageBox.warning(view, "Postprocessing Failed", str(exc))
            return False
        self._adopt_result(job.id, result, select_result=False)
        return True

    def _publish_result(self, job: PersistentJob | None, result: Any) -> bool:
        """Accept and publish one result, irrespective of its producer."""
        if not _can_load_result(job):
            return False
        if not isinstance(result, ResultReadError) and not self._result_current(job, result):
            return False
        self._result_cache.store(job.id, job.result_version, result)
        self._set_result_in_views(job.id, result)
        return True

    def _adopt_result(self, job_id, result, *, select_result):
        if self._result_adopter is not None:
            self._result_adopter(job_id, result, select_result)

    def _set_result_in_views(self, job_id: str, result: Any) -> None:
        views = [view for view in self._live_views() if view.selected_persistent_ref == job_id]
        if isinstance(result, ResultReadError):
            for view in views:
                if view.auto_load_results:
                    view.set_result_error(job_id, result.message)
        elif views:
            presentation = present_result(result)
            for view in views:
                view.set_result(job_id, presentation)

    def _load_result_requested(self, view: QWidget, job_id: str, *, refresh=False) -> None:
        """Read a result in the existing modal workflow, optionally without adoption."""
        job = self._source.job(job_id)
        if not _can_load_result(job):
            return
        action = "Refresh" if refresh else "Load"
        future = None

        def publish(result):
            self._accept_read(job_id, job, future)
            if not refresh:
                self._adopt_result(job_id, result, select_result=True)
                self.resultOpened.emit(job_id)
            return result

        try:
            future = self._result_future(job_id, job, refresh=refresh)
            run_modal_task(
                view, future,
                title=f"{action}ing Calculation Result",
                label="Reading result files…" if refresh else "Loading result files…",
                on_success=publish,
            )
        except Exception as exc:  # noqa: BLE001 - persisted/backend data boundary
            if future is not None:
                self._complete_read(job_id, job.result_version, future)
            if refresh:
                view.set_result_error(job_id, str(exc))
            QMessageBox.warning(view, f"Result {action} Failed", str(exc))

    def reassign_runs(self, project_id: str | None, *, expected_project_ids) -> None:
        self._source.reassign_runs(project_id, expected_project_ids=expected_project_ids)
