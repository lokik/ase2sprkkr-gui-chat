"""GUI workflow coordination for persistent calculation jobs."""
from __future__ import annotations

import logging
from threading import Thread
from concurrent.futures import Future
from functools import partial
from collections.abc import Callable
from typing import Any
from weakref import ReferenceType, ref

from PyQt6.QtCore import QObject, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QMessageBox, QWidget

from ase2sprkkr_gui.gui.application.persistent_jobs import (
    PersistentJob, PersistentJobSource, is_session_job_id, job_id_for_record,
)
from ase2sprkkr_gui.gui.application.result_cache import ResultLRU
from ase2sprkkr_gui.gui.application.saved_output import read_saved_output
from ase2sprkkr_gui.gui.dialogs.attached_run import create_attached_run_monitor_window
from ase2sprkkr_gui.gui.dialogs.delete_run_record import DeleteRunRecordDialog
from ase2sprkkr_gui.gui.dialogs.run_calculation import SprkkrRunWindow
from ase2sprkkr_gui.gui.dialogs.run_monitor import RunMonitorWindow
from ase2sprkkr_gui.gui.dialogs.run_results import CompletedResultWindow
from ase2sprkkr_gui.gui.misc.background_task import resolve_operation, run_future, start_future
from ase2sprkkr_gui.gui.misc.modal_task import run_modal_task
from ase2sprkkr_gui.gui.widgets.persistent_jobs import PersistentJobsWidget


logger = logging.getLogger(__name__)
PersistentResultAdopter = Callable[[str, Any, bool], None]


class _SourceSignals(QObject):
    changed = pyqtSignal(str)


class _ResultSignals(QObject):
    ready = pyqtSignal(str, object, object)


class _RemoteFileSignals(QObject):
    ready = pyqtSignal(str, str, object, object)


def _result_version(job: PersistentJob) -> tuple[Any, ...]:
    """Metadata affecting the persisted result, excluding file-check bookkeeping."""
    return (
        job.state, job.file_state, job.finished_at, job.result_files_state,
        job.failure_phase, job.file_failure_phase, job.return_code, job.directory, job.dataset, job.task,
    )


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
        self._launch_monitor_windows: set[SprkkrRunWindow] = set()
        self._pending_monitor_windows: set[SprkkrRunWindow] = set()
        self._monitor_windows: dict[str, RunMonitorWindow] = {}
        self._result_windows: dict[str, CompletedResultWindow] = {}
        self._result_cache = ResultLRU()
        self._cached_presentations: dict[str, tuple[Any, ...]] = {}
        self._loads: dict[tuple[str, tuple[Any, ...]], Future[Any]] = {}
        # Remember parse failures for a run revision, not just successful results.
        # Repeated project projections must not parse the same broken output forever.
        self._load_errors: dict[str, tuple[tuple[Any, ...], str]] = {}
        self._result_signals = _ResultSignals(self)
        self._result_signals.ready.connect(
            self._background_result_ready, Qt.ConnectionType.QueuedConnection
        )

        self._remote_file_signals = _RemoteFileSignals(self)
        self._remote_file_signals.ready.connect(
            self._remote_file_preview_ready, Qt.ConnectionType.QueuedConnection,
        )
        self._deletion_dialogs: dict[str, DeleteRunRecordDialog] = {}

        self._source_signals = _SourceSignals(self)
        self._source_signals.changed.connect(self._source_changed)
        self._unsubscribe = self._source.subscribe(self._source_signals.changed.emit)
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
            lambda job_id, bound_view=view: self._refresh_result_requested(
                bound_view, job_id
            )
        )
        view.jobSelected.connect(
            lambda job_id, bound_view=view_ref: self._job_selected(job_id, bound_view())
        )
        self.refresh_view(view)

    def unbind_view(self, view: PersistentJobsWidget) -> None:
        """Release a closed browser\'s background result-loading interest."""
        self._views = {view_ref for view_ref in self._views if view_ref() is not view}

    def _live_views(self) -> tuple[PersistentJobsWidget, ...]:
        return tuple(
            view
            for view_ref in tuple(self._views)
            if (view := view_ref()) is not None
        )

    def refresh_view(self, view: PersistentJobsWidget) -> None:
        """Project the complete cached source state into one registered view."""
        view.set_jobs(
            tuple(job for job in self._source.jobs() if not is_session_job_id(job.id)),
            history_warning=self._source.history_warning,
        )

    def refresh_views(self) -> None:
        """Project the complete cached source state into all registered views."""
        for view in self._live_views():
            self.refresh_view(view)

    def load_result(self, job_id: str, *, select_result: bool = True) -> Any:
        """Synchronously obtain and publish a cached or persisted result."""
        job_id = str(job_id)
        job = self._source.job(job_id)
        if job is not None and job.can_retry_download:
            raise RuntimeError(
                f"Persistent job {job_id} requires download retry before loading"
            )
        _cached, operation = self._result_operation(job, job_id)
        result = resolve_operation(operation)
        self._ensure_current_result(job_id, job)
        self._publish_result(job_id, result, select_result=select_result)
        return result

    def _result_operation(self, job, job_id, *, refresh=False):
        """Resolve an explicit read once, before entering a modal event loop."""
        if job is None:
            return False, lambda: self._source.load_result(job_id)
        version = _result_version(job)
        if not refresh and (job_id, version) not in self._loads and _can_load_result(job):
            found, result = self._result_cache.lookup(job_id, version)
            if found:
                return True, lambda: result
        return False, self._read_operation(job_id, version)

    def _read_operation(self, job_id, version, *, preview=False):
        key = (job_id, version)
        future = self._loads.get(key)
        if future is not None and (not future.done() or future.exception() is None):
            return future

        future = Future()
        self._loads[key] = future

        def notify(completed):
            try:
                self._result_signals.ready.emit(job_id, version, (completed, preview))
            except RuntimeError:
                pass  # The application may have closed during an optional read.

        future.add_done_callback(notify)
        operation = partial(self._source.load_result, job_id)
        if preview:
            start_future(future, operation, name="ase2sprkkr_gui-result")
            return future

        def read():
            run_future(future, operation)
            return future.result()

        return read

    def _store_result(self, job_id, version, result):
        key = (job_id, version)
        future = self._loads.get(key)
        if (future is not None and future.done() and future.exception() is None
                and future.result() is result):
            self._loads.pop(key)
        self._load_errors.pop(job_id, None)
        found, cached = self._result_cache.lookup(job_id, version)
        if not found or cached is not result:
            self._result_cache.store(job_id, version, result)

    def _ensure_current_result(self, job_id: str, before: PersistentJob | None) -> None:
        """Never display a result loaded against an obsolete run revision."""
        after = self._source.job(job_id)
        if before is not None and (
            after is None or _result_version(after) != _result_version(before)
        ):
            raise RuntimeError(f"Calculation {job_id} changed while loading its result")

    def _selected_preview_ids(self):
        return {view.selected_persistent_ref for view in self._live_views()
                if view.auto_load_results and view.selected_persistent_ref is not None}

    def _load_in_background(self, job_id: str) -> None:
        job = self._source.job(job_id)
        if not _can_load_result(job):
            return
        version = _result_version(job)
        found, result = self._result_cache.lookup(job_id, version)
        if found:
            self._set_result_in_views(job_id, result)
            return
        previous_error = self._load_errors.get(job_id)
        if previous_error is not None and previous_error[0] == version:
            for view in self._live_views():
                if view.auto_load_results:
                    view.set_result_error(job_id, previous_error[1])
            return
        for view in self._live_views():
            if view.auto_load_results:
                view.set_result_pending(job_id)
        # No speculative queue. When the current read ends, inspect the
        # actual selection again; intermediate selections need no parsing.
        if self._loads:
            return
        self._read_operation(job_id, version, preview=True)

    @pyqtSlot(str, object, object)
    def _background_result_ready(self, job_id, version, completed) -> None:
        future, preview = completed
        key = (job_id, version)
        owned = self._loads.get(key) is future
        if owned:
            self._loads.pop(key)
        job = self._source.job(job_id)
        current = _can_load_result(job) and _result_version(job) == version
        if owned and preview and current:
            try:
                result = future.result()
            except BaseException as exc:
                self._load_errors[job_id] = (version, str(exc))
                for view in self._live_views():
                    if view.auto_load_results:
                        view.set_result_error(job_id, str(exc))
            else:
                self._store_result(job_id, version, result)
                self._set_result_in_views(job_id, result)
        for selected in self._selected_preview_ids():
            if selected != job_id or not current:
                self._load_in_background(selected)

    @pyqtSlot(str)
    def _source_changed(self, job_id: str) -> None:
        """Project one authoritative source change without rebuilding unrelated state."""
        job = self._source.job(job_id)
        if job is None:
            self._result_cache.invalidate(job_id)
            self._cached_presentations.pop(job_id, None)
            self._load_errors.pop(job_id, None)
            if not is_session_job_id(job_id):
                self.refresh_views()
            return
        failed = self._load_errors.get(job_id)
        if failed is not None and failed[0] != _result_version(job):
            self._load_errors.pop(job_id, None)
        shown_version = self._cached_presentations.get(job_id)
        if shown_version is not None and shown_version != _result_version(job):
            self._cached_presentations.pop(job_id, None)
            self._result_cache.invalidate(job_id)
            self._set_result_in_views(job_id, None)
        if not is_session_job_id(job_id):
            for view in self._live_views():
                view.update_job(job)
        if job_id in self._selected_preview_ids():
            self._load_in_background(job_id)

    def monitor_windows(self):
        """Own every live launch and attached monitor, including hidden ones."""
        return tuple(set(self._monitor_windows.values()) | self._launch_monitor_windows)

    @staticmethod
    def _runner_job_id(runner):
        if runner is None or runner.record is None:
            return None
        return job_id_for_record(runner.record)

    def visible_run_ids(self):
        """Return the identities of visible monitors and result windows."""
        visible = {
            job_id for windows in (self._result_windows, self._monitor_windows)
            for job_id, window in windows.items() if window.isVisible()
        }
        for window in self._pending_monitor_windows:
            job_id = self._runner_job_id(window.runner)
            if window.isVisible() and job_id is not None:
                visible.add(job_id)
        return tuple(sorted(visible))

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
            # A terminal download failure requires the explicit Retry
            # download command; restoring a window is not that command.
            if not job.can_retry_download:
                self.open_result_window(job_id, parent)
        elif job.attachable:
            self.open_monitor_window(job_id)
        else:
            logger.warning("Cannot restore monitor %s: %s", job_id,
                           job.reattach_unavailable_reason)

    def track_launch_window(self, monitor_window: SprkkrRunWindow) -> None:
        """Own and observe a launch monitor before its worker is started."""
        if monitor_window in self._launch_monitor_windows:
            raise ValueError("launch monitor window is already tracked")
        if monitor_window in self._monitor_windows.values():
            raise ValueError("launch monitor window is already registered")

        monitor_ref = ref(monitor_window)
        self._watch_monitor_window(monitor_window)
        monitor_window.persistentJobChanged.connect(
            lambda job_id, window_ref=monitor_ref: self._launch_job_changed(
                job_id,
                window_ref,
            )
        )
        self._launch_monitor_windows.add(monitor_window)
        self._pending_monitor_windows.add(monitor_window)

    def _launch_job_changed(
        self,
        job_id: str,
        monitor_ref: ReferenceType[SprkkrRunWindow],
    ) -> None:
        monitor_window = monitor_ref()
        if monitor_window is not None:
            self.register_launch_job(job_id, monitor_window)

    def _pending_launch_for_job(self, job_id: str) -> SprkkrRunWindow | None:
        """Find a pending launch whose already-created runner owns ``job_id``."""
        for monitor_window in tuple(self._pending_monitor_windows):
            runner = monitor_window.runner
            if self._runner_job_id(runner) == job_id:
                return monitor_window
        return None

    def register_launch_job(
        self,
        job_id: str,
        monitor_window: SprkkrRunWindow,
    ) -> None:
        """Promote a pending launch monitor to its stable persistent run id."""
        job_id = str(job_id)
        registered = self._monitor_windows.get(job_id)

        if registered is monitor_window:
            self._reload_and_publish_launch(job_id, monitor_window)
            return
        if registered is not None:
            raise ValueError(
                f"persistent job {job_id!r} already has another monitor window"
            )
        if monitor_window not in self._pending_monitor_windows:
            raise ValueError("launch monitor window was not registered before start")
        for other_job_id, other_window in self._monitor_windows.items():
            if other_window is monitor_window and other_job_id != job_id:
                raise ValueError(
                    "launch monitor window is already bound to another persistent job"
                )

        self._pending_monitor_windows.remove(monitor_window)
        self._monitor_windows[job_id] = monitor_window
        self._reload_and_publish_launch(job_id, monitor_window)

    def _reload_and_publish_launch(
        self,
        job_id: str,
        monitor_window: SprkkrRunWindow,
    ) -> PersistentJob | None:
        """Reload launch metadata and publish every successful lifecycle update."""
        job = self._reload_job(job_id)
        if job is not None:
            self.launchUpdated.emit(job_id, monitor_window)
        return job

    def _reload_job(self, job_id: str) -> PersistentJob | None:
        try:
            return self._source.job_changed(str(job_id))
        except (OSError, RuntimeError, ValueError):
            logger.exception("Failed to reload persistent job %s", job_id)
            return None

    def _watch_monitor_window(self, monitor_window: RunMonitorWindow) -> None:
        monitor_window.destroyed.connect(
            lambda *_args, window=monitor_window: self._monitor_window_destroyed(
                window
            )
        )

    def _monitor_window_destroyed(self, monitor_window: RunMonitorWindow) -> None:
        self._launch_monitor_windows.discard(monitor_window)
        self._pending_monitor_windows.discard(monitor_window)
        for job_id, registered in tuple(self._monitor_windows.items()):
            if registered is monitor_window:
                self._monitor_windows.pop(job_id, None)

    def _job_selected(
        self, job_id: object, view: PersistentJobsWidget | None = None
    ) -> None:
        if view is not None and view.auto_load_results:
            if job_id is not None and _can_load_result(
                self._source.job(str(job_id))
            ):
                self._load_in_background(str(job_id))
                return
        if job_id is None:
            return
        job = self._source.job(str(job_id))
        if (
            job is None
            or not job.is_final
            or job.can_retry_download
            or job.result_files_verified
        ):
            return
        try:
            checked = self._source.check_result_files(job.id)
        except (OSError, RuntimeError, ValueError):
            return
        if self._source.job(job.id) != checked:
            for view in self._live_views():
                view.update_job(checked)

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

    @pyqtSlot(str, str, object, object)
    def _remote_file_preview_ready(
        self, job_id: str, dialog_id: str, review: object, error: object,
    ) -> None:
        dialog = self._deletion_dialogs.get(job_id)
        if dialog is None or str(id(dialog)) != dialog_id:
            return  # The user closed or replaced the dialog.
        if error is not None:
            dialog.set_remote_error(str(error))
        else:
            dialog.set_remote_preview(review)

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
        if plan is not None and plan.remote:
            self._deletion_dialogs[job_id] = dialog

            def inspect() -> None:
                try:
                    preview = self._source.remote_file_review(job_id)
                except Exception as exc:  # noqa: BLE001 - background SSH boundary
                    logger.info("SSH deletion preview unavailable for %s: %s", job_id, exc)
                    preview, error = None, str(exc)
                else:
                    error = None
                try:
                    self._remote_file_signals.ready.emit(job_id, str(id(dialog)), preview, error)
                except RuntimeError:
                    # Application already closed while the SSH request was pending.
                    pass

            Thread(
                target=inspect, daemon=True, name="ase2sprkkr_gui-remote-file-preview",
            ).start()
        try:
            if dialog.exec() != dialog.DialogCode.Accepted:
                return
        finally:
            self._deletion_dialogs.pop(job_id, None)

        selected_files = dialog.selected_files
        selected_remote = dialog.selected_remote_files
        delete_files = bool(selected_files)
        remote_record = None
        remote_review = dialog.remote_review
        if selected_remote:
            try:
                remote_record = self._source.capture_remote_cleanup(job_id)
            except Exception as exc:  # noqa: BLE001 - optional SSH cleanup
                logger.warning("Cannot prepare remote cleanup for %s: %s", job_id, exc)
        kwargs = {"force": active}
        if delete_files:
            shared_files = dialog.selected_shared_files
            kwargs.update(
                delete_files=True,
                expected_files=selected_files,
                expected_file_snapshots=dialog.selected_file_snapshots,
                expected_shared_files=shared_files,
                allow_shared_files=bool(shared_files),
            )
        try:
            run_modal_task(
                view,
                lambda: self._source.forget(job_id, **kwargs),
                title="Removing Calculation Record",
                label=(
                    "Removing selected local files and saved calculation history…"
                    if delete_files else "Removing saved calculation history…"
                ),
            )
        except Exception as exc:  # noqa: BLE001 - filesystem/persistent storage boundary
            QMessageBox.warning(view, "Delete Run Record Failed", str(exc))
            return

        # Only after local cleanup and history removal succeeded. SSH errors
        # never propagate back into this workflow, including lost connections.
        if selected_remote and remote_record is not None and remote_review is not None:
            def cleanup() -> None:
                try:
                    results = self._source.cleanup_remote_files(
                        remote_record, remote_review, selected_remote,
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
            if job.id in self._monitor_windows or self._pending_launch_for_job(job.id) is not None:
                continue
            try:
                self._create_attached_monitor(job, visible=False)
            except Exception:
                logger.exception("Could not resume finalization for %s", job.id)
                self._reload_job(job.id)

    def _create_attached_monitor(self, job: PersistentJob, *, visible: bool = True) -> None:
        job_id = job.id

        def finished(result: Any) -> None:
            # Automatic recovery updates history without adopting an unseen
            # result into the workspace. An opened monitor behaves normally.
            if visible or monitor_window.isVisible():
                self._publish_result(job_id, result, select_result=False)

        monitor_window = create_attached_run_monitor_window(
            job,
            self._source,
            parent=None,
            on_finished=finished,
            autostart=False,
        )
        try:
            self._watch_monitor_window(monitor_window)
            self._monitor_windows[job_id] = monitor_window
            if visible:
                monitor_window.show()
                monitor_window.start()
            else:
                monitor_window.start(hidden=True)
        except BaseException:
            if self._monitor_windows.get(job_id) is monitor_window:
                self._monitor_windows.pop(job_id, None)
            monitor_window.close()
            raise

    @pyqtSlot(str)
    def open_monitor_window(self, job_id: str) -> None:
        """Show the single active monitor window for ``job_id``."""
        job_id = str(job_id)
        monitor_window = self._monitor_windows.get(job_id)
        if monitor_window is None:
            pending_launch = self._pending_launch_for_job(job_id)
            if pending_launch is not None:
                self.register_launch_job(job_id, pending_launch)
                monitor_window = pending_launch
        if monitor_window is not None:
            self._show_monitor_window(monitor_window)
            return

        job = self._source.job(job_id)
        if job is None or not job.attachable:
            return
        self._create_attached_monitor(job)

    def open_result_window(self, job_id: str, parent: QWidget) -> None:
        """Show completed result tabs using the existing monitor or saved files."""
        job_id = str(job_id)
        monitor = self._monitor_windows.get(job_id)
        if monitor is not None:
            # A live monitor already has the original output and INFO pages.
            self._show_monitor_window(monitor)
            return
        window = self._result_windows.get(job_id)
        if window is not None:
            self._show_monitor_window(window)
            return

        job = self._source.job(job_id)
        if not _can_load_result(job):
            return

        def display(loaded: tuple[Any, Any]) -> None:
            result, saved_output = loaded
            self._ensure_current_result(job_id, job)
            # Displaying a historical result is not a workspace adoption.
            self._store_result(job_id, _result_version(job), result)
            self._set_result_in_views(job_id, result)
            window = CompletedResultWindow(
                result, title=f"Results — {job.dataset or job.id}",
                saved_output=saved_output, task_name=job.task,
            )
            self._result_windows[job_id] = window
            window.destroyed.connect(
                lambda *_args, key=job_id, target=window:
                    self._result_window_destroyed(key, target)
            )
            self._show_monitor_window(window)

        try:
            cached, operation = self._result_operation(job, job_id)

            def load_with_output():
                result = resolve_operation(operation)
                return result, read_saved_output(result)

            run_modal_task(
                parent, load_with_output,
                title="Loading Saved Output" if cached else "Loading Calculation Results",
                label="Restoring output and INFO pages…" if cached else "Loading result files and output…",
                on_success=display,
            )
        except Exception as exc:  # noqa: BLE001 - saved-result presentation boundary
            QMessageBox.warning(parent, "Cannot Open Result Window", str(exc))

    def _result_window_destroyed(
        self, job_id: str, window: CompletedResultWindow,
    ) -> None:
        if self._result_windows.get(job_id) is window:
            self._result_windows.pop(job_id, None)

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
        monitor_window = self._monitor_windows.get(job_id)
        if monitor_window is not None:
            self._show_monitor_window(monitor_window)
            return

        job = self._source.job(job_id)
        if (
            job is None
            or not job.can_retry_download
        ):
            return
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
        except Exception as exc:  # noqa: BLE001 - application result boundary
            self._reload_job(job.id)
            QMessageBox.warning(view, "Postprocessing Failed", str(exc))
            return False
        self._reload_job(job.id)
        self._result_cache.invalidate(job.id)
        self._publish_result(job.id, result, select_result=False)
        return True

    def _publish_result(
        self,
        job_id: str,
        result: Any,
        *,
        select_result: bool,
    ) -> None:
        job = self._source.job(job_id)
        self._load_errors.pop(job_id, None)
        if _can_load_result(job):
            self._store_result(job_id, _result_version(job), result)
        if self._result_adopter is not None:
            self._result_adopter(job_id, result, select_result)
        self._set_result_in_views(job_id, result)

    def _set_result_in_views(self, job_id: str, result: Any) -> None:
        if result is not None:
            job = self._source.job(job_id)
            if job is not None:
                self._cached_presentations[job_id] = _result_version(job)
        if not is_session_job_id(job_id):
            for view in self._live_views():
                view.set_result(job_id, result)

    def _load_result_requested(
        self,
        view: PersistentJobsWidget,
        job_id: str,
    ) -> None:
        job = self._source.job(job_id)
        if (
            job is None
            or not job.is_final
            or job.can_retry_download
        ):
            return
        def publish(result: Any) -> Any:
            # All adoption and synchronous presentation signals run on the GUI
            # thread, while the existing Working dialog is still visible.
            self._ensure_current_result(job_id, job)
            self._publish_result(job_id, result, select_result=True)
            self.resultOpened.emit(job_id)
            return result

        try:
            cached, operation = self._result_operation(job, job_id)
            if cached:
                publish(operation())
            else:
                run_modal_task(
                    view, operation,
                    title="Loading Calculation Result",
                    label="Loading result files…",
                    on_success=publish,
                )
        except Exception as exc:  # noqa: BLE001 - persisted/backend data boundary
            QMessageBox.warning(view, "Result Load Failed", str(exc))

    def _refresh_result_requested(
        self, view: PersistentJobsWidget, job_id: str,
    ) -> None:
        """Force a file reread for browser preview, without adopting it in the workspace."""
        job = self._source.job(job_id)
        if not _can_load_result(job):
            return
        revision = _result_version(job)
        self._load_errors.pop(job_id, None)  # Explicit Refresh retries failed parses.
        self._result_cache.invalidate(job_id)
        _cached, reread = self._result_operation(job, job_id, refresh=True)

        def publish(result: Any) -> Any:
            self._ensure_current_result(job_id, job)
            self._store_result(job_id, _result_version(job), result)
            self._set_result_in_views(job_id, result)
            return result

        try:
            run_modal_task(
                view, reread,
                title="Refreshing Calculation Result",
                label="Reading result files…",
                on_success=publish,
            )
        except Exception as exc:  # noqa: BLE001 - persisted/backend data boundary
            self._load_errors[job_id] = (revision, str(exc))
            view.set_result_error(job_id, str(exc))
            QMessageBox.warning(view, "Result Refresh Failed", str(exc))

    def reassign_runs(
        self, projects, job_ids: tuple[str, ...], project_id: str | None,
        *, expected_project_ids: dict[str, str | None],
    ) -> None:
        self._source.reassign_runs(
            projects, job_ids, project_id, expected_project_ids=expected_project_ids
        )
