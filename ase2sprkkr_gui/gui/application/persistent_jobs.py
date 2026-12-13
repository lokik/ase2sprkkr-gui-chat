"""Track ASE2SPRKKR runs in both application stores behind one GUI-facing API."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from kkrunner import MemoryRunStore, RunFileState
from ase2sprkkr import ResultLoader
from ase2sprkkr.outputs.task_result import run_result_version
from kkrunner.projects import ProjectRepository
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import CorruptRunRecord, RunRecord
from ase2sprkkr.outputs.project_results import (
    attach_project_run,
    finish_project_files,
    load_project_result,
    retry_project_postprocessing,
)
from ase2sprkkr.sprkkr.projects import (
    project_execution_manager,
)
from ase2sprkkr_gui.gui.application.imported_project_results import (
    assignment_path, assignments, reference_id, reassign_references, remove_reference,
)

from ase2sprkkr_gui.gui.application.saved_output import inspectable_stdout
from ase2sprkkr_gui.gui.application.run_file_deletion import FileDeletionPlan
from ase2sprkkr_gui.gui.application.run_file_cleanup import (
    referenced_file_deletion as plan_referenced_file_deletion,
    remote_file_review as inspect_remote_file_review,
    cleanup_remote_files as perform_remote_file_cleanup,
    delete_confirmed_local_files, can_delete_run_files,
)

logger = logging.getLogger(__name__)

_FINAL_FILE_STATES = frozenset(state.value for state in RunFileState if state.is_terminal)
JobChangedListener = Callable[[tuple[str, ...]], None]
_SESSION_PREFIX = "session/"


def is_session_job_id(job_id: str) -> bool:
    return job_id.startswith(_SESSION_PREFIX)


def job_id_for_record(record: RunRecord) -> str:
    """Encode the store namespace in the existing string-valued GUI identity.

    Run ids cannot contain slashes, so the two namespaces cannot collide.
    """
    prefix = _SESSION_PREFIX if isinstance(record.store, MemoryRunStore) else ""
    return prefix + str(record.id)


def project_run_manager(projects: ProjectRepository) -> RunManager:
    """Use ASE2SPRKKR's storage policy with KKRunner's shared run manager."""
    return project_execution_manager(project_repository=projects)


def _execution_target(record: RunRecord) -> str:
    """Describe transport and native backend separately."""
    transport = record.execution.target
    backend = record.execution.backend
    label = "Local" if transport.is_local else f"{transport.kind.upper()} · {transport.host}"
    if not record.execution.available:
        return f"{label} · unavailable backend/connection ({backend.name})"
    if backend.name == "psij":
        executor_name = dict(backend.options).get("executor_name", "slurm")
        return (f"PSI/J · {executor_name}" if transport.is_local
                else f"{label} · PSI/J {executor_name}")
    if backend.name == "kkrunner":
        return f"{label} · supervised"
    return label


def _attachment_availability(record: RunRecord) -> tuple[bool, str | None]:
    """Explain whether the monitor can follow execution or finish its files."""
    if not record.is_active:
        return False, None
    if record.file_state == RunFileState.READY:
        return False, "Prepared files can be processed locally."
    if record.file_state == RunFileState.POSTPROCESSING:
        return False, "Interrupted postprocessing can be retried locally."
    if record.file_state.is_finalizing:
        return (True, None) if record.execution.target.available else (
            False, "The saved filesystem target is unavailable.",
        )
    if not record.execution.available:
        return False, "The saved backend or connection is unavailable; local result files can still be viewed."
    if record.execution.backend_id is None:
        return (
            False,
            "No backend identity has been saved for this calculation yet. "
            "Refresh statuses to attempt submission recovery.",
        )
    stream_paths = record.files.outputs.stream_paths(remote=not record.execution.target.is_local)
    reason = record.execution.backend.reattach_unavailable_reason(
        record.execution.backend_id, stream_paths=stream_paths,
    )
    return reason is None, reason


def _cancellation_availability(record: RunRecord) -> tuple[bool, str | None]:
    """Offer cancellation only while a native calculation can still be stopped."""
    if record.state.is_terminal:
        return False, "Execution has finished; file processing cannot be cancelled as a native job."
    if not record.execution.available:
        return False, "The saved backend or connection is unavailable."
    token = record.execution.backend_id
    if token is None:
        return False, "This calculation has no saved process reference to cancel."
    reason = record.execution.backend.cancel_unavailable_reason(token)
    return reason is None, reason


@dataclass(frozen=True)
class PersistentJob:
    """Stable presentation model for one tracked ASE2SPRKKR run."""

    id: str
    state: str
    created_at: str
    updated_at: str
    task: str
    directory: str
    dataset: str | None
    target: str
    return_code: int | None
    message: str | None
    file_state: str
    file_failure_phase: str | None = None
    file_message: str | None = None
    result_files_state: str | None = None
    finished_at: str | None = None
    attachable: bool = False
    reattach_unavailable_reason: str | None = None
    failure_phase: str | None = None
    project_id: str | None = None
    profile: str | None = None
    cancelable: bool = False
    cancel_unavailable_reason: str | None = None
    imported_path: str | None = None
    imported_key: str | None = None
    native_version: tuple | None = None
    can_delete_files: bool = False
    can_inspect_output: bool = False

    @property
    def result_version(self) -> tuple[Any, ...]:
        """Read eligibility is separate from the immutable native parse identity."""
        if self.native_version is not None:
            return self.native_version + (self.is_final, self.can_retry_download)
        if self.imported_key is not None:
            return (self.imported_key, self.result_files_state)
        return (self.result_files_state, self.finished_at,
                self.state, self.file_state, self.return_code)

    @property
    def started_at(self) -> str:
        return self.created_at

    @property
    def is_final(self) -> bool:
        return self.file_state in _FINAL_FILE_STATES or self.imported_path is not None

    @property
    def is_finalizing(self) -> bool:
        return RunFileState(self.file_state).is_finalizing

    @property
    def can_retry_download(self) -> bool:
        """Whether an explicit retry of failed output transfer is meaningful."""
        return self.file_state == "failed" and self.file_failure_phase == "download"

    @property
    def can_retry_postprocessing(self) -> bool:
        """Whether failed result processing can be retried without execution."""
        return (
            self.file_state in ("ready", "postprocessing")
            or (self.file_state == "failed" and self.file_failure_phase == "postprocessing")
        )

    @classmethod
    def from_run_record(cls, record: RunRecord) -> "PersistentJob":
        state = record.state.value
        finished_at = record.finished_at
        metadata = record.metadata.get("ase2sprkkr", {})
        attachable, reattach_unavailable_reason = _attachment_availability(record)
        cancelable, cancel_unavailable_reason = _cancellation_availability(record)
        return cls(
            id=job_id_for_record(record),
            state=state,
            created_at=str(record.created_at),
            updated_at=str(record.updated_at),
            task=str(metadata.get("task") or "Unknown").upper(),
            directory=str(record.execution.directory.local),
            dataset=(None if metadata.get("dataset") is None else str(metadata["dataset"])),
            target=_execution_target(record),
            return_code=record.return_code,
            message=record.message,
            file_state=record.file_state.value,
            file_failure_phase=None if record.file_failure_phase is None else record.file_failure_phase.value,
            file_message=record.file_message,
            result_files_state=record.files.outputs.availability_state,
            finished_at=None if finished_at is None else str(finished_at),
            attachable=attachable,
            reattach_unavailable_reason=reattach_unavailable_reason,
            native_version=run_result_version(record),
            failure_phase=(None if record.failure_phase is None else record.failure_phase.value),
            project_id=record.project_id,
            profile=metadata.get("profile"),
            cancelable=cancelable,
            cancel_unavailable_reason=cancel_unavailable_reason,
            can_delete_files=can_delete_run_files(record),
            can_inspect_output=inspectable_stdout(record) is not None,
        )

    @classmethod
    def from_external_reference(
        cls, key: str, project_id: str | None, files,
    ) -> "PersistentJob":
        """Project-visible result backed by a file, not a fabricated run."""
        stdout = files.outputs.stdout
        path = Path(stdout.local_path)
        fingerprint = stdout.version.fingerprint
        timestamp = (datetime.fromtimestamp(fingerprint.mtime_ns / 1e9, timezone.utc).isoformat()
                     if fingerprint is not None else files.outputs.captured_at)
        files_state = None if path.is_file() else "missing"
        return cls(
            id=reference_id(key), state="imported", file_state="done", created_at=timestamp,
            updated_at=timestamp, task="—", directory=str(path.parent),
            dataset=path.name, target="External file", return_code=None,
            message=(
                "Imported output: original execution status and settings are unknown. "
                "Finish time is estimated from the file's last modification time."
            ),
            finished_at=timestamp if fingerprint is not None else None,
            result_files_state=files_state,
            project_id=project_id,
            imported_path=str(path),
            imported_key=key,
            can_delete_files=True,
        )


class PersistentJobSource:
    """Read model and command adapter for ASE2SPRKKR runs and imported results.

    RunManager owns execution state; the stores own records. This source
    caches their presentation, resolves GUI ids and delegates explicit
    commands. Reading or refreshing it never starts a Run observer.
    """

    def __init__(
        self, manager: RunManager, *, projects: ProjectRepository,
        session_manager: RunManager,
    ) -> None:
        self._manager = manager
        self._session_manager = session_manager
        self._projects = projects
        self._unreadable_records: set[Path] = set()
        self._import_warning: str | None = None
        # Serialize authoritative read -> projection -> cache publication.
        # Readers only need the short cache lock, never the history I/O lock.
        self._update_lock = Lock()
        self._lock = Lock()
        self._jobs: dict[str, PersistentJob] = {}
        self._listeners: set[JobChangedListener] = set()

        self.reload()

    def _target(self, job_id: str):
        """Resolve a GUI job id to the manager and its native record id."""
        if is_session_job_id(job_id):
            return self._session_manager, job_id[len(_SESSION_PREFIX):]
        return self._manager, job_id

    def record(self, job_id: str):
        """Return the authoritative record for a GUI job identity."""
        manager, run_id = self._target(job_id)
        return manager.store.get(run_id)

    def subscribe(self, listener: JobChangedListener) -> Callable[[], None]:
        """Subscribe to metadata changes and return an unsubscribe callback."""
        with self._lock:
            self._listeners.add(listener)

        def unsubscribe() -> None:
            with self._lock:
                self._listeners.discard(listener)

        return unsubscribe

    def _notify(self, changed: tuple[str, ...] | None) -> None:
        if changed is None:
            return
        with self._lock:
            listeners = tuple(self._listeners)
        for listener in listeners:
            try:
                listener(changed)
            except Exception:  # noqa: BLE001 - subscriber isolation boundary
                logger.exception("Persistent-job listener failed")

    def jobs(self) -> tuple[PersistentJob, ...]:
        """Return cached history without backend or filesystem I/O."""
        with self._lock:
            return tuple(self._jobs.values())

    def job(self, job_id: str) -> PersistentJob | None:
        with self._lock:
            return self._jobs.get(str(job_id))

    @property
    def history_warning(self) -> str | None:
        with self._lock:
            count = len(self._unreadable_records)
            import_warning = self._import_warning
        warnings = []
        if count:
            records = "record could not be read and is" if count == 1 else "records could not be read and are"
            warnings.append(
                f"{count} stored run {records} not shown "
                "in the history. The original files were not changed. "
                "See the application log for their paths and errors."
            )
        if import_warning:
            warnings.append(import_warning)
        return "\n".join(warnings) or None

    @property
    def import_warning(self) -> str | None:
        with self._lock:
            return self._import_warning

    @staticmethod
    def _project(record):
        return PersistentJob.from_run_record(record) if record is not None and "ase2sprkkr" in record.metadata else None

    def _publish(self, loaded, unreadable, *, complete=False, imports=False, import_warning=None):
        """Commit a complete snapshot or selected updates under the cache lock.

        None means no change; an empty tuple means only the warning changed.
        """
        with self._lock:
            ids = loaded.keys()
            if complete:
                ids = ids | self._jobs.keys()
            elif imports:
                ids = ids | {key for key in self._jobs if key.startswith("external:")}
            changed = tuple(key for key in ids if self._jobs.get(key) != loaded.get(key))
            for key in changed:
                if (job := loaded.get(key)) is None:
                    self._jobs.pop(key, None)
                else:
                    self._jobs[key] = job
            count = len(self._unreadable_records)
            if complete:
                self._unreadable_records = unreadable
            else:
                self._unreadable_records.update(unreadable)
            warning_changed = count != len(self._unreadable_records)
            if complete or imports:
                warning_changed |= self._import_warning != import_warning
                self._import_warning = import_warning
            return changed if changed or warning_changed else None

    def reload(self) -> tuple[PersistentJob, ...]:
        """Reload authoritative metadata without starting another runner."""
        self._refresh_jobs()
        return self.jobs()

    def reload_imports(self) -> None:
        self._refresh_jobs((), imports=True)

    def _refresh_jobs(self, job_ids=None, *, imports=False):
        """Read a complete history or selected records and/or imported references."""
        complete = job_ids is None
        with self._update_lock:
            unreadable = set()

            def on_error(error):
                logger.warning("Skipping unreadable persistent run: %s", error)
                unreadable.add(error.path)

            loaded = {}
            if complete:
                for manager in (self._manager, self._session_manager):
                    for record in manager.store.runs(on_error=on_error):
                        if (job := self._project(record)) is not None:
                            loaded[job.id] = job
            else:
                for job_id in job_ids:
                    try:
                        loaded[job_id] = self._project(self.record(job_id))
                    except (FileNotFoundError, KeyError, CorruptRunRecord) as exc:
                        if isinstance(exc, CorruptRunRecord):
                            on_error(exc)
                        loaded[job_id] = None
            import_warning = None
            if complete or imports:
                try:
                    imported = assignments(self._projects)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    path = assignment_path(self._projects)
                    logger.warning("Skipping unreadable imported-result associations %s: %s", path, exc)
                    import_warning = (
                        f"Imported-result associations could not be read: {path}. "
                        "The original file was not changed. For an unsupported format, "
                        "archive the old file and explicitly import the results again."
                    )
                    imported = {}
                for key, (project_id, files) in imported.items():
                    job = PersistentJob.from_external_reference(key, project_id, files)
                    loaded[job.id] = job
            changed = self._publish(loaded, unreadable, complete=complete, imports=imports,
                                    import_warning=import_warning)
        self._notify(changed)

    def job_changed(self, job_id) -> PersistentJob | None:
        """Read one authoritative record and publish its changed presentation."""
        job_id = job_id if isinstance(job_id, str) else job_id_for_record(job_id)
        if job_id.startswith("external:"):
            self.reload_imports()
        else:
            self._refresh_jobs((job_id,))
        return self.job(job_id)

    def refresh(self) -> tuple[PersistentJob, ...]:
        """Ask the managers to refresh their own records, then update the view."""
        for manager in (self._manager, self._session_manager):
            manager.refresh(on_error=lambda error: logger.warning("Skipping unreadable persistent run: %s", error))
        return self.reload()

    def attach(
        self,
        job_id: str,
        *,
        callback=None,
        output_listener=None,
    ) -> Any:
        """Attach to native execution whose output publication is pending."""
        manager, run_id = self._target(str(job_id))
        return attach_project_run(
            manager,
            run_id,
            callback=callback,
            output_listener=output_listener,
        )

    def cancel(self, job_id: str) -> PersistentJob | None:
        """Ask the backend to stop the native process, then refresh its record."""
        try:
            manager, run_id = self._target(str(job_id))
            manager.cancel(run_id)
        finally:
            job = self.job_changed(str(job_id))
        return job

    def referenced_file_deletion(self, job_id: str) -> FileDeletionPlan:
        """Return the deletable files and their current reference/snapshot state."""
        manager, run_id = self._target(str(job_id))
        return plan_referenced_file_deletion(
            manager, self._projects, run_id, self.job(str(job_id)),
        )

    def remote_file_review(self, job_id: str) -> FileDeletionPlan:
        manager, run_id = self._target(str(job_id))
        return inspect_remote_file_review(manager, run_id)

    def cleanup_remote_files(
        self, record: RunRecord, confirmed: FileDeletionPlan,
    ) -> tuple[dict, ...]:
        manager, _ = self._target(job_id_for_record(record))
        return perform_remote_file_cleanup(manager, record, confirmed)

    def forget(
        self, job_id: str, *, force: bool = False, confirmed: FileDeletionPlan | None = None,
    ) -> Any:
        """Remove a history/reference entry; optionally delete reviewed local files.

        File cleanup is strictly opt-in and happens before removing the record so
        a file-removal failure leaves a retriable history entry.
        """
        job_id = str(job_id)
        job = self.job(job_id)
        manager, run_id = self._target(job_id)
        if confirmed is not None:
            delete_confirmed_local_files(manager, self._projects, run_id, job, confirmed=confirmed)

        if job is not None and job.imported_path is not None:
            remove_reference(self._projects, job.imported_key)
            self.reload_imports()
            return job
        removed = manager.forget(run_id, force=force)
        self.job_changed(job_id)
        return removed

    def finish_files(self, job_id: str) -> Any:
        """Finish a published run's files without an execution observer."""
        try:
            manager, run_id = self._target(str(job_id))
            return finish_project_files(manager, run_id)
        finally:
            self.job_changed(str(job_id))

    def retry_postprocessing(self, job_id: str) -> Any:
        """Reprocess persisted output files without executing the run again."""
        try:
            manager, run_id = self._target(str(job_id))
            return retry_project_postprocessing(manager, run_id)
        finally:
            self.job_changed(str(job_id))

    def reassign_runs(self, project_id: str | None, *, expected_project_ids) -> None:
        """Move the confirmed selection, publishing current history once."""
        tracked, imported = {}, {}
        for job_id, expected in expected_project_ids.items():
            if is_session_job_id(job_id):
                raise ValueError("Session runs are not project history")
            if job_id.startswith("external:"):
                job = self.job(job_id)
                if job is None:
                    raise KeyError(job_id)
                imported[job.imported_key] = expected
            else:
                tracked[job_id] = expected
        try:
            if tracked:
                self._projects.reassign_runs(tracked, project_id, expected_project_ids=tracked)
            if imported:
                reassign_references(self._projects, project_id, expected_project_ids=imported)
        finally:
            # The two stores are independent: publish even a partially successful move.
            self._refresh_jobs(tracked, imports=bool(imported))

    def load_result(self, job_id: str) -> Any:
        job = self.job(str(job_id))
        if job is not None and job.imported_path is not None:
            _, files = assignments(self._projects)[job.imported_key]
            return ResultLoader().load_captured_import(files)
        manager, run_id = self._target(str(job_id))
        result = load_project_result(manager, run_id, allow_unparsed=True)
        # Re-read authoritative metadata; never publish the snapshot captured
        # before parsing over a newer record.
        self.job_changed(job_id)
        return result
