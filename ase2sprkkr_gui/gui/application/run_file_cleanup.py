"""File cleanup coordination for saved runs and imported results.

This module only handles files. Forgetting a run belongs to PersistentJobSource.
A preview is advisory: references and file identities are rechecked at deletion.
KKRunner remains authoritative for run records and remote file operations.
"""
from __future__ import annotations

import logging
import posixpath
from kkrunner.client.file_access import deletion_candidates, inspect_remote_files, delete_remote_files
from kkrunner.files import FileEntry
from kkrunner.files.paths import file_references, local_path_identities, local_references
from kkrunner.files.transport import requires_file_transfer
from kkrunner.runs import DuplicateSubmissionError
from kkrunner.runs import FailurePhase, RunManager, RunRecord, RunState
from typing import Any

from kkrunner.runs.conflicts import (
    FileReference, filesystem_namespace, referenced_paths,
    same_filesystem_namespace,
)
from ase2sprkkr_gui.gui.application.imported_project_results import assignments
from ase2sprkkr_gui.gui.application.run_file_deletion import (
    FileDeletionPlan, RemoteFileReview, delete_local_files,
    plan_file_deletion, reference_labels,
)

logger = logging.getLogger(__name__)


def _has_remote_files(record):
    target = record.execution.target
    return target.available and requires_file_transfer(target, shared_filesystem=record.files.shared_filesystem)


def _require_safe_cleanup(record: RunRecord) -> None:
    if record.is_active or not (
        record.state.is_terminal
        or (record.state == RunState.NEW and record.execution.backend_id is None
            and record.file_failure_phase == FailurePhase.PREPROCESSING)
    ):
        raise RuntimeError("Files of active or unknown calculations cannot be deleted")


def referenced_file_deletion(manager: RunManager, projects: Any, job_id: str, job: Any, *, reviewed=None) -> FileDeletionPlan:
    """Preview explicit local-file cleanup using authoritative persisted refs.

    Other saved records are detected regardless of project or application.
    Shared local files may only be deleted through explicit selection and
    an additional GUI warning.
    """
    job_id = str(job_id)
    if job is None:
        raise KeyError(job_id)
    if not job.is_final:
        raise RuntimeError("Files of active or unknown calculations cannot be deleted")

    runs = manager.file_reference_records()
    imported = assignments(projects)
    remote: tuple[str, ...] = ()
    if job.imported_path is not None:
        if job.imported_key not in imported:
            raise RuntimeError("The imported result reference has changed; refresh first")
        candidate_kinds = {job.imported_path: "file"}
        ignored_key = job.imported_key
        ignored_run_key = None
    else:
        record = manager.store.get(job_id)
        _require_safe_cleanup(record)
        candidate_kinds = deletion_candidates(record.files)
        remote = tuple(sorted(deletion_candidates(record.files, remote=True))) if reviewed is None and _has_remote_files(record) else ()
        ignored_key = None
        ignored_run_key = record.key

    reference_details: dict[FileReference, set[str]] = {}
    for record in runs:
        if record.key == ignored_run_key:
            continue
        metadata = record.metadata.get("ase2sprkkr", {})
        label = (
            f"Run {record.id} ({metadata.get('dataset') or 'unknown dataset'}, "
            f"project {record.project_id or 'unassigned'})"
        )
        for reference in referenced_paths(record, remote=False):
            reference_details.setdefault(reference, set()).add(label)

    for key, imported_ref in imported.items():
        if key == ignored_key:
            continue
        refs = file_references(imported_ref.files.namespace_entries(), manifest=imported_ref.files)
        label = f"Imported result (project {imported_ref.project_id or 'unassigned'})"
        for reference in local_references(refs, local_path_identities):
            reference_details.setdefault(reference, set()).add(label)
    return plan_file_deletion(
        candidate_kinds, references=reference_details, remote_references=remote, reviewed=reviewed,
    )


def _remote_reference_details(manager: RunManager, record: RunRecord) -> dict[FileReference, tuple[str, ...]]:
    """Other persisted runs referencing the same execution filesystem."""
    references: dict[FileReference, set[str]] = {}
    namespace = filesystem_namespace(record)
    for other in manager.file_reference_records():
        if (
            other.key == record.key
            or other.execution.target.is_local
            or not same_filesystem_namespace(namespace, filesystem_namespace(other))
        ):
            continue
        metadata = other.metadata.get("ase2sprkkr", {})
        label = (
            f"Run {other.id} ({metadata.get('dataset') or 'unknown dataset'}, "
            f"project {other.project_id or 'unassigned'})"
        )
        for reference in referenced_paths(other, remote=True):
            references.setdefault(reference, set()).add(label)
    return {reference: tuple(sorted(labels)) for reference, labels in references.items()}


def _remote_labels(references, snapshot):
    return reference_labels(references, posixpath.normpath(snapshot["path"]),
                            directory=snapshot["kind"] == "directory")

def remote_file_review(manager: RunManager, job_id: str, job: Any) -> RemoteFileReview:
    """Inspect remote files; the caller runs blocking SSH work off the GUI thread."""
    if job is None or job.imported_path is not None or not job.is_final:
        raise ValueError("Remote deletion is available only for finished tracked SSH runs")
    record = manager.store.get(str(job_id))
    _require_safe_cleanup(record)
    if not _has_remote_files(record):
        raise ValueError("This run has no separate remote filesystem")
    referrers = _remote_reference_details(manager, record)
    replies = inspect_remote_files(record)
    snapshots = []
    unavailable = []
    for item in replies:
        if item["status"] == "ok":
            snapshots.append(item)
        else:
            unavailable.append((
                item["path"], item.get("message") or item["status"],
            ))
    details = {snap["path"]: labels for snap in snapshots
               if (labels := _remote_labels(referrers, snap)) is not None}
    return RemoteFileReview(record.execution.target.host, tuple(snapshots), details, tuple(unavailable))


def capture_remote_cleanup(manager: RunManager, job_id: str, job: Any) -> Any:
    """Keep the run's connection and manifest after its history is removed."""
    if job is None or not job.is_final or job.imported_path is not None:
        raise ValueError("Remote cleanup requires a finished persisted run")
    record = manager.store.get(str(job_id))
    _require_safe_cleanup(record)
    if not _has_remote_files(record):
        raise ValueError("This run has no separate remote filesystem")
    return record


def cleanup_remote_files(
    manager: RunManager, record: RunRecord, review: RemoteFileReview,
    selected_files: tuple[str, ...],
) -> tuple[dict, ...]:
    """Best-effort *post-forget* SSH cleanup; never used by local-file deletion.

    The caller schedules this outside the blocking deletion workflow.
    Shared-reference changes since the preview cause only the affected
    remote path to be skipped. The record is already removed by this point.
    """
    snapshots = {snapshot["path"]: snapshot for snapshot in review.snapshots}
    entries = tuple(FileEntry(remote_path=path, kind=snapshots[path]["kind"])
                    for path in selected_files if path in snapshots)
    try:
        with manager.file_mutation(entries, remote_of=record):
            return _cleanup_reserved_remote_files(manager, record, review, selected_files, snapshots)
    except DuplicateSubmissionError as exc:
        return tuple({"path": path, "status": "skipped", "message": str(exc)}
                     for path in selected_files)


def _cleanup_reserved_remote_files(manager, record, review, selected_files, snapshots):
    references = _remote_reference_details(manager, record)
    approved = {}
    skipped = []
    for path in selected_files:
        snapshot = snapshots.get(path)
        if snapshot is None:
            skipped.append({"path": path, "status": "skipped",
                            "message": "Not present in the inspected remote file list"})
            continue
        if review.referrers.get(path) != _remote_labels(references, snapshot):
            skipped.append({"path": path, "status": "skipped",
                            "message": "Other run references changed since confirmation"})
            continue
        approved[path] = snapshot
    if not approved:
        return tuple(skipped)
    try:
        outcomes = delete_remote_files(record, approved)
    except Exception as exc:  # noqa: BLE001 - background SSH I/O boundary
        logger.warning("Remote cleanup failed on %s: %s", review.host, exc)
        outcomes = tuple(
            {"path": path, "status": "skipped", "message": str(exc)}
            for path in approved
        )
    result = (*skipped, *outcomes)
    for item in result:
        if item["status"] != "deleted":
            logger.warning(
                "Remote cleanup skipped %s on %s: %s",
                item["path"], review.host, item.get("message") or item["status"],
            )
    return result


def delete_confirmed_local_files(
    manager: RunManager, projects: Any, job_id: str, job: Any, *,
    expected_file_snapshots: tuple | None,
    expected_shared_files: tuple[str, ...],
    allow_shared_files: bool,
) -> None:
    """Revalidate a user-confirmed selection before deleting any local files."""
    if not expected_file_snapshots:
        raise ValueError("File deletion requires a confirmed file preview")
    selected = {snap["path"] for snap in expected_file_snapshots}
    if len(selected) != len(expected_file_snapshots):
        raise ValueError("File deletion requires a unique selection")
    entries = tuple(FileEntry(local_path=snap["path"], kind=snap["kind"]) for snap in expected_file_snapshots)
    with manager.file_mutation(entries):
        plan = referenced_file_deletion(manager, projects, job_id, job, reviewed=expected_file_snapshots)
        if selected != {item["path"] for item in plan.select()}:
            raise RuntimeError(
                "Referenced files changed since confirmation; review them again"
            )
        shared = tuple(sorted(selected.intersection(plan.shared_referrers)))
        if shared != tuple(sorted(expected_shared_files)):
            raise RuntimeError(
                "Shared file references changed since confirmation; review them again"
            )
        if shared and not allow_shared_files:
            raise RuntimeError(
                "Deletion of files referenced by other runs requires an "
                "additional explicit confirmation"
            )
        delete_local_files(expected_file_snapshots)
