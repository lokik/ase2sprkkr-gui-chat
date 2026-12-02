"""File cleanup coordination for saved runs and imported results.

This module only handles files. Forgetting a run belongs to PersistentJobSource.
A preview is advisory: references and file identities are rechecked at deletion.
KKRunner remains authoritative for run records and remote file operations.
"""
from __future__ import annotations

import logging
from kkrunner.client.file_access import deletion_candidates, inspect_remote_files, delete_remote_files
from kkrunner.files import FileEntry
from kkrunner.files.paths import file_references, local_path_identities, local_references
from kkrunner.files.transport import requires_file_transfer
from kkrunner.runs import FailurePhase, RunManager, RunRecord, RunState
from typing import Any

from kkrunner.runs.conflicts import (
    filesystem_namespace, referenced_paths,
    same_filesystem_namespace,
)
from ase2sprkkr_gui.gui.application.imported_project_results import assignments
from ase2sprkkr_gui.gui.application.run_file_deletion import (
    FileDeletionPlan, classify_deletion, delete_local_files,
    plan_file_deletion,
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
    host = None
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
        if reviewed is None and _has_remote_files(record):
            host = record.execution.target.host
        ignored_key = None
        ignored_run_key = record.key

    reference_details = _run_references(runs, ignored_run_key)
    for key, imported_ref in imported.items():
        if key == ignored_key:
            continue
        refs = file_references(imported_ref.files.namespace_entries(), manifest=imported_ref.files)
        label = f"Imported result (project {imported_ref.project_id or 'unassigned'})"
        for reference in local_references(refs, local_path_identities):
            reference_details.setdefault(reference, {})["import", key] = label
    return plan_file_deletion(candidate_kinds, references=reference_details, host=host, reviewed=reviewed)


def _run_references(runs, ignored_key, *, remote_of=None):
    references = {}
    namespace = filesystem_namespace(remote_of) if remote_of is not None else None
    for record in runs:
        if record.key == ignored_key:
            continue
        if remote_of is not None and (
            record.execution.target.is_local
            or not same_filesystem_namespace(namespace, filesystem_namespace(record))
        ):
            continue
        metadata = record.metadata.get("ase2sprkkr", {})
        label = (
            f"Run {record.id} ({metadata.get('dataset') or 'unknown dataset'}, "
            f"project {record.project_id or 'unassigned'})"
        )
        for reference in referenced_paths(record, remote=remote_of is not None):
            references.setdefault(reference, {})["run", record.key] = label
    return references


def remote_file_review(manager: RunManager, job_id: str, job: Any) -> FileDeletionPlan:
    """Inspect remote files; the caller runs blocking SSH work off the GUI thread."""
    if job is None or job.imported_path is not None or not job.is_final:
        raise ValueError("Remote deletion is available only for finished tracked SSH runs")
    record = manager.store.get(str(job_id))
    _require_safe_cleanup(record)
    if not _has_remote_files(record):
        raise ValueError("This run has no separate remote filesystem")
    return classify_deletion(
        inspect_remote_files(record),
        _run_references(manager.file_reference_records(), record.key, remote_of=record),
        host=record.execution.target.host,
    )

def capture_remote_cleanup(manager: RunManager, job_id: str, job: Any) -> Any:
    """Keep the run's connection and manifest after its history is removed."""
    if job is None or not job.is_final or job.imported_path is not None:
        raise ValueError("Remote cleanup requires a finished persisted run")
    record = manager.store.get(str(job_id))
    _require_safe_cleanup(record)
    if not _has_remote_files(record):
        raise ValueError("This run has no separate remote filesystem")
    return record


def cleanup_remote_files(manager, record, confirmed: FileDeletionPlan) -> tuple[dict, ...]:
    """Best-effort post-forget cleanup under the existing file reservation."""
    entries = tuple(FileEntry(remote_path=item["path"], kind=item["kind"])
                    for item in confirmed.observations)
    approved, skipped = {}, []
    try:
        with manager.file_mutation(entries, remote_of=record):
            current = classify_deletion(
                confirmed.observations,
                _run_references(manager.file_reference_records(), record.key, remote_of=record),
            )
            for item in confirmed.observations:
                path = item["path"]
                if confirmed.same_references(current, path):
                    approved[path] = item
                else:
                    skipped.append({"path": path, "status": "skipped",
                                    "message": "Other run references changed since confirmation"})
            if approved:
                skipped.extend(delete_remote_files(record, approved))
    except Exception as exc:  # noqa: BLE001 - optional SSH operation boundary
        logger.warning("Remote cleanup failed on %s: %s", record.execution.target.host, exc)
        completed = {item["path"] for item in skipped}
        skipped.extend({"path": item["path"], "status": "skipped", "message": str(exc)}
                       for item in confirmed.observations if item["path"] not in completed)
    return tuple(skipped)


def delete_confirmed_local_files(manager, projects, job_id, job, *, confirmed: FileDeletionPlan):
    """Revalidate the selected declaration and its reference identities."""
    if not confirmed.observations:
        raise ValueError("File deletion requires a confirmed file preview")
    entries = tuple(FileEntry(local_path=item["path"], kind=item["kind"])
                    for item in confirmed.observations)
    with manager.file_mutation(entries):
        current = referenced_file_deletion(manager, projects, job_id, job, reviewed=confirmed.observations)
        if current.observations != current.select():
            raise RuntimeError("Referenced files changed since confirmation; review them again")
        if any(not confirmed.same_references(current, item["path"]) for item in current.observations):
            raise RuntimeError("Shared file references changed since confirmation; review them again")
        delete_local_files(confirmed.observations)
