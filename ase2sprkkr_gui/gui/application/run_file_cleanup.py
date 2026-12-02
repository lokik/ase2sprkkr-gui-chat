"""File cleanup coordination for saved runs and imported results.

This module only handles files. Forgetting a run belongs to PersistentJobSource.
A preview is advisory: references and file identities are rechecked at deletion.
KKRunner remains authoritative for run records and remote file operations.
"""
from __future__ import annotations

import logging
from kkrunner.client.file_access import deletion_candidates, inspect_remote_files, delete_remote_files
from kkrunner.files import FileEntry
from kkrunner.files.paths import FileReference, local_path_identities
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


def can_delete_run_files(record: RunRecord) -> bool:
    """File ownership has ended and native execution cannot still be writing."""
    return not record.is_active and (
        record.state.is_terminal
        or (record.state == RunState.NEW and record.execution.backend_id is None
            and record.file_failure_phase == FailurePhase.PREPROCESSING)
    )


def _require_safe_cleanup(record: RunRecord) -> None:
    if not can_delete_run_files(record):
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
        candidate_kinds = deletion_candidates(record.files, selected=reviewed)
        if reviewed is None and _has_remote_files(record):
            host = record.execution.target.host
        ignored_key = None
        ignored_run_key = record.key

    if reviewed is not None and (candidate_kinds.keys() != reviewed.keys()
                                 or any(candidate_kinds[path] != item["kind"] for path, item in reviewed.items())):
        raise RuntimeError("Referenced files changed since confirmation; review them again")
    if not candidate_kinds:
        return FileDeletionPlan(host=host)
    reference_details = _run_references(manager.file_reference_records(), ignored_run_key, describe=reviewed is None)
    for key, (project_id, files) in imported.items():
        if key == ignored_key:
            continue
        label = f"Imported result (project {project_id or 'unassigned'})" if reviewed is None else None
        for entry in (*files.inputs, *files.outputs.entries):
            if entry.local_path is None:
                continue
            for path in local_path_identities(entry.local_path):
                reference_details.setdefault(FileReference(path, directory=entry.kind == "directory"), {})["import", key] = label
    if reviewed is not None:
        return classify_deletion(reviewed.values(), reference_details)
    return plan_file_deletion(candidate_kinds, references=reference_details, host=host)


def _run_references(runs, ignored_key, *, remote_of=None, describe=True):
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
        label = (
            f"Run {record.id} ({record.metadata.get('ase2sprkkr', {}).get('dataset') or 'unknown dataset'}, "
            f"project {record.project_id or 'unassigned'})"
        ) if describe else None
        for reference in referenced_paths(record, remote=remote_of is not None):
            references.setdefault(reference, {})["run", record.key] = label
    return references


def remote_file_review(manager: RunManager, job_id: str) -> FileDeletionPlan:
    """Inspect the authoritative run on the caller's SSH worker."""
    record = manager.store.get(job_id)
    _require_safe_cleanup(record)
    if not _has_remote_files(record):
        raise ValueError("This run has no separate remote filesystem")
    observations = inspect_remote_files(record)
    references = (_run_references(manager.file_reference_records(), record.key, remote_of=record)
                  if any(item["status"] == "ok" for item in observations) else {})
    return classify_deletion(observations, references, host=record.execution.target.host)


def cleanup_remote_files(manager, record, confirmed: FileDeletionPlan) -> tuple[dict, ...]:
    """Best-effort post-forget cleanup under the existing file reservation."""
    approved, skipped = {}, []
    try:
        _require_safe_cleanup(record)
        entries = tuple(FileEntry(remote_path=item["path"], kind=item["kind"])
                        for item in confirmed.observations)
        with manager.file_mutation(entries, remote_of=record):
            current = classify_deletion(
                confirmed.observations,
                _run_references(manager.file_reference_records(), record.key, remote_of=record, describe=False),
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
    expected = {item["path"]: item for item in confirmed.observations}
    if not expected or len(expected) != len(confirmed.observations):
        raise ValueError("File deletion requires a confirmed file preview")
    entries = tuple(FileEntry(local_path=path, kind=item["kind"]) for path, item in expected.items())
    with manager.file_mutation(entries):
        current = referenced_file_deletion(manager, projects, job_id, job, reviewed=expected)
        if any(not confirmed.same_references(current, path) for path in expected):
            raise RuntimeError("Shared file references changed since confirmation; review them again")
        delete_local_files(expected)
