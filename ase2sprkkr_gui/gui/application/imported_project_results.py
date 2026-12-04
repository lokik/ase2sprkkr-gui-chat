"""Persist associations for imported outputs, independent of execution jobs."""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from kkrunner.files import FileManifest

from kkrunner.support.durability import durable_unlink, durable_write_json
from kkrunner.support.file_locks import FileLock


def assignment_path(projects) -> Path:
    return projects.directory.parent / "imported_result_projects.json"


def result_key(record) -> str | None:
    """Identify one immutable external capture, not just its stdout bytes."""
    files = record.files
    if files is None or files.outputs.captured_at is None or files.outputs.stdout is None:
        return None
    stdout = files.outputs.stdout
    if stdout.local_path is None or stdout.version is None or not stdout.version.available:
        return None
    return f"{stdout.local_path}::{files.outputs.captured_at}"


def assignments(projects) -> dict[str, tuple[str | None, FileManifest]]:
    file = assignment_path(projects)
    try:
        values = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(values, dict) or any(not isinstance(value, dict) for value in values.values()):
        raise ValueError("Unsupported imported-result associations; archive the old file and explicitly import the results again.")
    return {key: (value['project_id'], FileManifest.from_dict(value['files']))
            for key, value in values.items()}


def discard_unreadable_assignments(projects) -> bool:
    """Explicitly remove an incompatible association file, never a valid one."""
    path = assignment_path(projects)
    with FileLock(path.with_suffix(".lock")):
        try:
            assignments(projects)
        except (ValueError, KeyError, TypeError):
            durable_unlink(path)
            return True
    return False


@contextmanager
def _update_assignments(projects):
    """Serialize read/check/write across threads and GUI instances."""
    with FileLock(assignment_path(projects).with_suffix(".lock")):
        mapping = assignments(projects)
        yield mapping
        _save_assignments(projects, mapping)


def assign(projects, records, project_id: str) -> int:
    """Assign output references to one existing project."""
    projects.project(project_id)
    captures = {key: record.files for record in records if (key := result_key(record)) is not None}
    if not captures:
        return 0
    with _update_assignments(projects) as mapping:
        for key, files in captures.items():
            mapping[key] = (project_id, mapping[key][1] if key in mapping else files)
    return len(captures)


def reference_id(key: str) -> str:
    """Stable identity for an external file reference, never an execution run ID."""
    return "external:" + sha256(key.encode("utf-8")).hexdigest()


def reassign_references(projects, destination: str | None, *, expected_project_ids) -> None:
    """Move file references without changing an actual calculation run."""
    if destination is not None:
        projects.project(destination)
    with _update_assignments(projects) as mapping:
        for key, expected in expected_project_ids.items():
            if mapping[key][0] != expected:
                raise ValueError(f"Project assignment changed for {key}")
        for key in expected_project_ids:
            mapping[key] = (destination, mapping[key][1])


def remove_reference(projects, key: str) -> None:
    """Forget only the project reference, not the physical output file."""
    with _update_assignments(projects) as mapping:
        del mapping[key]


def _save_assignments(projects, mapping) -> None:
    path = assignment_path(projects)
    durable_write_json(path, {key: {'project_id': project, 'files': asdict(files)}
                              for key, (project, files) in mapping.items()}, indent=2)
