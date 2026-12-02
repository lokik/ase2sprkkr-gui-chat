"""Persist associations for imported outputs, independent of execution jobs."""
from __future__ import annotations

import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from kkrunner.support.durability import durable_mkdir, durable_write_json
from kkrunner.support.file_locks import FileLock


def assignment_path(projects) -> Path:
    return projects.directory.parent / "imported_result_projects.json"


def result_key(record) -> str | None:
    """Stable identity based on output path and captured file digest."""
    if record.output_path is None:
        return None
    version = record.output_version
    digest = version.digest if version is not None else None
    return f"{Path(record.output_path).expanduser().resolve()}::{digest or ''}"


def reference_parts(key: str) -> tuple[str, str]:
    """Decode the recorded output pathname and digest."""
    path, digest = key.rsplit("::", 1)
    return path, digest


def assignments(projects) -> dict[str, str | None]:
    file = assignment_path(projects)
    try:
        values = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(values, dict):
        raise ValueError("Invalid imported-result project associations")
    return {str(k): None if v is None else str(v) for k, v in values.items()}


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
    keys = [key for record in records if (key := result_key(record)) is not None]
    if not keys:
        return 0
    with _update_assignments(projects) as mapping:
        mapping.update({key: project_id for key in keys})
    return len(keys)


def reference_id(key: str) -> str:
    """Stable identity for an external file reference, never an execution run ID."""
    return "external:" + sha256(key.encode("utf-8")).hexdigest()


def reassign_references(projects, destination: str | None, *, expected_project_ids) -> None:
    """Move file references without changing an actual calculation run."""
    if destination is not None:
        projects.project(destination)
    with _update_assignments(projects) as mapping:
        for key, expected in expected_project_ids.items():
            if mapping[key] != expected:
                raise ValueError(f"Project assignment changed for {key}")
        mapping.update(dict.fromkeys(expected_project_ids, destination))


def remove_reference(projects, key: str) -> None:
    """Forget only the project reference, not the physical output file."""
    with _update_assignments(projects) as mapping:
        del mapping[key]


def _save_assignments(projects, mapping: dict[str, str | None]) -> None:
    path = assignment_path(projects)
    durable_mkdir(path.parent, parents=True, exist_ok=True)
    durable_write_json(path, mapping, mode=0o600, indent=2)
