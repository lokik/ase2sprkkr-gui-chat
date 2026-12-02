"""Plan explicit local-file removal for persisted runs and imported results.

A manifest lists references rather than exclusive ownership.  The preview
separates files referenced only by this record from shared local files and
files that must never be offered for deletion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from kkrunner.files.queries import remote_file_cleanup
from kkrunner.files.paths import FileReference


@dataclass(frozen=True)
class FileDeletionPlan:
    """Original observations and the independent shared-reference classification."""

    observations: tuple[dict, ...] = ()
    remote: tuple[str, ...] = ()
    shared_referrers: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def select(self, *, status="ok", kind=None, shared=None) -> tuple[dict, ...]:
        return tuple(item for item in self.observations
                     if item["status"] == status
                     and (kind is None or item.get("kind") == kind)
                     and (shared is None or (item["path"] in self.shared_referrers) == shared))

    def referrers(self, path: str) -> tuple[str, ...]:
        return self.shared_referrers.get(path, ())


@dataclass(frozen=True)
class RemoteFileReview:
    """Remote identities observed asynchronously; no SSH work occurs in the dialog."""

    host: str
    snapshots: tuple[dict, ...]
    referrers: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    unavailable: tuple[tuple[str, str], ...] = ()

    def referrers_for(self, path: str) -> tuple[str, ...]:
        return self.referrers.get(path, ())


def reference_labels(references, path, *, directory):
    """None means unshared; an empty tuple may still denote a shared path."""
    candidate = FileReference(path, directory=directory)
    matches = [labels for reference, labels in references.items() if candidate.overlaps(reference)]
    return tuple(sorted({label for labels in matches for label in labels})) if matches else None


def plan_file_deletion(
    candidates: Mapping[str, str],
    *,
    references: Mapping[FileReference, Iterable[str]],
    remote_references: Iterable[str] = (),
    reviewed: Iterable[dict] | None = None,
) -> FileDeletionPlan:
    """Classify original observations against the current declared namespace."""
    if reviewed is None:
        observations = remote_file_cleanup(dict(sorted(candidates.items())))
    else:
        observations = [
            item if item.get("kind") == candidates.get(item["path"]) else dict(item, status="skipped")
            for item in reviewed
        ]
    shared = {}
    for item in observations:
        if item["status"] == "ok":
            path = item["path"]
            labels = reference_labels(references, path, directory=item["kind"] == "directory")
            if labels is not None:
                shared[path] = labels
    return FileDeletionPlan(tuple(observations), tuple(sorted(set(remote_references))), shared)


def delete_local_files(snapshots: Iterable[dict]) -> None:
    """Preflight every selected path, then remove files or complete directories.

    Recursive targets are only explicitly reviewed directory entries; never
    infer a recursive deletion from a path merely containing selected files.
    """
    expected = {snap["path"]: snap for snap in snapshots}
    outcomes = remote_file_cleanup(
        {path: item["kind"] for path, item in expected.items()}, expected=expected,
        require_all=True,
    )
    if any(item["status"] in ("changed", "missing") for item in outcomes):
        raise RuntimeError("A file changed since the displayed last-modified times; review the deletion list again")
    for result in outcomes:
        if result["status"] != "deleted":
            raise OSError(
                f"Could not delete {result['path']}: "
                f"{result.get('message') or result['status']}"
            )
