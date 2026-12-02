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
    shared_referrers: Mapping[str, Mapping] = field(default_factory=dict)
    host: str | None = None

    def select(self, *, status="ok", kind=None, shared=None) -> tuple[dict, ...]:
        return tuple(item for item in self.observations
                     if item["status"] == status
                     and (kind is None or item.get("kind") == kind)
                     and (shared is None or (item["path"] in self.shared_referrers) == shared))

    def referrers(self, path: str) -> tuple[str, ...]:
        return tuple(sorted(set(self.shared_referrers.get(path, {}).values())))

    def confirmed(self, paths) -> FileDeletionPlan:
        paths = set(paths)
        return FileDeletionPlan(
            tuple(item for item in self.select() if item["path"] in paths),
            {path: refs for path, refs in self.shared_referrers.items() if path in paths},
        )

    def same_references(self, other, path):
        return self.shared_referrers.get(path, {}).keys() == other.shared_referrers.get(path, {}).keys()


def classify_deletion(observations, references, *, host=None):
    """Match actual reference identities; labels are presentation only."""
    shared = {}
    for item in observations:
        if item["status"] == "ok":
            path = item["path"]
            candidate = FileReference(path, directory=item["kind"] == "directory")
            matches = {(owner, ref): label
                       for ref, owners in references.items() if candidate.overlaps(ref)
                       for owner, label in owners.items()}
            if matches:
                shared[path] = matches
    return FileDeletionPlan(tuple(observations), shared, host)


def plan_file_deletion(candidates, *, references, host=None, reviewed=None):
    if reviewed is None:
        reviewed = remote_file_cleanup(dict(sorted(candidates.items())))
    else:
        reviewed = [item if item.get("kind") == candidates.get(item["path"])
                    else dict(item, status="skipped") for item in reviewed]
    return classify_deletion(reviewed, references, host=host)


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
