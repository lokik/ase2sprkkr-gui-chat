"""Resolve reusable historical calculation state without mutating a workspace."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kkrunner.files import FileVersion
from ase2sprkkr_gui.gui.application.result_loading import (
    LoadedResult,
    load_potential_version,
    require_potential_version_current,
)
from ase2sprkkr_gui.gui.application.result_store import CalculationStateRecord, ResultStore


@dataclass(frozen=True)
class HistoricalStateResolution:
    """Loaded input, with a new potential version only when a child is needed."""

    atoms: Any
    state: CalculationStateRecord
    new_potential_version: FileVersion | None = None


def _require_source_dependencies(state: CalculationStateRecord) -> None:
    for path, version in state.source_dependencies:
        require_potential_version_current(path, version)


def _load_state_version(
    path: Path, version: FileVersion, state: CalculationStateRecord, *,
    reusable_loaded: LoadedResult | None = None,
) -> Any:
    if (
        version.available
        and reusable_loaded is not None
        and reusable_loaded.atoms is not None
        and reusable_loaded.potential_error is None
        and reusable_loaded.parsed_potential_version == version
        and reusable_loaded.potential_path == path
        and reusable_loaded.source_dependencies == state.source_dependencies
    ):
        # Revalidate the exact source at the activation boundary.
        require_potential_version_current(path, version)
        _require_source_dependencies(state)
        return reusable_loaded.atoms
    if state.source_dependencies:
        (host_path, host_version), = state.source_dependencies
        host = load_potential_version(host_path, host_version).potential
    else:
        snapshot = state.structure_snapshot
        host = snapshot.info.get("sprkkr_embedding_host") if snapshot is not None else None
    return load_potential_version(path, version, embedding_host=host)


def resolve_historical_state(
    store: ResultStore,
    result_id: int,
    *,
    active_state_id: int | None = None,
    expected_potential: tuple[Path, FileVersion] | None = None,
    reusable_loaded: LoadedResult | None = None,
) -> HistoricalStateResolution | None:
    """Resolve the physical input for a historical result without mutating ``store``.

    When ``expected_potential`` is supplied it represents an explicit user-approved
    version of the result's POTFIL path. The function loads exactly that version.
    If the version is not represented by an existing state, the returned resolution
    supplies its new version for child creation at the controller's mutation
    boundary. None means the approved input is already active.
    """
    state = store.state_for_result(store.result(result_id))
    if state is None:
        raise ValueError("The selected result has no reusable calculation input.")
    version = state.potential_version
    if expected_potential is None and (version is None or not version.available):
        if state.structure_snapshot is None:
            raise ValueError("The selected result no longer has a reusable calculation input.")
        _require_source_dependencies(state)
        return HistoricalStateResolution(state.structure_snapshot.to_atoms(), state)

    if state.potential_path is None:
        raise ValueError("The selected result has no reusable potential.")
    path = Path(state.potential_path).expanduser().resolve()
    target = state
    if expected_potential is not None:
        expected_path, version = expected_potential
        if expected_path != path:
            raise ValueError("The approved potential does not belong to this result.")
        if active_state_id is not None:
            active = store.state(active_state_id)
            if active.matches_potential(path, version, structure_id=state.structure_id,
                                        source_dependencies=state.source_dependencies):
                require_potential_version_current(path, version)
                _require_source_dependencies(active)
                return None
        if state.potential_version != version:
            target = store.state_for_potential_version(
                path, version, structure_id=state.structure_id,
                source_dependencies=state.source_dependencies,
            )

    atoms = _load_state_version(path, version, target or state, reusable_loaded=reusable_loaded)
    return HistoricalStateResolution(atoms, target or state, version if target is None else None)
