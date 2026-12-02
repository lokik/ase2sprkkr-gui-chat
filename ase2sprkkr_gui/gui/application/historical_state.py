"""Resolve reusable historical calculation state without mutating a workspace."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from kkrunner.files import FileVersion
from ase2sprkkr_gui.gui.application.result_loading import (
    LoadedResult,
    load_potential_version,
    require_potential_version_current,
)
from ase2sprkkr_gui.gui.application.result_store import CalculationStateRecord, ResultStore


@dataclass(frozen=True)
class ExistingHistoricalState:
    """A historical input already represented by a recorded calculation state."""

    atoms: Any
    state: CalculationStateRecord


@dataclass(frozen=True)
class NewHistoricalPotential:
    """A user-approved POTFIL version not yet represented in the result lineage."""

    atoms: Any
    parent_state: CalculationStateRecord
    potential_version: FileVersion


@dataclass(frozen=True)
class HistoricalStateAlreadyActive:
    """The approved historical calculation input is already the active state."""


HistoricalStateResolution = Union[
    ExistingHistoricalState,
    NewHistoricalPotential,
    HistoricalStateAlreadyActive,
]


def _state_for_result(store: ResultStore, result_id: int) -> CalculationStateRecord:
    record = store.result(result_id)
    state_id = record.output_state_id or record.input_state_id
    if state_id is None:
        raise ValueError("The selected result has no reusable calculation input.")
    return store.state(state_id)


def _require_source_dependencies(state: CalculationStateRecord) -> None:
    for path, version in state.source_dependencies:
        require_potential_version_current(path, version)


def _load_state_version(
    version: FileVersion, state: CalculationStateRecord
) -> Any:
    if state.source_dependencies:
        (host_path, host_version), = state.source_dependencies
        host = load_potential_version(host_path, host_version).potential
    else:
        snapshot = state.structure_snapshot
        host = snapshot.info.get("sprkkr_embedding_host") if snapshot is not None else None
    if host is not None:
        return load_potential_version(state.potential_path, version, embedding_host=host)
    return load_potential_version(state.potential_path, version)


def _restore_state_atoms(
    state: CalculationStateRecord, *,
    reusable_loaded: LoadedResult | None = None,
) -> Any:
    version = state.potential_version
    if (
        version is not None
        and version.available
        and reusable_loaded is not None
        and reusable_loaded.atoms is not None
        and reusable_loaded.potential_error is None
        and reusable_loaded.parsed_potential_version == version
        and reusable_loaded.potential_path == Path(state.potential_path).expanduser().absolute()
        and reusable_loaded.source_dependencies == state.source_dependencies
    ):
        # The loader verified these atoms against the very same file version.
        # Still reject a modification made after parsing / during publication.
        require_potential_version_current(state.potential_path, version)
        _require_source_dependencies(state)
        return reusable_loaded.atoms
    if version is not None and version.available:
        return _load_state_version(version, state)
    if state.structure_snapshot is not None:
        _require_source_dependencies(state)
        return state.structure_snapshot.to_atoms()
    raise ValueError("The selected result no longer has a reusable calculation input.")


def resolve_historical_state(
    store: ResultStore,
    result_id: int,
    *,
    active_state_id: int | None = None,
    expected_potential: tuple[Path, FileVersion] | None = None,
    reusable_loaded: LoadedResult | None = None,
) -> HistoricalStateResolution:
    """Resolve the physical input for a historical result without mutating ``store``.

    When ``expected_potential`` is supplied it represents an explicit user-approved
    version of the result's POTFIL path. The function loads exactly that version.
    If the version is not represented by an existing state, the returned resolution
    asks the controller to create a child of the historical state; doing so remains
    part of the controller's atomic mutation boundary.
    """
    state = _state_for_result(store, result_id)
    if expected_potential is None:
        return ExistingHistoricalState(
            atoms=_restore_state_atoms(state, reusable_loaded=reusable_loaded),
            state=state,
        )

    if state.potential_path is None:
        raise ValueError("The selected result has no reusable potential.")
    state_path = Path(state.potential_path).expanduser().resolve()
    expected_path, expected_version = expected_potential
    if expected_path != state_path:
        raise ValueError("The approved potential does not belong to this result.")

    if active_state_id is not None:
        active = store.state(active_state_id)
        if (
            active.structure_id == state.structure_id
            and active.potential_path is not None
            and Path(active.potential_path).expanduser().resolve() == state_path
            and active.potential_version == expected_version
            and active.source_dependencies == state.source_dependencies
        ):
            require_potential_version_current(state_path, expected_version)
            _require_source_dependencies(active)
            return HistoricalStateAlreadyActive()

    if state.potential_version == expected_version:
        target_state = state
    else:
        target_state = store.state_for_potential_version(
            state_path, expected_version,
            structure_id=state.structure_id,
            source_dependencies=state.source_dependencies,
        )

    atoms = _load_state_version(expected_version, target_state or state)
    if target_state is not None:
        return ExistingHistoricalState(atoms=atoms, state=target_state)
    return NewHistoricalPotential(
        atoms=atoms,
        parent_state=state,
        potential_version=expected_version,
    )
