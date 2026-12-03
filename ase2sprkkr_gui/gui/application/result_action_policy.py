"""Restore, recompute and continuation policy for historical calculation results."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kkrunner.files import FileVersion
from kkrunner.files.paths import normalized_local_path
from ase2sprkkr_gui.gui.application.result_store import (
    ResultRecord,
    ResultStore,
)


@dataclass(frozen=True)
class ResultAction:
    """One result action already resolved against the active workspace."""

    label: str
    expected_potential: tuple[Path, FileVersion] | None = None


@dataclass(frozen=True)
class ResultActionAvailability:
    """Actions that may currently be offered for one historical result."""

    use_state: ResultAction | None = None
    recompute: ResultAction | None = None


@dataclass(frozen=True)
class NewCalculationSource:
    """Result whose exact provenance state should source a new branch."""

    result_id: int | None = None


def result_action_availability(
    store: ResultStore,
    record: ResultRecord,
    *,
    current_structure_id: int | None,
    current_state_id: int | None,
) -> ResultActionAvailability:
    """Resolve restore/recompute actions for the current workspace state."""
    state = store.state_for_result(record)
    active_state = store.state(current_state_id) if current_state_id is not None else None
    different_state = state is not None and state.id != current_state_id
    different_structure = (
        state is not None and state.structure_id != current_structure_id
    )

    use_state = None
    if state is not None:
        recorded = state.potential_version
        expected = None
        if recorded is not None and recorded.available:
            path = Path(normalized_local_path(state.potential_path))
            current = FileVersion.capture(path, previous=recorded)
            if current.available:
                expected = (path, current)
        changed = expected is not None and expected[1] != recorded
        already_active = changed and active_state is not None and active_state.matches_potential(
            *expected, structure_id=state.structure_id,
            source_dependencies=state.source_dependencies,
        )
        if (different_state or changed) and not already_active and (
            expected is not None or state.structure_snapshot is not None
        ):
            if changed:
                label = "Continue with current version of this potential"
            elif expected is not None and not different_structure:
                label = "Use this potential"
            else:
                label = "Use this structure"
            use_state = ResultAction(label, expected)

    can_recompute = bool(
        record.task_name
        and record.task_name != "empty_spheres"
        and record.input_parameters is not None
        and current_structure_id is not None
    )
    recompute = None
    if can_recompute:
        if different_structure:
            label = "Recompute on current structure"
        elif different_state:
            label = "Recompute on current potential"
        else:
            label = "Recompute"
        recompute = ResultAction(label)

    return ResultActionAvailability(use_state=use_state, recompute=recompute)


def new_calculation_source(
    store: ResultStore,
    structure_id: int,
    *,
    current_structure_id: int | None,
    current_state_id: int | None,
) -> NewCalculationSource | None:
    """Resolve a structure node without treating result completion order as authority.

    The active structure always means its active state. For a historical
    structure, continuation is automatic only when all represented results belong
    to one lineage branch. The deepest represented state in that branch is then
    unambiguous; any result attached to that state is an equivalent resolver key.
    Multiple branches require explicit state activation first.
    """
    if structure_id == current_structure_id and current_state_id is not None:
        return NewCalculationSource()

    target = source = None
    for record in reversed(store.results):
        if record.imported:
            continue
        state = store.state_for_result(record)
        if state is None or state.structure_id != structure_id:
            continue
        if target is not None and state.branch_id != target.branch_id:
            return None
        # State IDs grow along each branch; result completion order need not.
        if target is None or state.id > target.id:
            target, source = state, record
    return NewCalculationSource(source.id) if source is not None else None
