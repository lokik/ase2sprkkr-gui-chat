"""Qt-independent presentation models for calculation results."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from ase2sprkkr import TaskResult
from ase2sprkkr.outputs import OutputOnlyResult
from ase2sprkkr.outputs.result_options import OutputFileOption

from ase2sprkkr_gui.gui.application.operation_results import EmptySpheresCount

from ase2sprkkr_gui.gui.application.result_action_policy import (
    ResultActionAvailability,
    result_action_availability,
)
from ase2sprkkr_gui.gui.application.result_artifacts import resolve_result_value
from ase2sprkkr_gui.gui.application.result_store import ResultRecord, ResultStore

logger = logging.getLogger(__name__)

_TASK_LABELS = {
    "empty_spheres": "Empty spheres",
}


@dataclass(frozen=True)
class ResultValuePresentation:
    """Presentation-safe metadata for one result output value."""

    value: Any | None
    name: str
    info: str
    summary: str
    actions: tuple[str, ...] = ()
    warning: str | None = None
    always_visible: bool = False


@dataclass(frozen=True)
class ResultPresentation:
    """Rendered content and actions for one selected result."""

    result_id: int | None
    values: tuple[ResultValuePresentation, ...] = ()
    file_warning: str | None = None
    actions: ResultActionAvailability = field(default_factory=ResultActionAvailability)


@dataclass(frozen=True)
class ResultTreeNode:
    """Qt-independent node in the calculation-result selector."""

    label: str
    result_id: int | None = None
    children: tuple["ResultTreeNode", ...] = ()
    structure_id: int | None = None


@dataclass(frozen=True)
class ResultTreeModel:
    """Complete lightweight selector model plus the selected result presentation."""

    roots: tuple[ResultTreeNode, ...] = ()
    selected_result_id: int | None = None
    selected: ResultPresentation | None = None


@dataclass
class _MutableTreeNode:
    label: str
    result_id: int | None = None
    children: list["_MutableTreeNode"] = field(default_factory=list)
    structure_id: int | None = None

    def freeze(self) -> ResultTreeNode:
        return ResultTreeNode(
            self.label,
            self.result_id,
            tuple(child.freeze() for child in self.children),
            self.structure_id,
        )


def _result_label(record: ResultRecord) -> str:
    result = record.result
    task = _TASK_LABELS.get(record.task_name, record.task_name.upper())
    output = record.output_path
    if output is None and isinstance(result, TaskResult):
        output = result.output_file
    output_name = Path(str(output)).name if output else ""
    return " — ".join(part for part in (task, output_name) if part)


def _error_value(name: str, exc: Exception | None = None) -> ResultValuePresentation:
    detail = f": {exc}" if exc else ""
    return ResultValuePresentation(
        value=None,
        name=f"{name} ⚠",
        info="",
        summary="Unavailable",
        warning=f"Could not display this output{detail}",
        always_visible=True,
    )


def _present_value(
    key: str,
    value: Any,
    *,
    warning: str | None = None,
    disable_actions: bool = False,
) -> ResultValuePresentation:
    try:
        name = str(value.display_name)
        raw_info = value.info
        info = str(raw_info) if raw_info else ""
        summary = str(value.value_label())
    except Exception as exc:
        logger.exception("Failed to display output value %r", key)
        return _error_value(f"{key}: unavailable", exc)

    try:
        actions = tuple(str(action) for action in value.actions())
        if disable_actions:
            # Missing historical data cannot be read or copied, but navigating
            # to the containing directory remains safe and useful.
            actions = tuple(a for a in actions if a == "open_directory")
    except Exception as exc:
        logger.exception("Failed to load actions for output value %r", key)
        action_warning = f"Actions could not be loaded: {exc}"
        return ResultValuePresentation(
            value=value,
            name=name,
            info=info,
            summary=summary,
            actions=(),
            warning="\n\n".join(part for part in (warning, action_warning) if part),
            always_visible=True,
        )

    if warning:
        name = f"{name} ⚠"
    return ResultValuePresentation(
        value=value,
        name=name,
        info=info,
        summary=summary,
        actions=actions,
        warning=warning,
        always_visible=isinstance(value, (OutputFileOption, EmptySpheresCount)),
    )


def present_result(
    result: Any | None,
    *,
    result_id: int | None = None,
    record: ResultRecord | None = None,
    store: ResultStore | None = None,
    actions: ResultActionAvailability | None = None,
    result_only: bool = False,
) -> ResultPresentation | None:
    """Convert result values into presentation data.

    The completed-run monitor requests only task-declared scientific results;
    the main result browser continues to expose every managed output file.
    """
    if result is None:
        return None

    try:
        values = result.result_values if result_only else result.output_values
        items = list(values.items())
    except Exception as exc:
        logger.exception("Failed to load result output values")
        return ResultPresentation(
            result_id=result_id,
            values=(_error_value("Output values could not be loaded", exc),),
            actions=actions or ResultActionAvailability(),
        )

    values: list[ResultValuePresentation] = []
    has_replaced_result_file = False
    has_unavailable_result_file = False
    for key, value in items:
        name = str(key)

        resolved = resolve_result_value(store, record, value)
        has_replaced_result_file |= resolved.replaced
        has_unavailable_result_file |= resolved.unavailable
        values.append(
            _present_value(
                name,
                resolved.value,
                warning=resolved.warning,
                disable_actions=resolved.disable_actions,
            )
        )

    file_warning = None
    if has_replaced_result_file:
        file_warning = (
            "⚠ Historical result files were overwritten. Showing current contents "
            "only where a current recorded result is available; these are not "
            "the original data from the selected calculation."
        )
    elif has_unavailable_result_file:
        file_warning = "⚠ Some historical result files are no longer available."

    if isinstance(result, OutputOnlyResult):
        warning = (
            "⚠ The calculation output could not be parsed completely: "
            f"{result.parse_error}. Showing the captured output file only. "
            "Scientific result actions are unavailable."
        )
        file_warning = "\n\n".join(part for part in (warning, file_warning) if part)

    return ResultPresentation(
        result_id=result_id,
        values=tuple(values),
        file_warning=file_warning,
        actions=actions or ResultActionAvailability(),
    )


def present_result_record(
    store: ResultStore,
    record: ResultRecord,
    *,
    current_structure_id: int | None,
    current_state_id: int | None,
) -> ResultPresentation:
    availability = result_action_availability(
        store,
        record,
        current_structure_id=current_structure_id,
        current_state_id=current_state_id,
    )
    presentation = present_result(
        record.result,
        result_id=record.id,
        record=record,
        store=store,
        actions=availability,
    )
    assert presentation is not None
    return presentation


def _imported_scf_sources(store: ResultStore, imported: tuple[ResultRecord, ...]) -> dict[int, ResultRecord]:
    """Group imported results by a unique current SCF source for this tree only.

    Matching does not change provenance. Copied potentials may match by digest,
    but additional structure dependencies must agree and ambiguous SCFs cannot
    become parents.
    """
    candidates = {}
    consumers = []
    for record in imported:
        if record.task_name == "empty_spheres" or (
            record.task_name == "scf" and record.output_state_id is None
        ):
            continue
        state = store.state_for_result(record)
        if state is None or state.potential_version is None or not state.potential_version.available:
            continue
        if record.task_name == "scf":
            candidates.setdefault(state.potential_version.digest, []).append((record, state))
        else:
            consumers.append((record, state))

    @cache
    def current(state_id):
        state = store.state(state_id)
        return state.potential_version.is_current(state.potential_path)

    sources = {}
    for record, state in consumers:
        matching = candidates.get(state.potential_version.digest, ())
        if not matching or not current(state.id):
            continue
        source = None
        for candidate, scf_state in matching:
            if scf_state.source_dependencies != state.source_dependencies or not current(scf_state.id):
                continue
            if source is not None:
                break
            source = candidate
        else:
            if source is not None:
                sources[record.id] = source
    return sources


def present_result_tree(
    store: ResultStore,
    *,
    current_structure_id: int | None,
    current_state_id: int | None,
    selected_result_id: int | None = None,
) -> ResultTreeModel:
    """Project exact provenance into a Qt-independent selector tree."""
    result_nodes: dict[int, _MutableTreeNode] = {}
    records: dict[int, ResultRecord] = {}
    directory_nodes: list[_MutableTreeNode] = []

    for directory in store.import_directories:
        imported = store.imported_results(directory)
        if not imported:
            continue
        directory_node = _MutableTreeNode(directory or "(unknown directory)")
        directory_nodes.append(directory_node)
        # Create every node first: output discovery can import DOS before
        # SCF, and a later import can introduce the matching SCF source.
        for record in imported:
            records[record.id] = record
            result_nodes[record.id] = _MutableTreeNode(
                _result_label(record), result_id=record.id,
            )
        sources = _imported_scf_sources(store, imported)
        for record in imported:
            source = sources.get(record.id)
            parent = result_nodes.get(source.id) if source is not None else None
            (parent.children if parent is not None else directory_node.children).append(
                result_nodes[record.id]
            )

    roots: list[_MutableTreeNode] = []
    formula_counts: dict[str, int] = {}
    for structure in store.structures:
        structure_records = store.structure_results(structure.id)
        if not structure_records:
            continue

        structure_node = _MutableTreeNode(
            structure.formula,
            structure_id=structure.id,
        )
        for record in structure_records:
            records[record.id] = record
            node = _MutableTreeNode(_result_label(record), result_id=record.id)
            result_nodes[record.id] = node

            if record.task_name in {"scf", "empty_spheres"}:
                structure_node.children.append(node)
                continue

            source = store.potential_source_result(record.input_state_id)
            parent = result_nodes.get(source.id) if source is not None else None
            (parent.children if parent is not None else structure_node.children).append(node)

        if structure_node.children:
            number = formula_counts.get(structure.formula, 0) + 1
            formula_counts[structure.formula] = number
            if number > 1:
                structure_node.label = f"{structure.formula} ({number})"
            roots.append(structure_node)

    roots.extend(directory_nodes)

    if store.unstructured_results:
        unknown = _MutableTreeNode("Unknown structure")
        roots.append(unknown)
        for record in store.unstructured_results:
            records[record.id] = record
            node = _MutableTreeNode(_result_label(record), result_id=record.id)
            unknown.children.append(node)
            result_nodes[record.id] = node

    target_id = selected_result_id if selected_result_id in records else None
    if target_id is None:
        active = store.latest_result_for_state(current_state_id)
        if active is not None and active.id in records:
            target_id = active.id
    if target_id is None and records:
        target_id = max(records)

    selected = (
        present_result_record(
            store,
            records[target_id],
            current_structure_id=current_structure_id,
            current_state_id=current_state_id,
        )
        if target_id is not None
        else None
    )
    return ResultTreeModel(
        roots=tuple(root.freeze() for root in roots),
        selected_result_id=target_id,
        selected=selected,
    )
