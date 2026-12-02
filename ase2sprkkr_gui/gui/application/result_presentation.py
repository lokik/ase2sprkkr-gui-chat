"""Qt-independent presentation models for calculation results."""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ase2sprkkr import TaskResult
from ase2sprkkr.outputs import OutputOnlyResult
from ase2sprkkr.outputs.file_provenance import result_file_manifest
from ase2sprkkr.outputs.result_options import OutputFileOption

from ase2sprkkr_gui.gui.application.operation_results import EmptySpheresCount

from ase2sprkkr_gui.gui.application.result_action_policy import (
    ResultActionAvailability,
    result_action_availability,
)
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
    scientific_values: tuple[ResultValuePresentation, ...] = ()


@dataclass
class ResultTreeNode:
    """Qt-independent node in the calculation-result selector."""

    label: str
    result_id: int | None = None
    children: list["ResultTreeNode"] = field(default_factory=list)
    structure_id: int | None = None


@dataclass(frozen=True)
class ResultTreeModel:
    """Complete lightweight selector model plus the selected result presentation."""

    roots: tuple[ResultTreeNode, ...] = ()
    selected_result_id: int | None = None
    selected: ResultPresentation | None = None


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
) -> ResultValuePresentation:
    try:
        name = str(value.display_name)
        raw_info = value.info
        info = str(raw_info) if raw_info else ""
        summary = str(value.value_label())
    except Exception as exc:
        logger.exception("Failed to display output value %r", key)
        return _error_value(f"{key}: unavailable", exc)

    warning = None
    always_visible = isinstance(value, (OutputFileOption, EmptySpheresCount))
    try:
        if isinstance(value, OutputFileOption):
            actions, reason = value.actions_with_reason()
            if reason:
                warning = {
                    "recorded_version_changed": "The historical result file was overwritten; the original data are unavailable.",
                    "recorded_file_missing": "The historical result file no longer exists.",
                    "recorded_file_unavailable": "The historical result file cannot currently be inspected.",
                    "not_in_manifest": "No file identity was captured for this result.",
                    "not_observed_at_import": "This file was not available at the original import.",
                    "observed_version_changed": "The file has changed since it was imported.",
                    "imported_provenance": "Association with this imported output is inferred, not verified.",
                }.get(reason, "The file cannot be used for this result.")
                if "open_unverified" in actions:
                    warning += " The current file can be opened or plotted separately, without the original calculation's context."
        else:
            actions = tuple(str(action) for action in value.actions())
        if warning:
            name = f"{name} ⚠"
    except Exception as exc:
        logger.exception("Failed to load actions for output value %r", key)
        actions, warning, always_visible = (), f"Actions could not be loaded: {exc}", True
    return ResultValuePresentation(
        value=value,
        name=name,
        info=info,
        summary=summary,
        actions=actions,
        warning=warning,
        always_visible=always_visible,
    )


def present_result(
    result: Any | None,
    *,
    result_id: int | None = None,
    actions: ResultActionAvailability | None = None,
    include_scientific: bool = False,
) -> ResultPresentation | None:
    """Present each named value once, optionally selecting scientific tabs too."""
    if result is None:
        return None

    presented = {}

    def project(attribute):
        try:
            items = list(getattr(result, attribute).items())
        except Exception as exc:
            logger.exception("Failed to load result output values")
            return (_error_value("Output values could not be loaded", exc),)
        for key, value in items:
            if key not in presented:
                presented[key] = _present_value(str(key), value)
        return tuple(presented[key] for key, _ in items)

    values = project("output_values")
    scientific = project("result_values") if include_scientific else ()
    file_warning = ("⚠ Some result files are no longer available or have unverified provenance."
                    if any(isinstance(item.value, OutputFileOption) and item.warning for item in values)
                    else None)

    if isinstance(result, TaskResult) and (manifest := result_file_manifest(result)) is not None:
        outputs = manifest.outputs
        failures = dict.fromkeys((*outputs.failed_declarations, *(
            entry for _, entries in outputs.result_groups() for entry in entries
            if entry.availability_state == "failed")))
        if failures:
            warning = "⚠ Result collection is incomplete:\n" + "\n".join(
                f"{entry.local_path or entry.remote_path}: {entry.availability_message or 'File collection failed'}"
                for entry in failures)
            file_warning = "\n\n".join(part for part in (warning, file_warning) if part)

    if isinstance(result, OutputOnlyResult):
        warning = (
            "⚠ The calculation output could not be parsed completely: "
            f"{result.parse_error}. Showing the captured output file only. "
            "Scientific result actions are unavailable."
        )
        file_warning = "\n\n".join(part for part in (warning, file_warning) if part)

    return ResultPresentation(
        result_id=result_id,
        values=values,
        scientific_values=scientific,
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
        actions=availability,
    )
    assert presentation is not None
    return presentation


def present_result_tree(
    store: ResultStore,
    *,
    current_structure_id: int | None,
    current_state_id: int | None,
    selected_result_id: int | None = None,
) -> ResultTreeModel:
    """Project exact provenance into a Qt-independent selector tree."""
    result_nodes: dict[int, ResultTreeNode] = {}
    directory_nodes: dict[str | None, ResultTreeNode] = {}
    unknown = ResultTreeNode("Unknown structure")
    by_structure = defaultdict(list)

    for record in reversed(store.results):
        if record.imported:
            # Imports establish no execution lineage of their own.
            parent = directory_nodes.get(record.directory)
            if parent is None:
                parent = directory_nodes[record.directory] = ResultTreeNode(
                    record.directory or "(unknown directory)"
                )
        elif (state := store.state_for_result(record)) is not None:
            by_structure[state.structure_id].append(record)
            continue
        else:
            parent = unknown
        node = ResultTreeNode(_result_label(record), result_id=record.id)
        result_nodes[record.id] = node
        parent.children.append(node)

    roots: list[ResultTreeNode] = []
    formula_counts: dict[str, int] = {}
    for structure in store.structures:
        structure_records = by_structure.get(structure.id, ())
        if not structure_records:
            continue

        structure_node = ResultTreeNode(
            structure.formula,
            structure_id=structure.id,
        )
        for record in structure_records:
            node = ResultTreeNode(_result_label(record), result_id=record.id)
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

    roots.extend(directory_nodes.values())
    if unknown.children:
        roots.append(unknown)

    target_id = selected_result_id if selected_result_id in result_nodes else None
    if target_id is None:
        active = store.latest_result_for_state(current_state_id)
        if active is not None and active.id in result_nodes:
            target_id = active.id
    if target_id is None and result_nodes:
        target_id = max(result_nodes)

    selected = (
        present_result_record(
            store,
            store.result(target_id),
            current_structure_id=current_structure_id,
            current_state_id=current_state_id,
        )
        if target_id is not None
        else None
    )
    return ResultTreeModel(
        roots=tuple(roots),
        selected_result_id=target_id,
        selected=selected,
    )
