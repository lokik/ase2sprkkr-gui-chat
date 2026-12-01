"""Resolve historical result-file artifacts against the current filesystem."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kkrunner.files import FileState
from ase2sprkkr.outputs.result_options import OutputFileOption
from ase2sprkkr_gui.gui.application.result_store import ResultRecord, ResultStore


@dataclass(frozen=True)
class ResolvedResultValue:
    """Filesystem-resolved value used to build result presentation data."""

    value: Any
    warning: str | None = None
    disable_actions: bool = False
    replaced: bool = False
    unavailable: bool = False


def resolve_result_value(
    store: ResultStore | None,
    record: ResultRecord | None,
    value: Any,
) -> ResolvedResultValue:
    """Resolve one captured output value without involving a Qt view."""
    result_file = record.file_version(value) if record is not None else None
    if result_file is None:
        if record is not None and record.files is not None and isinstance(value, OutputFileOption):
            return ResolvedResultValue(
                value, warning="No file identity was captured for this result.",
                disable_actions=True, unavailable=True,
            )
        return ResolvedResultValue(value)

    state = result_file.state(value.path())
    if state is FileState.OVERWRITTEN:
        current_value = (
            store.current_value_for_result_file(value.path())
            if store is not None
            else None
        )
        return ResolvedResultValue(
            current_value if current_value is not None else value,
            warning=(
                f"The historical result file {Path(value.path()).name} was overwritten. "
                + ("Showing the current contents; these are not the original data "
                   "from the selected calculation." if current_value is not None
                   else "The original data are unavailable.")
            ),
            disable_actions=current_value is None,
            replaced=True,
        )
    if state is FileState.MISSING:
        return ResolvedResultValue(
            value,
            warning=(
                "The historical result file no longer exists, so its original "
                "contents are unavailable."
            ),
            disable_actions=True,
            unavailable=True,
        )
    if state is FileState.UNAVAILABLE:
        return ResolvedResultValue(
            value,
            warning=(
                "The historical result file cannot currently be inspected, so "
                "its contents are unavailable."
            ),
            disable_actions=True,
            unavailable=True,
        )
    return ResolvedResultValue(value)
