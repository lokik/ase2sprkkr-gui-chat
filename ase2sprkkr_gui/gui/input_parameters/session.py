"""Transactional editing state for the guided input-parameter dialog."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, MutableMapping
from copy import deepcopy
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Protocol

import numpy as np
from ase2sprkkr import InputParameters
from ase2sprkkr.common.configuration_transaction import ConfigurationTransaction
from ase2sprkkr.common.grammar_types.warnings import SuspiciousValueWarning
from ase2sprkkr.common.warnings import DataValidityWarning, ValidationResult, catch_warnings_of
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QUndoCommand, QUndoStack

from ase2sprkkr_gui.gui.input_parameters.bindings import (
    InputParameterPath,
    resolve_option,
    values_equal,
)

DormantKey = tuple[InputParameterPath, int]
DormantState = MutableMapping[DormantKey, Any]


class SessionTransactionPlugin(Protocol):
    """Adjust a candidate and its non-serialized editing state atomically."""

    def apply(
        self,
        before_parameters: InputParameters,
        candidate_parameters: InputParameters,
        dormant: DormantState,
    ) -> None: ...


@dataclass(frozen=True)
class _SessionSnapshot:
    """The complete state restored by one undo/redo operation."""

    parameters: InputParameters
    dormant: dict[DormantKey, Any]
    _diagnostics: tuple[ValidationResult, ...] | None = None

    @cached_property
    def diagnostics(self) -> tuple[ValidationResult, ...]:
        if self._diagnostics is not None:
            return self._diagnostics
        return tuple(self.parameters.validate("setup", report_invalid="ignore"))


def _option_values_equal(value_type: Any, left: Any, right: Any) -> bool:
    """Compare complete option values without feeding occurrence maps to a type.

    ``Option(..., all_values=True)`` returns a mapping for numbered/defaulted
    options.  A grammar type comparator describes one occurrence, not that
    wrapper mapping, so compare matching occurrences independently while still
    delegating leaf semantics (and errors) to the grammar type itself.
    """
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        if left.keys() != right.keys():
            return False
        return all(
            _option_values_equal(value_type, left[key], right[key])
            for key in left
        )
    result = value_type.is_the_same_value(left, right)
    if isinstance(result, np.ndarray):
        return bool(np.all(result))
    return bool(result)


def _changed_values(before: InputParameters, after: InputParameters, mode=False):
    """Yield differences in one projection of the non-generated parameters."""
    left = before.as_dict(only_changed=mode, copy=True) or {}
    right = after.as_dict(only_changed=mode, copy=True) or {}
    for section in dict.fromkeys((*left, *right)):
        old, new = left.get(section, {}), right.get(section, {})
        for name in dict.fromkeys((*old, *new)):
            a, b = old.get(name), new.get(name)
            if not values_equal(a, b):
                yield (section, name), (a, b)


def _history_value(value: Any) -> str:
    if value is None:
        return "Not set"
    if isinstance(value, np.ndarray):
        value = value.tolist()
    text = str(value)
    return text if len(text) <= 120 else text[:117] + "…"


class _ReplaceParametersCommand(QUndoCommand):
    def __init__(
        self,
        session: "InputParametersSession",
        before: _SessionSnapshot,
        after: _SessionSnapshot,
        changes: dict,
        *,
        text: str,
        source_page: str | None,
        path: InputParameterPath | None,
        field_index: int | None,
    ) -> None:
        super().__init__(text)
        self._session = session
        self._before = before
        self._after = after
        self.source_page = source_page
        self.path = path
        self.field_index = field_index
        self.changes = changes
        self._first_redo = True

    def description(self, *, undo: bool) -> str:
        lines = [("Undo: " if undo else "Redo: ") + self.text()]
        for path, (before, after) in list(self.changes.items())[:6]:
            name = ".".join(path)
            if path == self.path and self.field_index is not None:
                index = self.field_index
                before = before[index] if before is not None and len(before) > index else None
                after = after[index] if after is not None and len(after) > index else None
                name += f"[{index + 1}]"
            source, target = (after, before) if undo else (before, after)
            lines.append(f"{name}: {_history_value(source)} → {_history_value(target)}")
        if len(self.changes) > 6:
            lines.append(f"… and {len(self.changes) - 6} more parameters")
        return "\n".join(lines)

    def _notify_navigation(self) -> None:
        """Request navigation to the source field and first changed array element."""
        paths = tuple(dict.fromkeys(((self.path,) if self.path else ()) + tuple(self.changes)))
        indices = {}
        for path, (before, after) in self.changes.items():
            if isinstance(before, (list, tuple, np.ndarray)) and isinstance(after, (list, tuple, np.ndarray)):
                for index in range(max(len(before), len(after))):
                    if (index >= len(before) or index >= len(after)
                            or not values_equal(before[index], after[index])):
                        indices[path] = index
                        break
        if self.path is not None and self.field_index is not None:
            indices[self.path] = self.field_index
        self._session.historyApplied.emit(paths, self.source_page, indices)

    def undo(self) -> None:
        self._session._install(self._before, self.changes, reset=True)
        self._notify_navigation()

    def redo(self) -> None:
        self._session._install(
            self._after,
            self.changes,
            reset=not self._first_redo or self.path is None,
        )
        # QUndoStack.push() calls redo too. Ordinary edits must not navigate.
        if not self._first_redo:
            self._notify_navigation()
        self._first_redo = False


class InputParametersSession(QObject):
    """Own an isolated working copy and its undo/redo history."""

    editApplied = pyqtSignal(object, bool)  # changed paths, discard all drafts
    parametersReplaced = pyqtSignal()  # after synchronous editor refresh
    historyApplied = pyqtSignal(object, object, object)
    diagnosticsChanged = pyqtSignal()

    def __init__(
        self,
        parameters: InputParameters,
        parent: QObject | None = None,
        *,
        plugins: Iterable[SessionTransactionPlugin] = (),
    ) -> None:
        super().__init__(parent)
        self._initial = parameters.copy(copy_values=True)
        self._snapshot = _SessionSnapshot(self._initial, {})
        self._edit_diagnostics: tuple[ValidationResult, ...] | None = None
        self._capturing_conversion_warnings = False
        self._plugins = tuple(plugins)
        self.undo_stack = QUndoStack(self)
        self.undo_stack.setUndoLimit(100)

    @property
    def task_name(self) -> str:
        return self._snapshot.parameters.task_name

    @property
    def working_parameters(self) -> InputParameters:
        """Borrow the live working parameters for read-only inspection.

        This property does not copy. Callers must not mutate the returned object:
        edits would bypass session transactions, notifications and plugins, and
        undo commands may retain the same object as a history snapshot. Prefer
        :meth:`option` and :meth:`value` for ordinary reads, session mutation
        methods for edits, and :meth:`result` when an independently mutable copy
        is required.
        """
        return self._snapshot.parameters

    @property
    def diagnostics(self) -> tuple[ValidationResult, ...]:
        return self._edit_diagnostics if self._edit_diagnostics is not None else self._snapshot.diagnostics

    @contextmanager
    def capture_conversion_warnings(self, path: InputParameterPath | None = None):
        """Show conversion advisories from a successful edit until the next edit or history change."""
        if self._capturing_conversion_warnings:
            yield
            return
        self._capturing_conversion_warnings = True
        try:
            with catch_warnings_of(SuspiciousValueWarning) as warnings:
                yield
        finally:
            self._capturing_conversion_warnings = False
        if warnings or self._edit_diagnostics is not None:
            self._edit_diagnostics = (
                (*self._snapshot.diagnostics,
                 *(DataValidityWarning(str(issue), path=path) for issue in warnings))
                if warnings else None
            )
            self.diagnosticsChanged.emit()

    def result(self) -> InputParameters:
        """Return an independently mutable copy of the current parameters."""
        return self._snapshot.parameters.copy(copy_values=True)

    def fork(self, parent: QObject | None = None) -> "InputParametersSession":
        """Create an independent session with the complete current edit state."""
        session = InputParametersSession(
            self._snapshot.parameters,
            parent,
            plugins=self._plugins,
        )
        session._snapshot = _SessionSnapshot(
            session.working_parameters, deepcopy(self._snapshot.dormant), self._snapshot.diagnostics,
        )
        return session

    def option(self, path: InputParameterPath) -> Any:
        return resolve_option(self._snapshot.parameters, path)

    def canonical_path(self, path: InputParameterPath) -> InputParameterPath:
        """Resolve a field alias to the active option's canonical name."""
        return (*path[:-1], self.option(path).structural_name)

    def value(self, path: InputParameterPath) -> Any:
        """Read the complete option, including global and per-type overrides."""
        return self.option(path)(all_values=True)

    def display_value(self, path: InputParameterPath, index: int | None = None) -> Any:
        """Return an active component or its non-serialized displayed value."""
        value = self.value(path)
        if index is None:
            return value
        try:
            if value is not None and len(value) > index:
                return value[index]
        except (TypeError, IndexError):
            pass
        return self._snapshot.dormant.get((path, index))

    def history_description(self, *, undo: bool) -> str:
        """Describe the next history command, with old/new values for its tooltip."""
        stack = self.undo_stack
        available = stack.canUndo() if undo else stack.canRedo()
        if not available:
            return "Nothing to undo" if undo else "Nothing to redo"
        command = stack.command(stack.index() - 1 if undo else stack.index())
        return command.description(undo=undo)

    def is_changed(self, path: InputParameterPath) -> bool:
        left = resolve_option(self._initial, path)(all_values=True)
        current = resolve_option(self._snapshot.parameters, path)
        right = current(all_values=True)
        return not _option_values_equal(current._definition.type, right, left)

    def changed_paths(self, paths: Iterable[InputParameterPath]) -> set[InputParameterPath]:
        return {path for path in paths if self.is_changed(path)}

    def is_modified(self) -> bool:
        """Whether effective calculation values differ; history also tracks explicit assignments."""
        return self._initial.task_name != self.task_name or not values_equal(
            self._initial.as_dict(only_changed=False),
            self._snapshot.parameters.as_dict(only_changed=False),
        )

    def set_value(
        self,
        path: InputParameterPath,
        value: Any,
        *,
        source_page: str | None = None,
        text: str | None = None,
    ) -> bool:
        return self.mutate(
            lambda candidate: resolve_option(candidate, path).set(value),
            text=text or f"Change {'.'.join(path)}",
            source_page=source_page,
            path=path,
        )

    def mutate(
        self,
        callback: Callable[[InputParameters], Any],
        *,
        text: str,
        source_page: str | None = None,
        path: InputParameterPath | None = None,
        field_index: int | None = None,
        reset_dormant: bool = False,
    ) -> bool:
        """Apply a compound edit to a copy and record it as one command.

        The callback may update several dependent options. Exceptions propagate
        without installing the candidate; an unchanged candidate adds no command.
        Return whether a command was added. Page/path/index identify the field
        to reveal on undo or redo, not a separate store of parameter values.
        Full replacement starts with empty dormant state and skips edit plugins.
        """
        candidate = self.result()
        dormant = {} if reset_dormant else deepcopy(self._snapshot.dormant)
        with self.capture_conversion_warnings(path):
            with ConfigurationTransaction.use(candidate, setup=True) as transaction:
                callback(candidate)
                if not reset_dormant:
                    for plugin in self._plugins:
                        plugin.apply(self._snapshot.parameters, candidate, dormant)
            # The GUI explicitly edits the effective BSF mode. Its mismatch with
            # the originally requested alias is not a problem with the input.
            diagnostics = tuple(
                issue for issue in transaction.diagnostics
                if issue.code != "bsf_mode_mismatch"
            )
            return self._push_snapshot(
                _SessionSnapshot(candidate, dormant, diagnostics),
                text=text, source_page=source_page, path=path,
                field_index=field_index,
            )

    def replace_parameters(
        self,
        parameters: InputParameters,
        *,
        text: str = "Replace input parameters",
        source_page: str | None = None,
    ) -> bool:
        """Install same-schema serialized input as one undoable full replacement.

        The effective task may change when one schema represents a task family
        (currently BSFEK/BSFKK). Dormant values are session-only editing state and
        therefore do not belong to a newly loaded/reparsed ``InputParameters``
        object. A full replacement preserves the input as supplied, without
        edit plugins or dormant values; undo restores the previous snapshot. Use :meth:`replace_from_session`
        when importing another editing session whose dormant state is intentionally
        part of the transfer.
        """
        self._check_schema(parameters)
        return self._push_snapshot(
            _SessionSnapshot(parameters.copy(copy_values=True), {}),
            text=text, source_page=source_page, path=None,
        )

    def replace_from_session(
        self,
        session: "InputParametersSession",
        *,
        text: str = "Replace input parameters",
        source_page: str | None = None,
    ) -> bool:
        """Import another session's complete state as one undoable command.

        The source session has already applied its transaction plugins. Its
        dormant state is therefore installed together with its parameters
        without applying the plugins a second time. The two sessions must share
        one input-parameter schema, while their effective tasks may differ.
        """
        self._check_schema(session.working_parameters)
        return self._push_snapshot(
            _SessionSnapshot(session.result(), deepcopy(session._snapshot.dormant), session._snapshot.diagnostics),
            text=text, source_page=source_page, path=None,
        )

    def _check_schema(self, parameters: InputParameters) -> None:
        expected = self._snapshot.parameters.definition_name
        actual = parameters.definition_name
        if actual.casefold() != expected.casefold():
            raise ValueError(
                f"Expected {expected.upper()} input-parameter schema, "
                f"got {actual.upper()}."
            )

    def _push_snapshot(
        self,
        snapshot: _SessionSnapshot,
        *,
        text: str,
        source_page: str | None,
        path: InputParameterPath | None,
        field_index: int | None = None,
    ) -> bool:
        candidate = snapshot.parameters
        changes = dict(_changed_values(self._snapshot.parameters, candidate))
        # A default assigned explicitly is part of every edit's state.
        for key, values in _changed_values(self._snapshot.parameters, candidate, "explicit"):
            changes.setdefault(key, values)
        if (not changes and candidate.task_name == self.task_name
                and values_equal(snapshot.dormant, self._snapshot.dormant)):
            return False
        command = _ReplaceParametersCommand(
            self,
            self._snapshot,
            snapshot,
            changes,
            text=text,
            source_page=source_page,
            path=path,
            field_index=field_index,
        )
        self.undo_stack.push(command)
        return True

    def _install(
        self,
        snapshot: _SessionSnapshot,
        changes: Iterable[InputParameterPath],
        *,
        reset: bool = False,
    ) -> None:
        """Install an immutable-by-convention snapshot and notify all editors."""
        # Snapshots placed on the undo stack are never mutated: every user edit
        # starts from a fresh copy. Reusing the snapshot here is therefore safe.
        self._snapshot = snapshot
        self._edit_diagnostics = None
        self.editApplied.emit(tuple(changes), reset)
        self.parametersReplaced.emit()


def default_input_parameter_plugins() -> tuple[SessionTransactionPlugin, ...]:
    """Return the standard transaction policy shared by all input editors."""
    from ase2sprkkr_gui.gui.input_parameters.single_site_contour import (
        SingleSiteContourPlugin,
    )

    return (SingleSiteContourPlugin(),)


def create_input_parameters_session(
    parameters: InputParameters,
    parent: QObject | None = None,
) -> InputParametersSession:
    """Create an editing session with the application's standard policy."""
    return InputParametersSession(
        parameters,
        parent,
        plugins=default_input_parameter_plugins(),
    )
