"""Calculation-result provenance independent of the mutable workspace draft."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator

from ase2sprkkr import InputParameters, TaskResult
from kkrunner.files import FileManifest, FileVersion
from kkrunner.files.paths import normalized_local_path
from ase2sprkkr_gui.gui.application.result_contract import ResultCapabilities
from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr.outputs.file_provenance import result_file_manifest
from ase2sprkkr_gui.gui.application.structure_snapshot import StructureSnapshot
from ase2sprkkr_gui.physics.composition import structure_formula

_KEEP_POTENTIAL = object()
_KEEP_EMPTY_SPHERES = object()


def _task_name(result: ResultCapabilities) -> str:
    """Capture a stable normalized task identity from a result."""
    return str(result.task_name).strip().lower()


def _snapshot_input_parameters(parameters: Any | None) -> Any | None:
    """Detach small mutable input provenance from its live source object."""
    if parameters is None:
        return None

    if isinstance(parameters, InputParameters):
        return parameters.copy(copy_values=True)

    if isinstance(parameters, Mapping):
        return deepcopy(dict(parameters))
    return deepcopy(parameters)


def _state_snapshot(source, version, dependencies):
    embedded = source is not None and source.info.get("sprkkr_embedding_host") is not None
    if (version is not None and version.available
            and (not embedded or dependencies)
            and all(item.available for _, item in dependencies)):
        return None
    if source is None:
        raise ValueError("A state without usable potential sources requires a structure snapshot.")
    return source if isinstance(source, StructureSnapshot) else StructureSnapshot.capture(source)


@dataclass(frozen=True)
class EmptySpheresState:
    """Provenance of the latest explicit empty-sphere search."""

    count: int
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        count = int(self.count)
        if count < 0:
            raise ValueError("Empty-sphere count cannot be negative.")
        object.__setattr__(self, "count", count)
        object.__setattr__(
            self,
            "parameters",
            MappingProxyType(deepcopy(dict(self.parameters))),
        )


@dataclass(frozen=True)
class StructureRecord:
    """Identity of one user-visible physical structure."""

    id: int
    formula: str


@dataclass(frozen=True)
class CalculationStateRecord:
    """One calculation state without retaining a live ``Atoms`` object.

    A usable POTFIL version is sufficient structure provenance and is preferred.
    ``structure_snapshot`` is populated only when no usable POTFIL existed when
    the state was created.
    """

    id: int
    structure_id: int
    parent_id: int | None
    branch_id: int  # ID of the first state in the branch.
    potential_path: str | None
    potential_version: FileVersion | None
    structure_snapshot: StructureSnapshot | None = None
    empty_spheres: EmptySpheresState | None = None
    potential_source_result_id: int | None = None
    # Additional potential sources; the primary version is stored separately.
    source_dependencies: tuple[tuple[Path, FileVersion], ...] = ()

    def matches_potential(self, path, version, *, structure_id=None, source_dependencies=()):
        """Compare complete source identity within a structure lineage."""
        return (structure_id in (None, self.structure_id)
                and self.potential_version == version
                and self.source_dependencies == source_dependencies
                and self.potential_path is not None
                and normalized_local_path(self.potential_path) == normalized_local_path(path))


@dataclass(frozen=True)
class ResultRecord:
    """Immutable lightweight provenance captured for one completed operation."""

    id: int
    result: Any
    task_name: str
    input_state_id: int | None
    output_state_id: int | None
    input_parameters: Any | None
    directory: str | None
    files: FileManifest | None
    persistent_ref: str | None = None
    restart_scf: bool = False
    potential_path: Path | None = None
    imported: bool = False

    @property
    def output_path(self) -> Path | None:
        stdout = self.files.outputs.stdout if self.files is not None else None
        return Path(stdout.local_path) if stdout is not None and stdout.local_path is not None else None

    @property
    def output_version(self) -> FileVersion | None:
        stdout = self.files.outputs.stdout if self.files is not None else None
        return stdout.version if stdout is not None else None


class ResultStore:
    """Own exact provenance independently of its user-facing tree projection."""

    def __init__(self) -> None:
        self._structures: dict[int, StructureRecord] = {}
        self._states: dict[int, CalculationStateRecord] = {}
        self._results: dict[int, ResultRecord] = {}
        self._continued_states: set[int] = set()
        self._latest_results: dict[int, ResultRecord] = {}

    def __len__(self) -> int:
        return len(self._results)

    def __bool__(self) -> bool:
        return bool(self._results)

    def __iter__(self) -> Iterator[ResultRecord]:
        return iter(self.results)

    def __getitem__(self, index):
        return self.results[index]

    @property
    def results(self) -> tuple[ResultRecord, ...]:
        """Return results newest first."""
        return tuple(reversed(self._results.values()))

    @property
    def structures(self) -> tuple[StructureRecord, ...]:
        return tuple(self._structures.values())

    def structure(self, structure_id: int) -> StructureRecord:
        return self._structures[structure_id]

    def state(self, state_id: int) -> CalculationStateRecord:
        return self._states[state_id]

    def result(self, result_id: int) -> ResultRecord:
        return self._results[result_id]

    def result_for_persistent_ref(self, persistent_ref):
        return next((record for record in reversed(self._results.values())
                     if record.persistent_ref == persistent_ref), None)

    def state_for_result(self, record: ResultRecord) -> CalculationStateRecord | None:
        state_id = record.output_state_id or record.input_state_id
        return self._states.get(state_id) if state_id is not None else None

    def state_for_potential_version(
        self,
        path: Path,
        version: FileVersion,
        *,
        structure_id: int | None = None,
        source_dependencies: tuple[tuple[Path, FileVersion], ...] = (),
    ) -> CalculationStateRecord | None:
        """Find a state for this potential AND its additional input versions."""
        for state in reversed(self._states.values()):
            if state.matches_potential(path, version, structure_id=structure_id,
                                       source_dependencies=source_dependencies):
                return state
        return None

    def potential_source_result(self, state_id: int | None) -> ResultRecord | None:
        if state_id is None:
            return None
        source_id = self.state(state_id).potential_source_result_id
        return self._results.get(source_id) if source_id is not None else None

    def branch_id_for_result(self, record: ResultRecord) -> int | None:
        state = self.state_for_result(record)
        return state.branch_id if state is not None else None

    def latest_result_for_state(self, state_id: int | None) -> ResultRecord | None:
        return self._latest_results.get(state_id) if state_id is not None else None

    def _add_state(
        self,
        parent: CalculationStateRecord | None,
        *,
        potential_path: str | None | object,
        potential_version: FileVersion | None = None,
        source_dependencies: tuple[tuple[Path, FileVersion], ...] | None = None,
        atoms: Any | None = None,
        empty_spheres: EmptySpheresState | None | object = _KEEP_EMPTY_SPHERES,
        produced_potential: bool = False,
        new_branch: bool = False,
    ) -> CalculationStateRecord:
        if potential_path is _KEEP_POTENTIAL:
            if parent is None or potential_version is not None or source_dependencies is not None:
                raise AssertionError("Explicit potential identity requires an explicit path.")
            potential_path = parent.potential_path
            potential_version = parent.potential_version
            source_dependencies = parent.source_dependencies
            potential_source_result_id = parent.potential_source_result_id
        else:
            source_dependencies = source_dependencies or ()
            potential_source_result_id = None

        structure = None
        if parent is None:
            if atoms is None:
                raise ValueError("A new structure state requires atoms.")
            formula = structure_formula(atoms) or type(atoms).__name__
        snapshot = _state_snapshot(
            parent.structure_snapshot if atoms is None else atoms,
            potential_version, source_dependencies,
        )
        if potential_version is None or not potential_version.available:
            potential_source_result_id = None
        elif produced_potential and potential_path is not None:
            potential_source_result_id = len(self._results) + 1
        state_id = len(self._states) + 1
        if parent is None:
            structure = StructureRecord(len(self._structures) + 1, formula)
            structure_id, parent_id, branch_id = structure.id, None, state_id
        else:
            structure_id, parent_id = parent.structure_id, parent.id
            branch_id = state_id if new_branch or parent_id in self._continued_states else parent.branch_id
        if empty_spheres is _KEEP_EMPTY_SPHERES:
            empty_spheres = parent.empty_spheres if parent is not None else None
        state = CalculationStateRecord(
            id=state_id,
            structure_id=structure_id,
            parent_id=parent_id,
            branch_id=branch_id,
            potential_path=potential_path,
            potential_version=potential_version,
            structure_snapshot=snapshot,
            empty_spheres=empty_spheres,
            potential_source_result_id=potential_source_result_id,
            source_dependencies=source_dependencies,
        )
        if structure is not None:
            self._structures[structure.id] = structure
        if state.branch_id != state.id and state.parent_id is not None:
            self._continued_states.add(state.parent_id)
        self._states[state.id] = state
        return state

    def new_structure_state(
        self,
        atoms: Any,
        *,
        potential_path: str | None,
        potential_version: FileVersion | None = None,
        source_dependencies: tuple[tuple[Path, FileVersion], ...] = (),
        empty_spheres: EmptySpheresState | None = None,
    ) -> tuple[int, int]:
        state = self._add_state(
            None,
            atoms=atoms,
            potential_path=potential_path,
            potential_version=potential_version,
            source_dependencies=source_dependencies,
            empty_spheres=empty_spheres,
        )
        return state.structure_id, state.id

    def new_child_state(
        self,
        parent_id: int,
        *,
        potential_path: str | None | object = _KEEP_POTENTIAL,
        potential_version: FileVersion | None = None,
        source_dependencies: tuple[tuple[Path, FileVersion], ...] | None = None,
        atoms: Any | None = None,
        empty_spheres: EmptySpheresState | None | object = _KEEP_EMPTY_SPHERES,
        new_branch: bool = False,
    ) -> int:
        return self._add_state(
            self.state(parent_id),
            potential_path=potential_path,
            potential_version=potential_version,
            source_dependencies=source_dependencies,
            atoms=atoms,
            empty_spheres=empty_spheres,
            new_branch=new_branch,
        ).id

    def add_result(
        self,
        loaded: LoadedResult,
        *,
        input_state_id: int | None,
        input_parameters: Any | None,
        directory: str | None,
        restart_scf: bool = False,
        output_empty_spheres: EmptySpheresState | None | object = _KEEP_EMPTY_SPHERES,
        imported: bool = False,
    ) -> ResultRecord:
        """Publish loaded evidence and its state, matching captured identity for imports."""
        result = loaded.result
        if imported:
            if input_state_id is not None:
                raise ValueError("An imported result cannot have a captured input state.")
            if loaded.persistent_ref is not None:
                if (existing := self.result_for_persistent_ref(loaded.persistent_ref)) is not None:
                    return existing

        files = result_file_manifest(result) if isinstance(result, TaskResult) else None
        if files is None and isinstance(result, TaskResult) and result.output_file is not None:
            raise ValueError("An output result must be assembled before publication")
        stdout = files.outputs.stdout if files is not None else None
        if imported and loaded.persistent_ref is None and stdout is not None and stdout.local_path is not None:
            for record in reversed(self._results.values()):
                if (record.files is None or record.files.outputs.stdout != stdout
                        or record.potential_path != loaded.potential_path):
                    continue
                state = self.state_for_result(record)
                if (state is None) != (loaded.atoms is None):
                    continue
                if state is not None and (
                    state.potential_version != loaded.parsed_potential_version
                    or state.source_dependencies != loaded.source_dependencies
                ):
                    continue
                if record.files is files or record.files == replace(files, outputs=replace(
                        files.outputs, captured_at=record.files.outputs.captured_at)):
                    return record

        input_state = self.state(input_state_id) if input_state_id is not None else None

        # Resolve all fallible result metadata before publishing any state.
        task_name = _task_name(result)
        parameters = _snapshot_input_parameters(input_parameters)
        produced_potential = result.produces_potential and loaded.atoms is not None
        output_state_id = None
        produces_state = produced_potential or output_empty_spheres is not _KEEP_EMPTY_SPHERES
        if produces_state or (imported and loaded.atoms is not None):
            # A state-only operation without new atoms inherits the parent source.
            child_potential = (_KEEP_POTENTIAL if loaded.atoms is None and input_state is not None
                               else str(loaded.potential_path) if loaded.potential_path is not None else None)
            state = self._add_state(
                input_state,
                potential_path=child_potential,
                potential_version=loaded.parsed_potential_version,
                source_dependencies=loaded.source_dependencies or None,
                atoms=loaded.atoms,
                empty_spheres=output_empty_spheres,
                produced_potential=produced_potential,
            )
            if produces_state:
                output_state_id = state.id
            else:
                input_state_id = state.id

        record = ResultRecord(
            id=len(self._results) + 1,
            result=result,
            task_name=task_name,
            input_state_id=input_state_id,
            output_state_id=output_state_id,
            input_parameters=parameters,
            directory=directory,
            files=files,
            persistent_ref=loaded.persistent_ref,
            restart_scf=restart_scf,
            potential_path=loaded.potential_path,
            imported=imported,
        )
        self._results[record.id] = record

        state_id = record.output_state_id or record.input_state_id
        if state_id is not None:
            self._latest_results[state_id] = record
        return record
