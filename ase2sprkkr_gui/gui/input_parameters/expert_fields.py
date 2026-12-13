"""Qt-independent declarations of specialized expert-tree fields."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

from ase2sprkkr_gui.gui.input_parameters.bindings import (
    InputParameterPath,
    resolve_option,
)
from ase2sprkkr_gui.gui.input_parameters.energy import uses_incident_energy
from ase2sprkkr_gui.gui.input_parameters.specs.schema import FieldPlacement, energy_bound, field


@dataclass(frozen=True)
class ExpertFieldSpec:
    """Select a registered editor and its expert-tree presentation."""

    placement: FieldPlacement
    small_editor: str | None = None
    type_label: str | None = None
    minimum_width: int | None = None

    @property
    def inline_placement(self) -> FieldPlacement:
        return (replace(self.placement, editor=self.small_editor)
                if self.small_editor is not None else self.placement)


EXPERT_FIELDS: Mapping[InputParameterPath, ExpertFieldSpec] = MappingProxyType({
    spec.placement.path: spec for spec in (
        ExpertFieldSpec(energy_bound("EMIN", "EMIN / EMINEV"), type_label="Energy", minimum_width=320),
        ExpertFieldSpec(energy_bound("EMAX", "EMAX / EMAXEV"), type_label="Energy", minimum_width=320),
        ExpertFieldSpec(field("MODE", "C", "C", "scaling"), small_editor="auto", minimum_width=280),
        ExpertFieldSpec(field("MODE", "SOC", "SOC", "scaling"), small_editor="auto", minimum_width=280),
    )
})


def applicable_expert_fields(
    parameters: Any,
) -> dict[InputParameterPath, ExpertFieldSpec]:
    """Return declarations whose primary and related options all exist."""
    result = {}
    for path, spec in EXPERT_FIELDS.items():
        if path[0] == 'ENERGY' and uses_incident_energy(parameters):
            path = ('ENERGY', path[-1] + 'EV')
            spec = replace(spec, placement=replace(spec.placement, path=path,
                                                   label=path[-1], related_paths=()))
        try:
            for candidate in spec.placement.paths:
                resolve_option(parameters, candidate)
        except (AttributeError, KeyError):
            continue
        result[path] = spec
    return result
