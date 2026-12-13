"""Energy units and absolute/relative InputParameters mappings."""
from __future__ import annotations

from dataclasses import dataclass

from ase2sprkkr.common.grammar_types import Energy
from ase2sprkkr.sprkkr.bsf import BSFKK


def convert_energy(value, source, target):
    return float((value * Energy.units[source]).to_value(Energy.units[target]))


@dataclass(frozen=True)
class EnergyState:
    """A displayed energy and unit; relative means referenced to Fermi energy."""
    value: float | None
    unit: str
    relative: bool = False
    explicit: bool = True


def uses_incident_energy(parameters):
    """SPLEED stores incident energies in *EV, not offsets from EF."""
    return parameters.TASK.TASK() == 'SPLEED'


def _relative_energy_supported(parameters):
    return not uses_incident_energy(parameters) and all(
        name in parameters.ENERGY for name in ('EMIN', 'EMAX', 'EMINEV', 'EMAXEV')
    )


def bound_energy_state(parameters, name):
    """Read a bound, preferring the *EV representation where available."""
    section = parameters.ENERGY
    relative = section[name + 'EV']()
    if uses_incident_energy(parameters):
        return EnergyState(None if relative is None else float(relative), 'eV',
                           False, section[name + 'EV'].is_set())
    if relative is not None:
        return EnergyState(float(relative), 'eV', True, section[name + 'EV'].is_set())
    absolute = section[name]()
    return EnergyState(None if absolute is None else float(absolute), 'Ry', False, section[name].is_set())


def bound_energy_updates(name, value, unit, relative):
    """Build updates selecting one representation and clearing its counterpart.

    The caller must apply the returned mapping atomically. Values are converted
    to the backend's eV (relative) or Ry (absolute), without changing reference.
    """
    absolute_name, relative_name = name, name + 'EV'
    target = relative_name if relative else absolute_name
    return {absolute_name: None, relative_name: None,
            target: None if value is None else convert_energy(value, unit, 'eV' if relative else 'Ry')}


def reference_selectable(parameters, name):
    """Allow supported ranges and permit repairing an imported unsupported reference."""
    return _relative_energy_supported(parameters) or bound_energy_state(parameters, name).relative


def set_bound_energy(parameters, name, value, unit, relative):
    """Apply a bound and keep the range on one reference in a single transaction.

    Changing reference reinterprets both bounds without inventing a Fermi
    energy. Clearing a relative range restores the task's default bounds.
    """
    energy = parameters.ENERGY
    if uses_incident_energy(parameters):
        if relative:
            raise ValueError('SPLEED uses incident energy, not energy relative to EF.')
        energy[name + 'EV'].set(None if value is None else convert_energy(value, unit, 'eV'))
        return
    if relative and value is not None and not _relative_energy_supported(parameters):
        raise ValueError('This task supports absolute energy only; a relative range requires both bounds.')
    updates = bound_energy_updates(name, value, unit, relative)
    other = 'EMAX' if name == 'EMIN' else 'EMIN'
    if (name == 'EMIN' and parameters.TASK.TASK() == 'BSF'
            and parameters.task_name == BSFKK):
        # BSF-KK has a single fixed energy, not a range. EMAX is hidden in
        # its guided editor and defaults to EMIN in the native definition.
        # Never reinterpret an old/implicit EMAX as an independent offset to
        # the Fermi level (e.g. -1 Ry becomes a spurious -13.6057 eV).
        updates.update(EMAX=None, EMAXEV=None)
    elif other in energy and other + 'EV' in energy:
        state = bound_energy_state(parameters, other)
        if value is None and relative:
            updates.update(bound_energy_updates(other, None, unit, relative))
        elif value is not None and state.relative != relative:
            updates.update(bound_energy_updates(other, state.value, state.unit, relative))
    energy.set(updates)
