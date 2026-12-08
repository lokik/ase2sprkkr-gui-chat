"""Atomic edits for the unified BSF task; ENERGY.NE remains the mode source."""
from ase2sprkkr.common.configuration_transaction import ConfigurationTransaction
from ase2sprkkr.input_parameters.definitions.bsf import bsf_mode
from ase2sprkkr.sprkkr.bsf import BSFEK, BSFKK
from ase2sprkkr_gui.gui.input_parameters.keyword_choices import keyword_items


def set_energy_points(parameters, points, *, atoms=None):
    """Set NE[0], retaining the independent geometries across mode changes.

    NE > 1 selects an E-k path; NE == 1 selects a fixed-energy k-k plane.
    A mode transition seeds new geometry and energy settings, but preserves
    the single-site mesh count. The caller owns undo/history for this mutation.
    """
    old_mode = bsf_mode(parameters)
    new_mode = BSFEK if points > 1 else BSFKK
    ne = list(parameters.ENERGY.NE())
    ne[0] = points
    if old_mode == new_mode:
        parameters.ENERGY.NE.set(ne)
        return

    energy = {"NE": ne}
    if new_mode == BSFKK:
        # Keep the optional origin unset unless explicitly assigned. The
        # backend may move a single existing EK origin at transaction exit.
        source = parameters.TASK["KA"]
        previous_origin = (source()[0] if source.is_allowed() and source.is_set()
                           and not source.is_dangerous() and len(source()) == 1 else None)
        # Like XBand, use the end of the E-k range as the fixed energy.
        relative = parameters.ENERGY.EMAXEV()
        energy.update(EMIN=parameters.ENERGY.EMAX() if relative is None else None,
                      EMINEV=relative, EMAX=None, EMAXEV=None)
    else:
        # XBand's E-k starting range; all replaced settings remain in Undo.
        energy.update(EMIN=-.2, EMAX=1., EMINEV=None, EMAXEV=None)

    with ConfigurationTransaction(parameters):
        parameters.ENERGY.set(energy)
        task = parameters.TASK
        if new_mode == BSFKK:
            origin = task.KA()
            if origin is None or task.KA.is_dangerous():
                origin = previous_origin if previous_origin is not None else [0., 0., 0.]
            x, y, z = origin
            defaults = {"K1": [x + 1., y, z], "K2": [x, y + 1., z],
                        "NK1": 60, "NK2": 60}
            task.set({name: value for name, value in defaults.items() if not task[name].is_set()})
        else:
            option = task.KPATH
            if option() is None and task.KE() is not None:
                return
            available = [value for value, _ in keyword_items(option, atoms=atoms) if value is not None]
            if option() not in available:
                select_path(parameters, "1" if "1" in available else next(iter(available), None))


def select_path(parameters, value):
    """Select a predefined path, or seed missing custom endpoints for None."""
    updates = {"KPATH": value}
    if value is None:
        if parameters.TASK["KA"]() is None:
            updates["KA"] = [[0., 0., 0.]]
        if parameters.TASK["KE"]() is None:
            updates["KE"] = [[1., 1., 1.]]
    parameters.TASK.set(updates)
