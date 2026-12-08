"""Compound edits for the unified BSF task; ENERGY.NE remains the mode source."""
from ase2sprkkr.common.configuration_transaction import ConfigurationTransaction
from ase2sprkkr.input_parameters.definitions.bsf import bsf_mode
from ase2sprkkr.sprkkr.bsf import BSFEK, BSFKK
from ase2sprkkr_gui.gui.input_parameters.keyword_choices import keyword_items


def set_energy_points(parameters, points, *, atoms=None):
    """Edit a session candidate; the caller owns atomic publication and undo.

    Use the actual backend mode and origin after its equivalence transfer
    rather than predicting either from the previous geometry.
    """
    old_mode = bsf_mode(parameters)
    ne = list(parameters.ENERGY.NE())
    ne[0] = points
    relative = parameters.ENERGY.EMAXEV() if old_mode == BSFEK else None
    absolute = parameters.ENERGY.EMAX() if old_mode == BSFEK and relative is None else None
    task = parameters.TASK

    with ConfigurationTransaction(parameters):
        parameters.ENERGY.NE = ne
        new_mode = bsf_mode(parameters)
        if old_mode == new_mode:
            return
        if new_mode == BSFKK:
            parameters.ENERGY.set(EMIN=absolute, EMINEV=relative, EMAX=None, EMAXEV=None)
        else:
            parameters.ENERGY.set(EMIN=-.2, EMAX=1., EMINEV=None, EMAXEV=None)
            option = task.KPATH
            if option() is None and task.KE() is not None:
                return
            available = [value for value, _ in keyword_items(option, atoms=atoms) if value is not None]
            if option() not in available:
                select_path(parameters, "1" if "1" in available else next(iter(available), None))

    if new_mode == BSFKK:
        origin = task.KA()
        x, y, z = [0., 0., 0.] if origin is None or task.KA.is_dangerous() else origin
        defaults = {"K1": [x + 1., y, z], "K2": [x, y + 1., z],
                    "NK1": 60, "NK2": 60}
        task.set({name: value for name, value in defaults.items() if not task[name].is_set()})


def select_path(parameters, value):
    """Select a predefined path, or seed missing custom endpoints for None."""
    updates = {"KPATH": value}
    if value is None:
        if parameters.TASK["KA"]() is None:
            updates["KA"] = [[0., 0., 0.]]
        if parameters.TASK["KE"]() is None:
            updates["KE"] = [[1., 1., 1.]]
    parameters.TASK.set(updates)
