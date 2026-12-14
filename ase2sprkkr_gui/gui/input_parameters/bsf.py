"""Compound edits for the unified BSF task; ENERGY.NE remains the mode source."""
from ase2sprkkr.common.configuration_transaction import ConfigurationTransaction
from ase2sprkkr.sprkkr.bsf import BSFEK, BSFKK


def set_energy_points(parameters, points):
    """Edit a session candidate; the caller owns atomic publication and undo.

    Leave geometry and path selection to the user.
    """
    old_mode = parameters.task_name
    ne = list(parameters.ENERGY.NE())
    ne[0] = points
    relative = parameters.ENERGY.EMAXEV() if old_mode == BSFEK else None
    absolute = parameters.ENERGY.EMAX() if old_mode == BSFEK and relative is None else None

    with ConfigurationTransaction.use(parameters):
        parameters.ENERGY.NE = ne
        new_mode = parameters.task_name
        if old_mode == new_mode:
            return
        if new_mode == BSFKK:
            parameters.ENERGY.set(EMIN=absolute, EMINEV=relative, EMAX=None, EMAXEV=None)
        else:
            parameters.ENERGY.set(EMIN=-.2, EMAX=1., EMINEV=None, EMAXEV=None)


def select_path(parameters, value):
    """Select a predefined path, or seed missing custom endpoints for None."""
    updates = {"KPATH": value}
    if value is None:
        if parameters.TASK["KA"]() is None:
            updates["KA"] = [[0., 0., 0.]]
        if parameters.TASK["KE"]() is None:
            updates["KE"] = [[1., 1., 1.]]
    parameters.TASK.set(updates)
