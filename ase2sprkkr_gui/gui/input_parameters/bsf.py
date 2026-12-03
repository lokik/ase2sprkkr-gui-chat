"""Atomic edits for the unified BSF task; ENERGY.NE remains the mode source."""
from ase2sprkkr.input_parameters.definitions.bsf import EK, KK, bsf_mode
from ase2sprkkr_gui.gui.input_parameters.keyword_choices import keyword_items


def set_energy_points(parameters, points, *, atoms=None):
    """Set NE[0], atomically replacing shared geometry if EK/KK changes.

    NE > 1 selects an E-k path; NE == 1 selects a fixed-energy k-k plane.
    A mode transition resets the complete geometry and energy range, retaining
    independent mesh counts and the predefined path selection.
    """
    old_mode = bsf_mode(parameters)
    new_mode = EK if points > 1 else KK
    ne = list(parameters.ENERGY.NE())
    ne[0] = points
    if old_mode == new_mode:
        parameters.ENERGY.NE.set(ne)
        return

    energy = {"NE": ne}
    task = dict.fromkeys(("KA", "KE", "K1", "K2"))
    if new_mode == KK:
        # Like XBand, use the end of the E-k range as the fixed energy.
        relative = parameters.ENERGY.EMAXEV()
        energy.update(EMIN=parameters.ENERGY.EMAX() if relative is None else None,
                      EMINEV=relative, EMAX=None, EMAXEV=None)
        task.update(KA=[[0., 0., 0.]], K1=[1., 0., 0.], K2=[0., 1., 0.])
        for name in ("NK1", "NK2"):
            if not parameters.TASK[name].is_set():
                task[name] = 60
    else:
        # XBand's E-k starting range; all replaced settings remain in Undo.
        energy.update(EMIN=-.2, EMAX=1., EMINEV=None, EMAXEV=None)
        option = parameters.TASK.KPATH
        available = [value for value, _ in keyword_items(option, atoms=atoms) if value is not None]
        path = option() if option.is_set() else "1"
        task["KPATH"] = path if path in available else available[0] if available else None
        if task["KPATH"] is None:
            task["NKDIR"] = 1

    parameters.set({"ENERGY": energy, "TASK": task})

