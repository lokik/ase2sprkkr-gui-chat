import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ase2sprkkr_gui-test-matplotlib")

from ase import Atoms

from ase2sprkkr.input_parameters.input_parameters import InputParameters

from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog
from ase2sprkkr_gui.gui.input_parameters.tooltips import parameter_tooltip


def _dialog(task):
    parameter_task = "bsfek" if task == "bsf" else task
    atoms = Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True)
    return GuidedInputParametersDialog(
        task,
        InputParameters.create(parameter_task),
        atoms=atoms,
    )


def test_field_tooltips_include_backend_help():
    for task, path, help_text in (
        ("scf", ("SCF", "NITER"), "Maximal number of iterations of the SCF cycle"),
        ("bsf", ("TASK", "KPATH"), "Predefined path in k-space"),
    ):
        dialog = _dialog(task)
        for view in dialog.form.views_for(path):
            for widget in (view.editor, view.label):
                assert f"SPR-KKR parameter: {'.'.join(path)}" in widget.toolTip()
                assert help_text in widget.toolTip()
        if task == "bsf":
            for editor in dialog.editors_for(path):
                for widget in (editor.control.path_combo, editor.control.path_summary):
                    assert help_text in widget.toolTip()
        dialog.close()


def test_generic_help_is_not_mistaken_for_parameter_documentation():
    params = InputParameters.create("dos")

    tooltip = parameter_tooltip(
        params.ENERGY.ImE,
        "ENERGY",
        "ImE",
        "Imaginary broadening (Ry):",
    )

    assert tooltip == "SPR-KKR parameter: ENERGY.ImE"
