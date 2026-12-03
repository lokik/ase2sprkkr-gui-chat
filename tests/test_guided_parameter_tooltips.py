from ase2sprkkr import InputParameters
from ase2sprkkr_gui.gui.input_parameters.tooltips import parameter_tooltip


def test_generic_help_is_not_mistaken_for_parameter_documentation():
    params = InputParameters.create("dos")

    tooltip = parameter_tooltip(
        params.ENERGY.ImE,
        "ENERGY",
        "ImE",
        "Imaginary broadening (Ry):",
    )

    assert tooltip == "SPR-KKR parameter: ENERGY.ImE"
