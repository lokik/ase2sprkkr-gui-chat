"""Qt-independent expert-field declaration tests."""

from ase2sprkkr.input_parameters.input_parameters import InputParameters

from ase2sprkkr_gui.gui.input_parameters.expert_fields import (
    applicable_expert_fields,
)


def test_only_fields_present_in_a_task_are_applicable():
    scf = applicable_expert_fields(InputParameters.create('scf'))
    dos = applicable_expert_fields(InputParameters.create('dos'))

    assert ('ENERGY', 'EMIN') in scf
    assert ('ENERGY', 'EMAX') not in scf
    assert ('MODE', 'C') in scf
    assert ('MODE', 'SOC') in scf
    assert ('ENERGY', 'EMAX') in dos
