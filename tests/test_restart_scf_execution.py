from ase import Atoms

from ase2sprkkr_gui.gui.application.execution_cancellation import RunCancellation
from ase2sprkkr_gui.gui.application.sprkkr_execution import SprkkrExecution
from ase2sprkkr_gui.gui.application.workspace_controller import CalculationRequest


def test_explicit_host_potential_is_passed_to_calculator_without_atoms(tmp_path):
    host = object()
    request = CalculationRequest(
        atoms=Atoms("Fe"), input_parameters=object(), directory=str(tmp_path),
        structure_id=1, state_id=1, potential=host, restart_scf=True,
    )
    execution = SprkkrExecution(request, RunCancellation())
    seen = {}

    class Calculator:
        def create_run(self, **kwargs):
            seen.update(kwargs)
            return object()

    execution._create_runner(Calculator())
    assert seen["potential"] is host
    assert "atoms" not in seen
    assert seen["restart_scf"]
