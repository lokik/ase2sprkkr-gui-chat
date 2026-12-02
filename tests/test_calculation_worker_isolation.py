from __future__ import annotations

from ase2sprkkr.sprkkr.sprkkr_atoms import SPRKKRAtoms

from ase2sprkkr_gui.gui.application.sprkkr_execution import SprkkrExecution
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController


class _Parameters:
    def copy(self, *, copy_values: bool):
        assert copy_values
        return _Parameters()


class _Cancellation:
    requested = False

    def register(self, _runner):
        return True


def test_execution_preserves_authoritative_workspace_site_types(tmp_path):
    atoms = SPRKKRAtoms("Fe2", positions=((0, 0, 0), (1, 0, 0)), symmetry=False)
    atoms.sites[1].site_type = atoms.sites[0].site_type
    original_site_type = atoms.sites[0].site_type
    controller = WorkspaceController(WorkspaceState(atoms=atoms, input_parameters=_Parameters(),
                                                    directory=str(tmp_path)))
    request = controller.create_calculation_request()
    execution = SprkkrExecution(request, _Cancellation())
    assert execution.request is request
    assert request.atoms is controller.atoms is atoms
    assert atoms.sites[0].site_type is atoms.sites[1].site_type is original_site_type
    assert original_site_type.atoms is atoms
