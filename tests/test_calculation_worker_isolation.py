from __future__ import annotations

import pytest

from ase import Atoms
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


@pytest.mark.parametrize("promoted", [False, True])
def test_execution_preserves_authoritative_workspace_atoms(tmp_path, promoted):
    if promoted:
        atoms = SPRKKRAtoms("Fe2", positions=((0, 0, 0), (1, 0, 0)), symmetry=False)
        atoms.sites[1].site_type = atoms.sites[0].site_type
        original_site_type = atoms.sites[0].site_type
    else:
        atoms = Atoms("Fe")
    controller = WorkspaceController(WorkspaceState(atoms=atoms, input_parameters=_Parameters(),
                                                    directory=str(tmp_path)))
    request = controller.create_calculation_request()
    execution = SprkkrExecution(request, _Cancellation())
    assert execution.request is request
    assert request.atoms is controller.atoms is atoms
    if promoted:
        assert atoms.sites[0].site_type is atoms.sites[1].site_type is original_site_type
        assert original_site_type.atoms is atoms
    else:
        assert type(atoms) is Atoms
        assert SPRKKRAtoms.sites_array_name not in atoms.arrays


