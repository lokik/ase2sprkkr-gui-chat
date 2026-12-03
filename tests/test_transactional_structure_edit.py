from ase2sprkkr import SPRKKRAtoms
import numpy as np

from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController


def test_structure_edit_uses_explicit_shallow_copy_only_for_edits(monkeypatch):
    atoms = SPRKKRAtoms("Fe", cell=(2, 2, 2), symmetry=False)
    original = atoms.sites[0].atomic_type(0)
    original.potential = np.ones((2, len(original.mesh)))
    controller = WorkspaceController(WorkspaceState(atoms=atoms))
    state_id = controller.state_id
    with monkeypatch.context() as patch:
        def forbid_copy(*_args, **_kwargs):
            raise AssertionError("An unchanged dialog must not copy the structure")
        patch.setattr(atoms, "copy", forbid_copy)
        assert controller.apply_structure_edit(
            lambda candidate: candidate, expected_structure_generation=controller.structure_generation,
            copy_source=False,
        ) is None
    assert controller.atoms is atoms and controller.state_id == state_id

    def edit(candidate):
        edited = candidate.sites[0].atomic_type(0)
        assert candidate is not atoms
        assert edited is not original
        assert np.shares_memory(edited.potential.raw_value, original.potential.raw_value)
        candidate.positions[0, 0] = 1
        return candidate

    controller.apply_structure_edit(
        edit, expected_structure_generation=controller.structure_generation,
    )
    assert controller.atoms is not atoms
    assert atoms.positions[0, 0] == 0
