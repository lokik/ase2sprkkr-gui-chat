from types import SimpleNamespace

from ase import Atoms
from ase.build import bulk
from ase2sprkkr import SPRKKRAtoms
from ase2sprkkr.sprkkr.build import semiinfinite_system

from ase2sprkkr_gui.gui.application.workspace import (
    Generation,
    OptimisticLocked,
    StructureState,
)


def _scf_atoms(status=None, *, converged=False):
    atoms = SPRKKRAtoms.promote_ase_atoms(
        Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True),
        symmetry=False,
    )
    atoms.sprkkr_is_scf_converged = lambda: converged
    if status is not None:
        atoms._potential = SimpleNamespace(
            SCF_INFO=SimpleNamespace(SCFSTATUS=lambda: status)
        )
    return atoms


def test_optimistic_locked_changes_only_for_current_generation():
    locked = OptimisticLocked("old")
    generation = locked.generation

    assert locked.change("new", generation)
    assert locked.value == "new"
    assert locked.generation == generation.next()

    assert not locked.change("stale", generation)
    assert locked.value == "new"
    assert locked.generation == generation.next()

    locked.force_change("forced")
    assert locked.value == "forced"
    assert locked.generation == Generation(2)


def test_structure_kind_is_derived_from_structure_state_atoms():
    for atoms, expected in (
        (None, None),
        (Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True), "3d"),
        (semiinfinite_system(bulk("Fe", "bcc", a=2.8), (0, 0)), "2d"),
        *((Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=pbc), "unknown")
          for pbc in ((False, False, False), (True, False, False), (True, True, False))),
    ):
        from ase2sprkkr_gui.physics.lattice import detect_structure_kind
        assert StructureState(atoms).structure_kind() == detect_structure_kind(atoms) == expected


def test_scf_status_and_convergence_are_derived_separately():
    for atoms, status, converged in (
        (_scf_atoms("ITR-L-BULK"), "ITR-L-BULK", False),
        (_scf_atoms(" START ", converged=True), "START", True),
        (_scf_atoms(converged=True), None, True),
        (Atoms("Fe"), None, False),
    ):
        state = StructureState(atoms)
        assert state.scf_status() == status
        assert state.is_scf_converged() is converged
