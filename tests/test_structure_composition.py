"""Tests for site-aware human-readable structure formulas."""
from __future__ import annotations

import pytest

import numpy as np
from ase import Atoms
from ase2sprkkr.sprkkr.atomic_types import AtomicType

from ase2sprkkr_gui.physics.composition import site_composition, structure_formula


def _with_occupancy(symbols, kinds, occupancy):
    atoms = Atoms(symbols)
    atoms.set_array("spacegroup_kinds", np.asarray(kinds, dtype=int))
    atoms.info["occupancy"] = occupancy
    return atoms


def test_plain_atoms_use_standard_ase_formula():
    atoms = Atoms("HHO")

    assert structure_formula(atoms) == atoms.get_chemical_formula()


@pytest.mark.parametrize("symbols, kinds, occupancy, expected", [
    ("Fe2O3", [0, 0, 1, 1, 1], {"0": {"Fe": 1.}, "1": {"O": 1.}}, "Fe2O3"),
    ("Fe", [0], {"0": {"Fe": .5, "Co": .5}}, "(Fe|Co)"),
    ("TeFeOO", [0, 1, 2, 2], {"0": {"Te": 1.}, "1": {"Fe": .5, "Co": .5}, "2": {"O": 1.}}, "Te(Fe|Co)O2"),
    ("FeFe", [4, 4], {"4": {"Fe": .5, "Co": .5}}, "(Fe|Co)2"),
    ("Fe", [0], {"0": {"Fe": .7, "Co": .3}}, "(Fe:0.7|Co:0.3)"),
    ("Fe", [0], {"0": {"Fe": .4, "Co": .4}}, "(Fe:0.4|Co:0.4)"),
    ("TeFeFeO", [5, 8, 8, 1], {"1": {"O": 1.}, "8": {"Co": .5, "Fe": .5}, "5": {"Te": 1.}}, "Te(Co|Fe)2O"),
])
def test_site_aware_formula(symbols, kinds, occupancy, expected):
    atoms = _with_occupancy(symbols, kinds, occupancy)
    assert "occupancy" not in atoms.arrays
    assert structure_formula(atoms) == expected


@pytest.mark.parametrize("occupancy", [None, {"0": {"Fe": 1.0}}])
def test_missing_or_incomplete_occupancy_metadata_uses_standard_formula(occupancy):
    atoms = _with_occupancy("Fe2O3", [0, 0, 1, 1, 1], occupancy)
    if occupancy is None:
        del atoms.info["occupancy"]
    assert structure_formula(atoms) == atoms.get_chemical_formula()


def test_atomic_type_keys_are_displayed_as_chemical_symbols():
    atoms = _with_occupancy(
        "Fe",
        [0],
        {"0": {AtomicType("Fe"): 0.5, "Co": 0.5}},
    )

    assert structure_formula(atoms) == "(Fe|Co)"
    assert site_composition(atoms, 0) == "Fe:0.50, Co:0.50"
