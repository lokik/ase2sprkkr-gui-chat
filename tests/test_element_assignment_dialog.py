"""Thin Qt integration tests for element assignment."""
from __future__ import annotations

import pytest

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ase2sprkkr_gui-test-matplotlib")

import numpy as np
from PyQt6.QtWidgets import QDialog

from gui_test_support import equivalent_iron_sites as _atoms

from ase2sprkkr_gui.gui.dialogs.structures.element_assignment import (
    ElementAssignmentDialog,
)


@pytest.mark.parametrize("accept", [False, True])
def test_element_assignment_does_not_apply_draft_to_source(accept):
    atoms = _atoms()
    original = atoms.copy()
    dialog = ElementAssignmentDialog()
    dialog.setup(atoms)
    dialog._letter_widgets[0].break_btn.click()
    assert len(dialog._draft.sites) == 2
    assert [row.label for row in dialog._letter_widgets] == ["a.1", "a.2"]
    if accept:
        dialog._on_ok()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog._result is dialog._draft
        np.testing.assert_array_equal(dialog._result.apply().get_array("spacegroup_kinds"), (0, 1))
    else:
        dialog.reject()
    np.testing.assert_array_equal(atoms.positions, original.positions)
    np.testing.assert_array_equal(atoms.get_array("spacegroup_kinds"), original.get_array("spacegroup_kinds"))
    dialog.close()
