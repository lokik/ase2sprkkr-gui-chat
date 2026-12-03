"""Thin Qt integration tests for element assignment."""
from __future__ import annotations

import pytest



import numpy as np
from PyQt6.QtWidgets import QDialog

from gui_test_support import equivalent_iron_sites as _atoms

from ase2sprkkr_gui.gui.dialogs.structures.element_assignment import (
    ElementAssignmentDialog,
)


@pytest.mark.parametrize("accept", [False, True])
def test_element_assignment_does_not_apply_draft_to_source(accept):
    atoms = _atoms()
    atoms.info["occupancy"] = {"0": {"Fe": .7, "Ni": .3}}
    original = atoms.copy()
    dialog = ElementAssignmentDialog()
    dialog.setup(atoms)
    editor = dialog._letter_widgets[0].occupation_editor
    editor.rows[0]["occ"].setValue(0.4)
    assert [entry.value for entry in dialog._draft.sites[0].occupancies] == [0.4, 0.6]
    if accept:
        # Toggle/restore semantics are covered by the shared OccupationEditor
        # test; check here that its signals update the enclosing draft.
        editor.normalize_check.setChecked(False)
        editor.rows[1]["occ"].setValue(0.3)
        assert [entry.value for entry in dialog._draft.sites[0].occupancies] == [0.4, 0.3]
        editor.normalize_check.setChecked(True)
        assert sum(entry.value for entry in dialog._draft.sites[0].occupancies) == pytest.approx(1.0)
        editor.rows[0]["elem"].setText("Co")
        assert dialog._draft.sites[0].occupancies[0].symbol == "Co"
        editor.restore_initial()
        assert [entry.symbol for entry in dialog._draft.sites[0].occupancies] == ["Fe", "Ni"]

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
    assert atoms.info["occupancy"] == {"0": {"Fe": .7, "Ni": .3}}
    np.testing.assert_array_equal(atoms.positions, original.positions)
    np.testing.assert_array_equal(atoms.get_array("spacegroup_kinds"), original.get_array("spacegroup_kinds"))
    dialog.close()

