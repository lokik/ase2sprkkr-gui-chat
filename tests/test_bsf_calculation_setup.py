import warnings

import numpy as np
import pytest
from ase import Atoms
from PyQt6.QtWidgets import QApplication
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ase2sprkkr.common.warnings import DataValidityWarning

from ase2sprkkr_gui.gui.dialogs.guided_input import GuidedInputParametersDialog


# Switching a requested BSF alias intentionally changes its mode, producing
# a library warning; only the tests that assert the warning catch it explicitly.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:ENERGY\.NE selects BSF(EK|KK), (but|although) BSF(EK|KK) was requested:"
    r"ase2sprkkr.common.warnings.DataValidityWarning"
)

from gui_test_support import assert_parameter_tooltips

def ek_parameters():
    parameters = InputParameters.create("bsfek")
    parameters.set({"ENERGY": {"NE": [200], "EMIN": -.2, "EMAX": 1.}, "TASK": {
        "NK": 250, "KA": [[0., 0., 0.], [.5, 0., 0.]],
        "KE": [[.5, 0., 0.], [.5, .5, 0.]],
    }})
    return parameters


def kk_parameters():
    parameters = InputParameters.create("bsfkk")
    parameters.set({"ENERGY": {"EMINEV": 0.}, "TASK": {
        "KA": [.1, .2, .3], "K1": [1., 0., 0.], "K2": [0., 1., 0.],
        "NK1": 45, "NK2": 55,
    }})
    return parameters


def test_kpath_editor_parent_and_atomic_history(application, monkeypatch):
    import ase2sprkkr.gui.k_path as k_path_module

    atoms = Atoms("Fe", cell=[2.8, 2.8, 2.8], pbc=True)
    original = ek_parameters()
    dialog = GuidedInputParametersDialog("bsf", original, atoms=atoms)
    path = ("TASK", "KPATH")
    help_text = "Predefined path in k-space"
    assert_parameter_tooltips(dialog, path, help_text)
    for view in dialog.editors_for(path):
        assert help_text in view.control.path_combo.toolTip()
        assert help_text in view.control.path_summary.toolTip()
    editor = dialog.editors_for(path)[0]
    calls = []
    result = {"NKDIR": 1, "NK": 42, "KA": [[0., 0., 0.]], "KE": [[0., .5, .5]]}

    def select_path(structure, *, parent):
        calls.append((structure, parent))
        return result if len(calls) == 2 else None

    monkeypatch.setattr(k_path_module, "k_path_gui", select_path)
    editor.control.path_edit.click()
    assert not dialog.session.is_modified() and dialog.session.undo_stack.count() == 0
    editor.control.path_edit.click()
    assert len(calls) == 2 and all(a is atoms and p is dialog for a, p in calls)
    assert dialog.session.undo_stack.count() == 1
    np.testing.assert_array_equal(dialog.session.value(("TASK", "KE")), result["KE"])
    assert dialog.session.value(("TASK", "NK")) == 42
    dialog.session.undo_stack.undo()
    assert not dialog.session.is_modified()
    np.testing.assert_array_equal(dialog.session.value(("TASK", "KE")), original.TASK.KE())
    dialog.session.undo_stack.redo()
    np.testing.assert_array_equal(dialog.session.value(("TASK", "KE")), result["KE"])
    # The original parameters are never modified by the guided editor.
    assert original.TASK.NK() == 250
    dialog.close()


def switch(dialog, mode):
    editor = dialog.editors_for(("ENERGY", "NE"))[0]
    editor.control.mode_combo.setCurrentIndex(editor.control.mode_combo.findData(mode))
    assert not editor.error
    return editor


@pytest.mark.parametrize("points", [None, 100001])
def test_mesh_commit_preserves_imported_count_and_explicitness(application, points):
    parameters = InputParameters.create("bsfek")
    parameters.TASK.KPATH.set(6)
    if points is not None:
        parameters.ENERGY.NE.set([points])
    dialog = GuidedInputParametersDialog("bsf", parameters)
    for editor in dialog.editors_for(("ENERGY", "NE")):
        if editor.placement.editor == "bsf_mesh":
            assert editor.control.energy_count.value() == (points or 200)
            assert editor.control.commit()
    assert dialog.session.value(("ENERGY", "NE"))[0] == (points or 200)
    assert dialog.session.option(("ENERGY", "NE")).is_set() == (points is not None)
    assert dialog.session.undo_stack.count() == 0
    assert dialog.session.value(("TASK", "KPATH")) == "6"
    assert dialog.session.working_parameters.task_name == "BSFEK"
    dialog.close()


def test_mode_switch_is_atomic_and_undo_restores_custom_segments(application, tmp_path):
    parameters = ek_parameters()
    dialog = GuidedInputParametersDialog("bsf", parameters)
    assert dialog.session.working_parameters.task_name == "BSFEK"
    np.testing.assert_array_equal(dialog.session.value(("TASK", "KA")), parameters.TASK.KA())
    assert dialog.session.value(("TASK", "KPATH")) is None
    assert not dialog.session.is_modified()
    assert dialog._commit_pending()
    assert_serialized_mode(dialog, "BSFEK", tmp_path)
    quick_path, primary_path = dialog.editors_for(("TASK", "KPATH"))
    for path in ("6", "7", "10"):
        quick_path.control.path_combo.setCurrentIndex(quick_path.control.path_combo.findData(path))
        assert not quick_path.error and primary_path.control.path_combo.currentData() == path
        result = dialog.session.result()
        result.CONTROL.POTFIL.set("Fe.pot")
        filename = tmp_path / "Fe_BSF.inp"
        with pytest.warns(DataValidityWarning, match=r"TASK\.(KA_EK|KE) is inactive"):
            result.save_to_file(str(filename))
        assert InputParameters.from_file(str(filename)).TASK.KPATH() == path
        dialog.session.undo_stack.undo()
        application.processEvents()
        assert quick_path.control.path_combo.currentData() is None and not dialog.session.is_modified()
        dialog.session.undo_stack.redo()
        application.processEvents()
        assert primary_path.control.path_combo.currentData() == path
        dialog.session.undo_stack.undo()
    dialog.show()
    application.processEvents()
    quick, detail = [e for e in dialog.editors_for(("ENERGY", "NE"))
                     if e.placement.editor == "bsf_mesh"]
    assert not dialog.editors_for(("TASK", "KPATH"))[0].isHidden()
    assert dialog.editors_for(("TASK", "NK1"))[0].isHidden()
    switch(dialog, "BSFKK")
    assert not any(issue.code == "bsf_mode_mismatch" for issue in dialog.session.diagnostics)
    assert detail.control.mode_combo.currentData() == "BSFKK"
    assert not quick.control.energy_count.isEnabled()
    assert dialog.editors_for(("TASK", "KPATH"))[0].isHidden()
    assert not dialog.editors_for(("TASK", "NK1"))[0].isHidden()
    assert dialog.editors_for(("ENERGY", "EMAX"))[0].isHidden()
    assert dialog.session.undo_stack.count() == 1
    current = dialog.session.working_parameters
    assert current.task_name == "BSFKK"
    assert current.ENERGY.NE()[0] == 1
    assert current.ENERGY.EMIN() == 1.
    assert current.ENERGY.EMAX() == 1.
    assert all(current.TASK[name]() is None for name in ("K1", "K2", "NK1", "NK2"))
    assert not dialog.calculate_button.isEnabled()
    np.testing.assert_array_equal(current.TASK.KA(), parameters.TASK.KA()[0])
    assert current.TASK["NK"]() == 250
    np.testing.assert_array_equal(current.TASK["KE"](), parameters.TASK.KE())
    current.validate(why="set")
    dialog.select_page("output")
    dialog.undo_button.click()
    application.processEvents()
    assert quick.control.mode_combo.currentData() == detail.control.mode_combo.currentData() == "BSFEK"
    assert quick.control.mode_combo.hasFocus()
    assert not dialog.editors_for(("ENERGY", "EMAX"))[0].isHidden()
    assert not dialog.session.is_modified()
    np.testing.assert_array_equal(dialog.session.value(("TASK", "KA")), parameters.TASK.KA())
    np.testing.assert_array_equal(dialog.session.value(("TASK", "KE")), parameters.TASK.KE())
    dialog.session.undo_stack.redo()
    application.processEvents()
    assert dialog.session.working_parameters.task_name == "BSFKK"
    assert not dialog.calculate_button.isEnabled()
    dialog.session.mutate(
        lambda p: p.TASK.set(K1=[1., 0., 0.], K2=[0., 1., 0.], NK1=45, NK2=55),
        text="Set plane geometry and sampling",
    )
    assert dialog.calculate_button.isEnabled()
    assert_serialized_mode(dialog, "BSFKK", tmp_path)
    switch(dialog, "BSFEK")
    current = dialog.session.working_parameters
    assert current.TASK.KPATH() is None
    np.testing.assert_array_equal(current.TASK.KA(), parameters.TASK.KA())
    np.testing.assert_array_equal(current.TASK.KE(), parameters.TASK.KE())
    assert (current.TASK["NK1"](), current.TASK["NK2"]()) == (45, 55)
    current.validate(why="set")
    assert_serialized_mode(dialog, "BSFEK", tmp_path)
    dialog.close()


def test_mode_switch_transfers_nonzero_origin_without_inventing_plane(application):
    parameters = ek_parameters()
    parameters.TASK.set(KA=[[.3, .4, .5]], KE=[[.6, .7, .8]])
    dialog = GuidedInputParametersDialog("bsf", parameters)
    switch(dialog, "BSFKK")
    task = dialog.session.working_parameters.TASK
    np.testing.assert_allclose(task.KA(), [.3, .4, .5])
    assert all(task[name]() is None and not task[name].is_set()
               for name in ("K1", "K2", "NK1", "NK2"))
    assert not dialog.calculate_button.isEnabled()
    assert dialog.session.undo_stack.count() == 1
    dialog.session.undo_stack.undo()
    assert dialog.session.working_parameters.task_name == "BSFEK"
    np.testing.assert_allclose(dialog.session.working_parameters.TASK.KA(), [[.3, .4, .5]])
    dialog.close()


def assert_serialized_mode(dialog, mode, tmp_path):
    result = dialog.session.result()
    result.CONTROL.POTFIL.set("Fe.pot")
    filename = tmp_path / f"Fe_BSF_{mode}.inp"
    # The editor deliberately retains the other mode's parameters. Saving
    # validates the input and excludes those inactive values from the file.
    inactive = "NK|KA_EK|KE" if mode == "BSFKK" else "K1|K2|NK1|NK2|KA_KK"
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            rf"^Input item TASK\.({inactive}) is inactive and will not be saved$",
            DataValidityWarning,
        )
        result.save_to_file(str(filename))
    text = filename.read_text()
    assert InputParameters.from_file(str(filename)).task_name == mode
    if mode == "BSFKK":
        assert all(token in text for token in ("NK1=", "NK2=", "K1=", "K2="))
        assert not any(token in text for token in ("KPATH=", "NKDIR=", "KE1=", "KA1="))
    else:
        assert "NK1=" not in text and "K1=" not in text
        assert "KPATH=" in text or ("KA1=" in text and "KE1=" in text)



def test_bsf_dependencies_follow_model_and_kkr_choices(application):
    dialog = GuidedInputParametersDialog("bsf", ek_parameters())
    assert [page.id for page in dialog.spec.pages] == ["quick", "energy", "path", "physical", "kkr", "output"]
    primary = dialog.spec.primary_pages()
    assert primary[("MODE", "MODE")] == primary[("CONTROL", "NONMAG")] == "physical"
    assert primary[("CPA", "NITER")] == primary[("STRCONST", "ETA")] == "kkr"
    quick, detail = dialog.editors_for(("TASK", "NK"))
    quick.control.setValue(321)
    assert quick.commit() and detail.control.value() == 321
    dialog.session.undo_stack.undo()
    assert detail.control.value() == 250
    assert dialog.session.value(("ENERGY", "NE"))[0] == 200

    def enabled(section, name):
        return dialog.editors_for((section, name))[0].control.isEnabled()

    def set_value(section, name, value):
        dialog.session.set_value((section, name), value)

    set_value("CONTROL", "NONMAG", True)
    assert not enabled("MODE", "MDIR")
    set_value("MODE", "OP", "LDA+U")
    assert enabled("MODE", "LOPT") and enabled("MODE", "UEFF")
    set_value("MODE", "IEREF", -1)
    assert enabled("MODE", "EREF")
    set_value("MODE", "OP", "NONE")
    assert not enabled("MODE", "UEFF") and not enabled("MODE", "EREF")
    dialog.close()


def test_bsf_vector_cells_and_cpa_roundtrip(application, tmp_path, monkeypatch):
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QLineEdit

    import ase2sprkkr_gui.gui.widgets.input_parameters.bsf as editors

    def unexpected_mode_switch(*args):
        pytest.fail("Building the KPATH menu must not probe choices by changing BSF mode")

    with monkeypatch.context() as patch:
        patch.setattr(editors, "set_energy_points", unexpected_mode_switch)
        dialog = GuidedInputParametersDialog("bsf", InputParameters.create("bsfkk"))
        option = dialog.session.option(("TASK", "KPATH"))
        expected = {option._definition.type.convert(value) for value, _ in option._definition.type.items()}
        for editor in dialog.editors_for(("TASK", "KPATH")):
            combo = editor.control.path_combo
            assert {combo.itemData(i) for i in range(1, combo.count())} == expected
        assert not dialog.session.is_modified()
    assert not dialog.calculate_button.isEnabled()
    emin = dialog.editors_for(("ENERGY", "EMIN"))
    assert {editor.accessibleName() for editor in emin} == {"Fixed energy"}
    switch(dialog, "BSFEK")
    assert dialog.session.value(("TASK", "KPATH")) is None
    assert not dialog.calculate_button.isEnabled()
    assert {editor.accessibleName() for editor in emin} == {"Minimum energy"}
    dialog.session.undo_stack.undo()
    assert not dialog.calculate_button.isEnabled()
    assert {editor.accessibleName() for editor in emin} == {"Fixed energy"}
    imported = kk_parameters()
    dialog.session.replace_parameters(imported)
    assert dialog.session.working_parameters.task_name == "BSFKK"
    np.testing.assert_array_equal(dialog.session.value(("TASK", "KA")), imported.TASK.KA())
    assert dialog.session.value(("TASK", "KPATH")) is None
    assert dialog._commit_pending()
    assert_serialized_mode(dialog, "BSFKK", tmp_path)
    assert dialog.calculate_button.isEnabled()
    dialog.show()
    dialog.select_page("path")
    application.processEvents()
    for name in ("KA", "K1", "K2"):
        table = dialog.editors_for(("TASK", name))[0].control.table
        assert table.rowCount() == 1
        assert table.height() == table.horizontalHeader().sizeHint().height() + table.rowHeight(0) + 2 * table.frameWidth()
        assert table.viewport().height() <= table.rowHeight(0) + 1
    vector = dialog.editors_for(("TASK", "K1"))[0].control
    index = vector.table.model().index(0, 1)
    editor = QLineEdit()
    editor.setText("1/2")
    vector.delegate.setModelData(editor, vector.table.model(), index)
    np.testing.assert_array_equal(dialog.session.value(("TASK", "K1")), [1., .5, 0.])
    dialog.session.undo_stack.undo()
    np.testing.assert_array_equal(dialog.session.value(("TASK", "K1")), [1., 0., 0.])
    dialog.session.undo_stack.redo()
    vector.table.item(0, 0).setData(Qt.ItemDataRole.EditRole, "bad")
    assert not dialog._commit_pending()
    for column in range(3):
        vector.table.item(0, column).setData(Qt.ItemDataRole.EditRole, "")
    assert dialog.session.value(("TASK", "K1")) is None
    assert not dialog.calculate_button.isEnabled()
    dialog.session.undo_stack.undo()
    assert dialog.calculate_button.isEnabled()
    cpa = dialog.editors_for(("CPA", "NITER"))[0]
    cpa.control.setValue(40)
    assert cpa.commit()
    tolerance = dialog.editors_for(("CPA", "TOL"))[0]
    tolerance.control.setValue(1e-6)
    assert tolerance.commit()
    parameters = dialog.session.result()
    parameters.CONTROL.POTFIL.set("Fe.pot")
    filename = tmp_path / "Fe_BSF.inp"
    parameters.save_to_file(str(filename))
    loaded = InputParameters.from_file(str(filename))
    assert loaded.CPA.NITER() == 40 and loaded.CPA.TOL() == 1e-6
    np.testing.assert_array_equal(loaded.TASK.K1(), [1., .5, 0.])
    assert dialog._commit_pending()
    origin, = dialog.editors_for(("TASK", "KA"))
    assert origin.control._rows() == [[.1, .2, .3]]
    QApplication.clipboard().setText("0.4\t0.5\t0.6")
    origin.control.paste()
    np.testing.assert_array_equal(dialog.session.value(origin.path), [.4, .5, .6])
    switch(dialog, "BSFEK")
    path = dialog.editors_for(("TASK", "KPATH"))[-1]
    combo = path.control.path_combo
    assert {combo.itemData(i) for i in range(combo.count())} == {
        None, "0", "1", "2", "3", "4", "5", "6", "7", "10",
    }
    assert not path.error
    assert combo.currentData() is None
    assert dialog.session.value(path.path) is None
    assert origin.control._rows()[0][:3] == [.4, .5, .6]
    # Complete the custom path explicitly, without relying on a seeded endpoint.
    origin.control.table.setCurrentCell(0, 3)
    QApplication.clipboard().setText("0.8\t0.5\t0.6")
    origin.control.paste()
    assert not origin.error
    np.testing.assert_array_equal(dialog.session.value(("TASK", "KE")), [[.8, .5, .6]])
    assert_serialized_mode(dialog, "BSFEK", tmp_path)
    switch(dialog, "BSFKK")
    np.testing.assert_array_equal(dialog.session.value(("TASK", "KA")), [.4, .5, .6])
    assert_serialized_mode(dialog, "BSFKK", tmp_path)
    dialog.close()


@pytest.mark.parametrize("expert", [False, True])
def test_validation_diagnostics_panel_tracks_predefined_path_and_undo(application, expert):
    from ase2sprkkr_gui.gui.dialogs.expert_input import InputParametersDialog

    parameters = ek_parameters()
    dialog = (InputParametersDialog(parameters, calculation_mode=True) if expert
              else GuidedInputParametersDialog("bsf", parameters))
    panel = dialog.diagnostics_panel

    def messages():
        return {panel.messages.item(i).text() for i in range(panel.messages.count())}

    initial = messages()
    assert dialog.calculate_button.isEnabled()
    dialog.session.mutate(lambda p: p.TASK.set(KA=None, KE=None), text="Clear custom path")
    assert not panel.isHidden()
    assert any("specify either TASK.KPATH" in message for message in messages())
    assert "Errors (0)" not in panel.toggle.text()
    assert not dialog.calculate_button.isEnabled()
    if not expert:
        views = dialog.form.views_for(("TASK", "KPATH"))
        assert views and all("color:" in view.label.styleSheet() for view in views)
        assert all("specify either" in view.label.toolTip() for view in views)
        assert all("border: 2px solid" in view.editor.control.styleSheet() for view in views)
    else:
        application.processEvents()
        row = dialog.tree_editor.option_item(("TASK", "KA_EK"))
        assert row is not None and not row.icon(0).isNull()
    dialog.session.undo_stack.undo()
    assert messages() == initial
    assert dialog.calculate_button.isEnabled()
    if not expert:
        assert all(not view.label.styleSheet() for view in views)
        assert all(not view.editor.control.styleSheet() for view in views)
    dialog.session.set_value(("TASK", "KPATH"), "6")
    assert {
        "Input item TASK.KA_EK is inactive and will not be saved",
        "Input item TASK.KE is inactive and will not be saved",
    } <= messages()
    assert not panel.isHidden()
    assert dialog.calculate_button.isEnabled()

    item = next(panel.messages.item(i) for i in range(panel.messages.count())
                if "TASK.KE is inactive" in panel.messages.item(i).text())
    panel.messages.clearSelection()
    panel._copy(all_items=True)
    assert all(message in application.clipboard().text() for message in messages())
    item.setSelected(True)
    panel._copy()
    assert application.clipboard().text() == item.toolTip()
    if expert:
        row = dialog.tree_editor.option_item(("TASK", "KE"))
        assert row is not None
        dialog.tree_editor.filter_edit.setText("unrelated")
        dialog.tree_editor.set_show_changed_only(True)
        panel.messages.itemClicked.emit(item)
        assert dialog.tree_editor.tree.currentItem() is row
        assert not row.isHidden()
    else:
        dialog.select_page("output")
        panel.messages.itemClicked.emit(item)
        assert dialog.navigation.currentRow() == dialog._page_indexes["output"]

    panel.toggle.click()
    assert panel.messages.isHidden()
    dialog.session.undo_stack.undo()
    assert messages() == initial
    assert panel.isHidden() == (not initial)
    dialog.session.undo_stack.redo()
    assert not panel.isHidden() and panel.messages.isHidden()
    panel.toggle.click()
    assert not panel.messages.isHidden()
    dialog.close()
