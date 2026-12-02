from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QWidget
from ase import Atoms

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.widgets.result_actions import ResultActionsWidget
from ase2sprkkr_gui.main import GuiApplication


def _loaded(name: str) -> LoadedResult:
    return LoadedResult(
        result=SimpleNamespace(
            task_name="dos",
            produces_potential=False,
            output_file=f"{name}.out",
            output_values={},
        ),
        output_path=None,
        potential_path=None,
        atoms=None,
        potential_error=None,
        directory=None,
        input_parameters=None,
    )


def test_result_import_rebuilds_tree_once_and_selection_does_not_rebuild(tmp_path, monkeypatch):
    _application = QApplication.instance() or QApplication([])
    gui = GuiApplication(
        recent_files_path=tmp_path / "recent.json",
        settings_path=tmp_path / "settings.json",
    )
    widget = ResultActionsWidget(
        lambda _value, _action: None,
        show_values_without_actions=True,
    )
    window = QWidget()
    window.result_actions_widget = widget
    rebuilds = []
    original = widget.set_model

    def observe(model):
        rebuilds.append(model)
        return original(model)

    monkeypatch.setattr(widget, "set_model", observe)
    gui._wire_result_actions(window)
    rebuilds.clear()  # Presenter initial projection.

    first = gui.controller.adopt_external_result(_loaded("first"), select_result=True)
    assert first.record is not None
    assert len(rebuilds) == 1
    assert rebuilds[-1].selected_result_id == first.record.id
    background = gui.controller.adopt_external_result(_loaded("background"))
    assert widget.selected_result_id == first.record.id
    assert len(rebuilds) == 2

    second = gui.controller.adopt_external_result(_loaded("second"), select_result=True)
    assert second.record is not None
    assert len(rebuilds) == 3
    assert rebuilds[-1].selected_result_id == second.record.id
    widget._selector.setCurrentItem(widget._find_result_item(first.record.id))
    assert widget.presented_result_id == first.record.id
    assert len(rebuilds) == 3

    with gui.controller.batch_external_results():
        for name in ("third", "fourth", "fifth"):
            final = gui.controller.adopt_external_result(_loaded(name), select_result=True)
        assert len(rebuilds) == 3

    assert len(rebuilds) == 4
    assert rebuilds[-1].selected_result_id == final.record.id
    assert widget.selected_result_id == final.record.id
    gui.controller.replace_structure(Atoms('Fe'))
    rebuilds.clear()
    gui.controller.update_empty_spheres(lambda atoms, _: (atoms + Atoms('X'), 1, True),
                                        expected_structure_generation=gui.controller.structure_generation)
    assert len(rebuilds) == 1
    window.close()
    widget.close()
