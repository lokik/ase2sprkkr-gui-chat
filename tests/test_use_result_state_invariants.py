from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication
from ase import Atoms
from ase2sprkkr import SPRKKRAtoms
from kkrunner.files import FileVersion

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult, PotentialVersionChanged
from ase2sprkkr_gui.gui.presenters.result_actions import ResultActionsPresenter
from ase2sprkkr_gui.gui.widgets.result_actions import ResultActionsWidget
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController


class _Parameters:
    def copy(self, *, copy_values: bool):
        assert copy_values
        return self


def _atoms_with_potential(marker: str, *, x: float = 0.0):
    atoms = SPRKKRAtoms.promote_ase_atoms(
        Atoms("Fe", positions=[[x, 0.0, 0.0]], cell=(2.8, 2.8, 2.8), pbc=True),
        symmetry=False,
    )
    atoms._potential = SimpleNamespace(atoms=atoms, marker=marker)
    return atoms


def _loaded_scf(atoms, potential_path: str | Path | None = None):
    return LoadedResult(
        result=SimpleNamespace(
            task_name="scf",
            produces_potential=True,
            output_values={},
        ),
        output_path=None,
        potential_path=(Path(potential_path) if potential_path is not None else None),
        atoms=atoms,
        potential_error=None,
        directory=None,
        parsed_potential_version=FileVersion.capture(potential_path) if potential_path else None,
    )


def test_use_result_state_never_substitutes_current_atoms_for_historical_state(tmp_path):
    controller = WorkspaceController(
        WorkspaceState(
            atoms=_atoms_with_potential("root"),
            input_parameters=_Parameters(),
            directory=str(tmp_path),
        )
    )
    current_request = controller.create_calculation_request()
    historical_request = controller.create_calculation_request()

    current_atoms = _atoms_with_potential("current", x=0.1)
    current = controller.adopt_calculation_result(
        _loaded_scf(current_atoms),
        request=current_request,
    )
    assert current.workspace_updated

    historical_atoms = _atoms_with_potential("historical", x=0.2)
    historical = controller.adopt_calculation_result(
        _loaded_scf(historical_atoms),
        request=historical_request,
    )
    assert not historical.workspace_updated
    assert current.record.input_state_id == historical.record.input_state_id
    assert controller.atoms is current_atoms

    controller.use_result_state(historical.record.id)

    assert controller.state_id == historical.record.output_state_id
    assert controller.atoms is not current_atoms
    assert controller.atoms is not historical_atoms
    np.testing.assert_allclose(controller.atoms.positions, historical_atoms.positions)
    assert not np.array_equal(controller.atoms.positions, current_atoms.positions)


def test_restore_uses_presented_version_even_if_file_is_overwritten(tmp_path):
    app = QApplication.instance() or QApplication([])
    historical_path = tmp_path / "historical.pot"
    current_path = tmp_path / "current.pot"
    historical_path.write_text("historical file", encoding="utf-8")
    current_path.write_text("current file", encoding="utf-8")

    controller = WorkspaceController(
        WorkspaceState(
            atoms=_atoms_with_potential("root"),
            input_parameters=_Parameters(),
            directory=str(tmp_path),
        )
    )
    historical_request = controller.create_calculation_request()
    historical = controller.adopt_calculation_result(
        _loaded_scf(_atoms_with_potential("historical"), historical_path),
        request=historical_request,
    )
    assert historical.workspace_updated

    current_request = controller.create_calculation_request()
    current = controller.adopt_calculation_result(
        _loaded_scf(_atoms_with_potential("current"), current_path),
        request=current_request,
    )
    assert current.workspace_updated

    widget = ResultActionsWidget(lambda *_: None, show_values_without_actions=True)
    presenter = ResultActionsPresenter(controller, widget)
    presenter.select_result(historical.record.id)
    intents = []
    presenter.useStateRequested.connect(lambda *args: intents.append(args))
    assert widget._use_state_button.toolTip() == "Use this potential"
    historical_path.write_text("replacement file", encoding="utf-8")
    widget._use_state_button.click()
    version = controller.result_store.state_for_result(historical.record).potential_version
    assert intents == [(historical.record.id, (historical_path.resolve(), version))]
    with pytest.raises(PotentialVersionChanged):
        controller.use_result_state(*intents[-1])
    assert controller.state_id == current.record.output_state_id

    presenter.refresh()
    assert widget._use_state_button.toolTip() == "Continue with current version of this potential"
    widget._use_state_button.click()
    assert intents[-1] == (historical.record.id, (historical_path.resolve(), FileVersion.capture(historical_path)))
    widget.close()
