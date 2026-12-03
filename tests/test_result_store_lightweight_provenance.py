from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase2sprkkr import SPRKKRAtoms
from kkrunner.files import FileVersion

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult, PotentialVersionChanged
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController


def _atoms() -> Atoms:
    atoms = Atoms("FeNi", positions=((0, 0, 0), (1, 1, 1)), cell=(3, 3, 3), pbc=True)
    atoms.set_array("spacegroup_kinds", np.asarray((0, 1), dtype=int))
    atoms.set_array("labels", np.asarray(("a", "b"), dtype=object))
    atoms.info["occupancy"] = {
        "0": {"Fe": 0.75, "Co": 0.25},
        "1": {"Ni": 1.0},
    }
    return atoms


def test_historical_state_keeps_only_the_snapshot_or_potential_and_restores_structure(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot"
    potential.write_text("potential", encoding="utf-8")
    original = SPRKKRAtoms.promote_ase_atoms(_atoms(), symmetry=False)
    original._potential = SimpleNamespace(atoms=original)
    controller = WorkspaceController(WorkspaceState(atoms=original))
    store = controller.result_store
    state_id = controller.state_id
    assert controller.structure_id is not None and state_id is not None
    state = store.state(state_id)
    assert not hasattr(state, "atoms") and state.structure_snapshot is not None
    version = FileVersion.capture(potential)
    _, backed_id = store.new_structure_state(original, potential_path=str(potential), potential_version=version)
    backed = store.state(backed_id)
    assert not hasattr(backed, "atoms")
    assert backed.potential_version == version and version.available
    assert backed.structure_snapshot is None
    file_result = store.add_result(
        LoadedResult(SimpleNamespace(task_name="dos", produces_potential=False), potential_path=potential),
        input_state_id=backed_id, input_parameters=None, directory=str(tmp_path),
    )

    child = store.new_child_state(state_id, potential_path=None)
    record = store.add_result(
        LoadedResult(SimpleNamespace(task_name="dos", produces_potential=False, output_values={})),
        input_state_id=child, input_parameters={}, directory=None,
    )
    controller.replace_structure(Atoms("Cu"))
    original.positions[:] = 9
    original.info["occupancy"]["0"]["Fe"] = 0.0
    controller.use_result_state(record.id)
    restored = controller.atoms
    assert restored is not original
    assert restored.get_chemical_symbols() == ["Fe", "Ni"]
    assert np.allclose(restored.positions, ((0, 0, 0), (1, 1, 1)))
    assert restored.arrays["spacegroup_kinds"].tolist() == [0, 1]
    assert restored.arrays["labels"].tolist() == ["a", "b"]
    assert restored.info["occupancy"]["0"] == {"Fe": 0.75, "Co": 0.25}
    assert not getattr(restored, "has_potential", lambda: False)()
    assert controller.potential_path is None and controller.restarted

    # A missing authoritative potential must not be reconstructed from unrelated retained atoms.
    potential.unlink()
    from ase2sprkkr_gui.gui.application import result_loading
    monkeypatch.setattr(result_loading, "load_potential_atoms",
                        lambda *a, **kw: pytest.fail("Missing historical POTFIL must fail before parsing"))
    with pytest.raises(PotentialVersionChanged):
        controller.use_result_state(file_result.id)
    assert controller.atoms is restored
