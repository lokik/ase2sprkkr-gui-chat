from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from ase import Atoms
from kkrunner.files import FileVersion

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.result_store import ResultStore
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


def test_historical_state_keeps_only_the_snapshot_or_potential_and_restores_structure(tmp_path):
    potential = tmp_path / "Fe.pot"
    potential.write_text("potential", encoding="utf-8")
    original = _atoms()
    original.potential = object()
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

    record = store.add_result(
        LoadedResult(SimpleNamespace(task_name="dos", produces_potential=False, output_values={})),
        input_state_id=state_id, input_parameters={}, directory=None,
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


def test_history_publication_uses_recorded_native_membership(tmp_path):
    from ase2sprkkr.outputs import ResultLoader, TaskResult

    stdout = tmp_path / "Fe_SCF.out"
    stdout.write_text("original stdout")
    result = TaskResult(None, None, tmp_path, output_file=stdout, task_name="DOS")
    store = ResultStore()
    kwargs = dict(input_state_id=None, input_parameters=None, directory=str(tmp_path))

    # Publishing is not an implicit import.
    import pytest
    with pytest.raises(ValueError, match="assembled before publication"):
        store.add_result(LoadedResult(result), **kwargs)
    assert not store.results

    ResultLoader().associate_result(result)
    captured = result.file_manifest
    stdout.write_text("replacement")
    record = store.add_result(LoadedResult(result), **kwargs)
    assert record.files is captured
    assert record.output_path == stdout
    assert record.output_version is captured.outputs.stdout.version
    assert not record.output_version.is_current(stdout)
