from __future__ import annotations

from datetime import datetime
import pytest

from ase import Atoms
from ase2sprkkr import InputParameters
from ase2sprkkr_gui.gui.application.execution_cancellation import RunCancellation

from ase2sprkkr_gui.gui.application.sprkkr_execution import SprkkrExecution
from ase2sprkkr_gui.gui.application.workspace_controller import CalculationRequest
from ase2sprkkr_gui.gui.input_parameters.dataset import (
    apply_default_dataset,
    filename_component,
    generated_dataset,
)


@pytest.mark.parametrize("mode, formula, options, expected", [
    ("datetime", "Fe2O3", {"now": datetime(2026, 10, 11, 18, 7, 8, 123456)}, "Fe2O3_20261011_180708_123"),
    ("uuid", "Fe", {"uuid_hex": "0123456789abcdef"}, "Fe_0123456789ab"),
    ("empty", "Fe", {}, None),
])
def test_generated_dataset(mode, formula, options, expected):
    assert generated_dataset(mode, Atoms(formula), **options) == expected


def test_apply_default_dataset_uses_injected_mode(monkeypatch):
    assert filename_component("Fe run/01") == "Fe_run_01"
    parameters = InputParameters.create("SCF")
    parameters.CONTROL.DATASET.set(None)
    calls = []

    def generate(mode, atoms):
        calls.append((mode, atoms))
        return "injected"

    monkeypatch.setattr(
        "ase2sprkkr_gui.gui.input_parameters.dataset.generated_dataset",
        generate,
    )
    atoms = Atoms("Fe")

    apply_default_dataset(parameters, "uuid", atoms)

    assert calls == [("uuid", atoms)]
    assert parameters.CONTROL.DATASET() == "injected"


@pytest.mark.parametrize("prefix", ["runs/Fe-01", "Železo/Fe%T%c", ".Fe", "absolute"])
@pytest.mark.parametrize("operation", ["save", "run"])
def test_preparation_preserves_native_dataset_paths(tmp_path, prefix, operation):
    from pathlib import Path
    from ase.build import bulk

    dataset = str(tmp_path / "nested/Fe") if prefix == "absolute" else prefix
    parameters = InputParameters.create("SCF")
    parameters.CONTROL.DATASET = dataset
    request = CalculationRequest(
        atoms=bulk("Fe"), input_parameters=parameters, directory=str(tmp_path),
        state_id=1,
    )
    execution = SprkkrExecution(request, RunCancellation())
    expected = tmp_path / dataset
    input_path = expected.with_name(f"{expected.name}_SCF.inp")
    potential_path = expected.with_name(f"{expected.name}.pot")
    if operation == "run":
        runner = execution._create_runner(execution._calculator())
        try:
            output_path = expected.with_name(f"{expected.name}_SCF.out")
            assert Path(runner.spec.files.outputs.stdout.local_path) == output_path
            assert output_path.is_file()
        finally:
            runner.close()
    else:
        _written, actual_input, actual_potential, actual_output = execution.prepare_files()
        assert Path(actual_input) == input_path
        assert Path(actual_potential) == potential_path
        assert actual_output is None
    saved = InputParameters.from_file(input_path)
    assert saved.CONTROL.DATASET() == str(expected.relative_to(tmp_path))
    assert (tmp_path / saved.CONTROL.POTFIL()).resolve() == potential_path
    assert potential_path.is_file()
    assert parameters.CONTROL.DATASET() == dataset


def test_unset_dataset_uses_conventional_names():
    parameters = InputParameters.create("SCF")
    parameters.CONTROL.DATASET.set(None)
    request = CalculationRequest(atoms=Atoms("Fe"), input_parameters=parameters,
                                 directory=".", state_id=1)
    assert SprkkrExecution(request, RunCancellation()).file_names() == (
        "%a_%T.inp",
        "%a.pot",
        "%a_%T.out",
    )
