from __future__ import annotations

from types import SimpleNamespace

import pytest
from ase import Atoms
from ase2sprkkr import InputParameters, ResultLoader, TaskResult
from kkrunner.files import FileManifest

from ase2sprkkr_gui.gui.application import result_loading as result_loading_module
from ase2sprkkr_gui.gui.application.result_loading import load_result, load_result_file
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController


def test_result_loading_resolves_relative_artifacts_from_result_directory(
    tmp_path, monkeypatch
):
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    output = run_directory / "Fe.out"
    converged = run_directory / "Fe_converged.pot"
    fallback_potential = run_directory / "Fe.pot"
    converged.touch()
    fallback_potential.touch()
    atoms = Atoms("Fe")
    potential_reads = []
    parameters = InputParameters.create("DOS")
    parameters.CONTROL.POTFIL = converged.name
    result = TaskResult(parameters, None, run_directory, output_file=output.name, task_name="DOS")
    result.files.add_file("converged", converged.name)
    result.files.add_file("potential", fallback_potential.name)

    def read_potential(path):
        potential_reads.append(path)
        return SimpleNamespace(atoms=atoms)

    monkeypatch.setattr(result_loading_module.ResultLoader, "potential",
                        lambda self, path, **kwargs: read_potential(path))

    loaded = load_result(ResultLoader().associate_result(result), fallback_directory=tmp_path / "unused-fallback")

    assert loaded.output_path == output.resolve()
    assert loaded.potential_path == converged.resolve()
    assert loaded.atoms is atoms
    assert loaded.potential_error is None
    assert loaded.directory == str(run_directory.resolve())
    assert loaded.input_parameters is parameters
    assert loaded.input_parameters_error is None
    assert potential_reads == [str(converged.resolve())]


def test_result_loading_keeps_input_parameter_parse_failure_nonfatal(tmp_path):
    error = ValueError("broken input")

    class Result(TaskResult):
        @property
        def input_parameters(self):
            raise error

    result = Result(None, None, tmp_path, task_name="DOS")
    result.file_manifest = FileManifest()
    loaded = load_result(result, fallback_directory=tmp_path)

    assert loaded.input_parameters is None
    assert loaded.input_parameters_error is error


def test_result_loading_uses_output_file_before_explicit_output_fallback(tmp_path):
    result = TaskResult(None, None, tmp_path, output_file="metadata.out", task_name="DOS")

    loaded = load_result(
        ResultLoader().associate_result(result),
        fallback_directory=tmp_path,
        output_fallback=tmp_path / "external.out",
    )

    assert loaded.output_path == (tmp_path / "metadata.out").resolve()
    assert loaded.directory == str(tmp_path.resolve())


def test_result_loading_reports_a_potential_path_that_is_not_a_file(tmp_path):
    potential_directory = tmp_path / "potential.pot"
    potential_directory.mkdir()
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    result.files.add_file("potential", potential_directory.name)

    loaded = load_result(ResultLoader().associate_result(result), fallback_directory=None)

    assert loaded.potential_path == potential_directory.resolve()
    assert loaded.atoms is None
    assert isinstance(loaded.potential_error, OSError)


def test_missing_output_path_is_advisory_provenance(tmp_path):
    missing_output = tmp_path / "missing.out"
    result = TaskResult(None, None, tmp_path, output_file=missing_output.name, task_name="DOS")

    with pytest.raises(ValueError, match="captured file manifest"):
        load_result(result, fallback_directory=tmp_path)
    loaded = load_result(ResultLoader().associate_result(result), fallback_directory=tmp_path)

    assert loaded.output_path == missing_output.resolve()
    assert not missing_output.exists()
    assert loaded.potential_error is None


def test_missing_referenced_potential_is_nonfatal_and_does_not_replace_workspace(
    tmp_path, monkeypatch
):
    output = tmp_path / "external.out"
    output.touch()
    missing = tmp_path / "missing.pot"
    result = TaskResult(None, None, tmp_path, output_file=output.name, task_name="SCF")
    result.produces_potential = True
    result.files.add_file("converged", missing.name)
    monkeypatch.setattr(
        result_loading_module.TaskResult,
        "_parse_file",
        staticmethod(lambda _path, **_kwargs: result),
    )
    original_atoms = Atoms("Cu")
    controller = WorkspaceController(
        WorkspaceState(atoms=original_atoms, potential_path="Cu.pot")
    )

    adoption = controller.adopt_external_result(load_result_file(output))

    assert adoption.potential_path == missing.resolve()
    assert isinstance(adoption.potential_error, OSError)
    assert controller.result_store.results[0].result is result
    assert controller.atoms is original_atoms
    assert controller.potential_path == "Cu.pot"


def test_result_parse_failure_has_no_workspace_side_effects(tmp_path, monkeypatch):
    atoms = Atoms("Cu")
    workspace = WorkspaceState(
        atoms=atoms,
        directory="original",
        potential_path="Cu.pot",
    )
    controller = WorkspaceController(workspace)
    structure_generation = controller.structure_generation
    input_generation = controller.input_parameters_generation
    directory_generation = controller.directory_generation
    project_generation = controller.active_project_generation
    monkeypatch.setattr(
        result_loading_module.TaskResult,
        "_parse_file",
        staticmethod(lambda _path, **_kwargs: (_ for _ in ()).throw(ValueError("broken output"))),
    )

    (tmp_path / "broken.out").touch()
    with pytest.raises(ValueError, match="broken output"):
        load_result_file(tmp_path / "broken.out")

    assert controller.structure_generation == structure_generation
    assert controller.input_parameters_generation == input_generation
    assert controller.directory_generation == directory_generation
    assert controller.active_project_generation == project_generation
    assert controller.atoms is atoms
    assert controller.directory == "original"
    assert controller.potential_path == "Cu.pot"
    assert controller.result_store.results == ()


def test_native_cluster_result_requires_and_reuses_original_host(native_embedded_potentials):
    from ase2sprkkr import PeriodicPotential

    host_path, cluster_path = native_embedded_potentials
    host = PeriodicPotential.from_file(host_path)
    with pytest.raises(ValueError, match="requires a host"):
        result_loading_module.load_potential_atoms(cluster_path)

    loaded = result_loading_module.load_potential_atoms(cluster_path, embedding_host=host)
    assert loaded.embedding_host is host


def test_native_pot_extension_cluster_is_detected_by_header(tmp_path):
    from ase2sprkkr import Potential

    periodic = tmp_path / "bulk.pot"
    embedded = tmp_path / "cluster.pot_new"
    periodic.write_text("GLOBAL SYSTEM PARAMETER\nNQ 1\n", encoding="utf-8")
    embedded.write_text("GLOBAL SYSTEM PARAMETER\nNQCLU 3\n", encoding="utf-8")
    assert not Potential.is_cluster_file(periodic)
    assert Potential.is_cluster_file(embedded)
    assert not Potential.is_cluster_file(tmp_path / "missing.pot")


def test_imported_native_embedded_dos_preserves_host_version(tmp_path, native_embedded_potentials):
    """The reusable imported CLUPOT must retain its specific periodic host."""
    from ase2sprkkr import InputParameters
    from ase2sprkkr.outputs.readers.dos import DosResult
    from ase2sprkkr_gui.gui.application.result_loading import PotentialVersionChanged

    host, cluster = native_embedded_potentials

    parameters = InputParameters.for_task("DOS")
    parameters.CONTROL.CLUTYPE = "embedded"
    parameters.CONTROL.POTFIL = host.name
    parameters.CONTROL.POTFIL_CLU = cluster.name
    result = DosResult(parameters, None, tmp_path, task_name="dos")
    loaded = load_result(ResultLoader().associate_result(result), fallback_directory=tmp_path)
    assert loaded.potential_error is None
    assert loaded.atoms is not None
    assert len(loaded.source_dependencies) == 1
    assert loaded.source_dependencies[0][0] == host
    assert loaded.source_dependencies[0][1].is_current(host)

    controller = WorkspaceController(WorkspaceState())
    record = controller.adopt_external_result(loaded).record
    state = controller.result_store.state_for_result(record)
    assert state.potential_path == str(cluster)
    assert state.source_dependencies == loaded.source_dependencies
    assert state.structure_snapshot is None

    controller.use_result_state(record.id)
    assert controller.atoms.embedding_host is not loaded.atoms.embedding_host
    assert controller.atoms.get_chemical_formula() == loaded.atoms.get_chemical_formula()
    from ase2sprkkr_gui.gui.workflow.model import BuildEmbedding, WorkflowSection
    from ase2sprkkr_gui.gui.workflow.planner import WorkflowPlanner

    actions = WorkflowPlanner().for_workspace(controller).group(WorkflowSection.CREATE)
    assert next(action.title for action in actions.actions
                if action.command == BuildEmbedding()) == "Edit Embedded Cluster"

    host.write_text("changed host potential")
    with pytest.raises(PotentialVersionChanged, match="changed"):
        controller.use_result_state(record.id)


def test_imported_embedded_result_uses_recorded_host_version(tmp_path, native_embedded_potentials):
    """Do not replace historical host evidence with a new disk snapshot."""
    from ase2sprkkr import InputParameters
    from ase2sprkkr.outputs.readers.dos import DosResult
    from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles

    host, cluster = native_embedded_potentials

    params = InputParameters.for_task("DOS")
    params.CONTROL.CLUTYPE = "embedded"
    params.CONTROL.POTFIL = host.name
    params.CONTROL.POTFIL_CLU = cluster.name
    result = DosResult(params, None, tmp_path, task_name="dos")
    host_version = FileVersion.capture(host, strict=True)
    cluster_version = FileVersion.capture(cluster, strict=True)
    result.file_manifest = FileManifest(
        input_declarations=None,
        input_members=(FileEntry(host, version=host_version),
                       FileEntry(cluster, version=cluster_version)),
        outputs=OutputFiles(declarations=None, captured_at="2026-11-20T00:00:00+00:00"),
    )

    loaded = load_result(result, fallback_directory=tmp_path)
    assert loaded.potential_error is None
    assert loaded.source_dependencies == ((host, host_version),)
    assert loaded.source_dependencies[0][1] is host_version



def test_batch_result_import_reuses_versioned_potential_and_invalidates(
    tmp_path, monkeypatch,
):
    from pathlib import Path
    from ase2sprkkr.outputs.task_result import TaskResult
    from ase2sprkkr_gui.gui.application import result_loading

    pot = tmp_path / "shared.pot"
    pot.write_text("first version")
    first, second, third = [tmp_path / name for name in (
        "first.out", "second.out", "third.out",
    )]
    for output in (first, second, third):
        output.touch()

    cache = result_loading.ResultLoader()
    seen = []

    def fake_result(path, *, on_files_parsed=None):
        assert callable(on_files_parsed)
        result = TaskResult(
            None, None, str(tmp_path), output_file=path.name, task_name="DOS"
        )
        result.files.add_file("potential", pot.name)
        return result

    def fake_potential(_cls, path, *, atoms, host=None, check_file_unchanged=False):
        assert atoms is False
        seen.append(Path(path).resolve())
        return SimpleNamespace(atoms=Atoms("Fe", cell=(3, 3, 3), pbc=True))

    monkeypatch.setattr(
        result_loading.TaskResult, "_parse_file", staticmethod(fake_result)
    )
    monkeypatch.setattr(
        result_loading.Potential, "from_file", classmethod(fake_potential)
    )

    a = result_loading.load_result_file(first, cache=cache)
    b = result_loading.load_result_file(second, cache=cache)
    assert a.potential_error is None
    assert b.potential_error is None
    assert a.atoms is not None and a.atoms is b.atoms
    assert seen == [pot.resolve()]

    pot.write_text("changed version, not the same bytes")
    # A new filesystem observation scope is required after an external edit.
    cache.file_operations.invalidate()
    c = result_loading.load_result_file(third, cache=cache)
    assert c.potential_error is None
    assert c.atoms is not None and c.atoms is not b.atoms
    assert seen == [pot.resolve(), pot.resolve()]


def test_standalone_scf_import_assigns_current_potential_to_newest_output(
    tmp_path, monkeypatch,
):
    import os
    from ase2sprkkr.outputs.task_result import TaskResult

    potential = tmp_path / "Fe.pot_new"
    potential.write_text("current")
    first, second = tmp_path / "one.out", tmp_path / "two.out"
    head = (
        " * KKRSCF VERSION 9.7 *\n"
        "TASK = SCF\n"
        "pot-file: Fe.pot_new\n"
    )
    first.write_text(head)
    second.write_text(head)
    os.utime(first, ns=(1_000_000_000, 1_000_000_000))
    os.utime(second, ns=(2_000_000_000, 2_000_000_000))

    class FakeSCF(TaskResult):
        produces_potential = True

        @property
        def potential_filename(self):
            return str(potential)

    loaders = {}
    def parsed(path, *, on_files_parsed=None):
        loaders[path] = on_files_parsed.__self__
        return FakeSCF(None, None, tmp_path, output_file=path, task_name="SCF")

    def potential_from_loader(self, filename, **kwargs):
        assert self is loaders[second.resolve()]
        return SimpleNamespace(atoms=Atoms("Fe"))

    monkeypatch.setattr(result_loading_module.TaskResult, "_parse_file", staticmethod(parsed))
    monkeypatch.setattr(result_loading_module.ResultLoader, "potential", potential_from_loader)
    older, newer = load_result_file(first), load_result_file(second)
    assert older.atoms is None
    assert isinstance(older.potential_error, OSError)
    assert newer.atoms is not None and newer.potential_error is None


def test_import_rejects_structure_changed_after_worker_read(tmp_path, native_output_result):
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
    from kkrunner.files import FileVersion

    potential = tmp_path / "Fe.pot"
    potential.write_text("original")
    out = tmp_path / "Fe.out"
    out.write_text("SCF result")
    version = FileVersion.capture(potential)
    loaded = LoadedResult(
        result=native_output_result(out),
        output_path=out, potential_path=potential,
        atoms=Atoms("Fe", cell=(3, 3, 3), pbc=True),
        potential_error=None, directory=str(tmp_path),
        parsed_potential_version=version,
    )
    controller = WorkspaceController()
    potential.write_text("later version")
    adoption = controller.adopt_external_result(loaded)
    assert adoption.record is not None
    assert adoption.potential_error is not None
    assert controller.result_store.state_for_result(adoption.record) is None


def test_import_preserves_preparsed_potential_version(tmp_path, native_output_result):
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
    from kkrunner.files import FileVersion

    potential = tmp_path / "Fe.pot"
    potential.write_text("original")
    version = FileVersion.capture(potential)
    output = tmp_path / "Fe.out"
    output.touch()
    loaded = LoadedResult(
        result=native_output_result(output),
        output_path=output, potential_path=potential,
        atoms=Atoms("Fe", cell=(3, 3, 3), pbc=True),
        potential_error=None, directory=str(tmp_path),
        parsed_potential_version=version,
    )
    controller = WorkspaceController()
    adoption = controller.adopt_external_result(loaded)
    state = controller.result_store.state_for_result(adoption.record)
    assert state is not None
    assert state.potential_version is version


def test_import_uses_manifest_stdout_at_publication(tmp_path, monkeypatch):
    from ase2sprkkr.outputs import ResultLoader, TaskResult

    output = tmp_path / "Fe.out"
    output.write_text("original stdout")
    result = TaskResult(None, None, tmp_path, output_file=output, task_name="DOS")
    ResultLoader().associate_result(result)
    monkeypatch.setattr(ResultLoader, "load_file", lambda self, path: result)
    loaded = load_result_file(output)
    assert loaded.output_version is result.file_manifest.outputs.stdout.version
    output.write_text("replacement")
    controller = WorkspaceController()
    with pytest.raises(result_loading_module.OutputVersionChanged):
        controller.adopt_external_result(loaded)
    assert not controller.result_store.results


def test_reimport_same_stdout_with_overwritten_potential_keeps_new_state(tmp_path, native_output_result):
    """Unchanged stdout does not authorize reusing a stale structural record."""
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
    from kkrunner.files import FileVersion

    output = tmp_path / "Fe.out"
    output.write_text("same old stdout")
    pot = tmp_path / "Fe.pot_new"
    pot.write_text("first result")
    controller = WorkspaceController()
    result = native_output_result(output)

    host = tmp_path / "host.pot"
    host.write_text("first host")

    def adopt():
        version = FileVersion.capture(pot)
        return controller.adopt_external_result(LoadedResult(
            result=result, output_path=output, potential_path=pot,
            atoms=Atoms("Fe", cell=(3, 3, 3), pbc=True),
            potential_error=None, directory=str(tmp_path),
            parsed_potential_version=version,
            source_dependencies=((host, FileVersion.capture(host)),),
        )).record

    earlier = adopt()
    old_state = controller.result_store.state_for_result(earlier)
    pot.write_text("second result, different charge density")
    latest = adopt()
    latest_state = controller.result_store.state_for_result(latest)
    assert latest.id != earlier.id
    assert len(controller.result_store.results) == 2
    assert old_state.potential_version != latest_state.potential_version
    assert not old_state.potential_version.is_current(old_state.potential_path)
    assert latest_state.potential_version.is_current(latest_state.potential_path)
    assert adopt().id == latest.id
    host.write_text("second host")
    changed_host = adopt()
    assert changed_host.id != latest.id
    assert adopt().id == changed_host.id

    # A previous complete source identity can become current again.
    host.write_text("first host")
    assert adopt().id == latest.id
    pot.write_text("first result")
    assert adopt().id == earlier.id
    assert len(controller.result_store.results) == 3


