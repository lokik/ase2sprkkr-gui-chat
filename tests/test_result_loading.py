from __future__ import annotations

from types import SimpleNamespace
from dataclasses import replace

import pytest
from ase import Atoms
from ase2sprkkr import InputParameters, ResultLoader, TaskResult
from kkrunner.files import FileManifest

from ase2sprkkr_gui.gui.application import result_loading as result_loading_module
from ase2sprkkr_gui.gui.application.result_loading import load_result, load_result_file, PotentialVersionChanged
from kkrunner.files import FileVersion
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController


@pytest.mark.parametrize("symlink", [False, True])
def test_result_loading_resolves_relative_artifacts_from_result_directory(
    tmp_path, monkeypatch, symlink
):
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    output = run_directory / "Fe.out"
    converged = run_directory / "Fe_converged.pot"
    fallback_potential = run_directory / "Fe.pot"
    output.touch()
    fallback_potential.touch()
    if symlink:
        target = tmp_path / "actual.pot"
        target.touch()
        converged.symlink_to(target)
    else:
        converged.write_text("original potential")
    atoms = Atoms("Fe")
    potential_reads = []
    parameters = InputParameters.create("DOS")
    parameters.CONTROL.POTFIL = converged.name
    result = TaskResult(parameters, None, run_directory, output_file=output.name, task_name="DOS")
    result.files.add_file("converged", converged.name)
    result.files.add_file("potential", fallback_potential.name)
    result.__dict__["potential"] = SimpleNamespace(atoms=Atoms("Cu"))

    def read_potential(path):
        potential_reads.append(path)
        return SimpleNamespace(atoms=atoms)

    monkeypatch.setattr(result_loading_module.ResultLoader, "potential",
                        lambda self, path, **kwargs: read_potential(path))

    ResultLoader().associate_result(result)
    loaded = load_result(result, fallback_directory=tmp_path / "unused-fallback")

    assert loaded.stdout.local_path == str(output.resolve())
    assert loaded.potential_path == converged
    assert loaded.atoms is atoms
    assert loaded.parsed_potential_version is result_loading_module.manifest_file_version(
        result.file_manifest, converged,
    )
    assert loaded.potential_error is None
    assert loaded.input_parameters is parameters
    assert loaded.input_parameters_error is None
    assert potential_reads == [str(converged)]
    if not symlink:
        controller = WorkspaceController()
        adoption = controller.adopt_result(loaded)
        assert adoption.loaded is loaded
        record = adoption.record
        monkeypatch.setattr(result_loading_module, "load_potential_atoms",
                            lambda path, **kwargs: read_potential(path).atoms)
        state = controller.result_store.state_for_result(record)
        assert loaded.parsed_potential_version is state.potential_version
        approved = (converged.resolve(), state.potential_version)
        controller.use_result_state(record.id, expected_potential=approved, reusable_loaded=loaded)
        assert controller.atoms is loaded.atoms
        assert potential_reads == [str(converged)]
        controller.replace_structure(None)
        controller.use_result_state(record.id, reusable_loaded=replace(loaded, parsed_potential_version=None))
        assert potential_reads == [str(converged), converged.resolve()]
        host = tmp_path / "host.pot"
        host.write_text("original host", encoding="utf-8")
        host_version = FileVersion.capture(host)
        with_host = replace(loaded, source_dependencies=((host, host_version),))
        # A new import records both the parsed potential and the host dependency.
        new_controller = WorkspaceController()
        new_record = new_controller.adopt_result(with_host).record
        host.write_text("overwritten host with new content", encoding="utf-8")
        with pytest.raises(PotentialVersionChanged, match="changed"):
            new_controller.use_result_state(new_record.id, reusable_loaded=with_host)
        assert new_controller.atoms is None
        controller.replace_structure(None)
        converged.write_text("changed potential with different size")
        with pytest.raises(PotentialVersionChanged, match="changed"):
            controller.use_result_state(record.id, reusable_loaded=loaded)
        assert controller.atoms is None
        # The same stale parsed result cannot be published as a new reusable state.
        stale = WorkspaceController().adopt_result(loaded)
        assert stale.loaded.atoms is None and stale.loaded.potential_error is not None
        assert stale.record.output_state_id is None and stale.record.input_state_id is None
        assert len(potential_reads) == 2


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


def test_missing_referenced_potential_is_nonfatal_and_does_not_replace_workspace(
    tmp_path, monkeypatch
):
    output = tmp_path / "external.out"
    output.touch()
    missing = tmp_path / "missing.pot"
    result = TaskResult(None, None, tmp_path, output_file=output.name, task_name="SCF")
    result.produces_potential = True
    result.files.add_file("converged", missing.name)
    original_atoms = Atoms("Cu")
    controller = WorkspaceController(
        WorkspaceState(atoms=original_atoms, potential_path="Cu.pot", directory="original")
    )
    generations = lambda: (controller.structure_generation, controller.input_parameters_generation,
                           controller.directory_generation, controller.active_project_generation)
    before = generations()

    def parse(path, **kwargs):
        if str(path).endswith("broken.out"):
            raise ValueError("broken output")
        return result

    monkeypatch.setattr(result_loading_module.TaskResult, "_parse_file", staticmethod(parse))
    (tmp_path / "broken.out").touch()
    with pytest.raises(ValueError, match="broken output"):
        load_result_file(tmp_path / "broken.out")
    assert generations() == before
    assert controller.atoms is original_atoms and controller.directory == "original"
    assert controller.potential_path == "Cu.pot" and not controller.result_store.results

    adoption = controller.adopt_result(load_result_file(output))

    assert adoption.loaded.potential_path == missing.resolve()
    assert isinstance(adoption.loaded.potential_error, OSError)
    assert controller.result_store.results[0].result is result
    assert controller.atoms is original_atoms
    assert controller.potential_path == "Cu.pot"


def test_imported_native_embedded_dos_preserves_host_version(tmp_path, native_embedded_potentials):
    """The reusable imported CLUPOT must retain its specific periodic host."""
    from ase2sprkkr import InputParameters
    from ase2sprkkr.outputs.readers.dos import DosResult
    from ase2sprkkr_gui.gui.application.result_loading import PotentialVersionChanged

    host, cluster = native_embedded_potentials
    from ase2sprkkr import PeriodicPotential
    native_host = PeriodicPotential.from_file(host)
    with pytest.raises(ValueError, match="requires a host"):
        result_loading_module.load_potential_atoms(cluster)
    assert result_loading_module.load_potential_atoms(cluster, embedding_host=native_host).embedding_host is native_host

    parameters = InputParameters.for_task("DOS")
    parameters.CONTROL.CLUTYPE = "embedded"
    parameters.CONTROL.POTFIL = host.name
    parameters.CONTROL.POTFIL_CLU = cluster.name
    result = DosResult(parameters, None, tmp_path, task_name="dos")
    ResultLoader().associate_result(result)
    loaded = load_result(result, fallback_directory=tmp_path)
    assert loaded.potential_error is None
    assert loaded.atoms is not None
    host_version = result_loading_module.manifest_file_version(
        result.file_manifest, host, original_input=True,
    )
    assert host_version is not None and host_version.available
    assert loaded.source_dependencies == ((host, host_version),)
    assert loaded.source_dependencies[0][1] is host_version

    controller = WorkspaceController(WorkspaceState())
    record = controller.adopt_result(loaded).record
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

    scf_path = tmp_path / "Fe_SCF.out"
    scf_path.touch()
    scf = TaskResult(None, None, tmp_path, output_file=scf_path, task_name="SCF")
    scf.produces_potential = True
    scf.files.add_file("converged", pot)
    cache.associate_result(scf)
    companions = []
    def companion(self, result):
        assert self is cache
        companions.append(result)
        return scf
    monkeypatch.setattr(result_loading.ResultLoader, "companion_scf", companion)
    companion_loaded = result_loading.load_companion_scf_result(a, cache=cache)
    assert companion_loaded.stdout.local_path == str(scf_path.resolve())
    assert companion_loaded.atoms is a.atoms
    assert companions == [a.result]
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


def test_history_publication_uses_recorded_membership_and_rejects_stale_stdout(tmp_path, monkeypatch):
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
    from ase2sprkkr_gui.gui.application.result_store import ResultStore

    output = tmp_path / "Fe.out"
    output.write_text("original stdout")
    result = TaskResult(None, None, tmp_path, output_file="metadata.out", task_name="DOS")
    with pytest.raises(ValueError, match="captured file manifest"):
        load_result(result, fallback_directory=tmp_path)
    store = ResultStore()
    kwargs = dict(input_state_id=None, input_parameters=None, directory=str(tmp_path))
    with pytest.raises(ValueError, match="assembled before publication"):
        store.add_result(LoadedResult(result), **kwargs)
    assert not store.results

    result.file_manifest = FileManifest()
    assert load_result(result, fallback_directory=tmp_path).stdout is None
    from kkrunner.files.availability import capture_local_manifest
    result.file_manifest = capture_local_manifest(FileManifest.from_declarations(output_file=output))
    captured = result.file_manifest
    loaded = load_result(result, fallback_directory=tmp_path)
    assert loaded.stdout is captured.outputs.stdout
    record = WorkspaceController().adopt_result(loaded).record
    assert record.output_path == output and record.directory == str(tmp_path)
    monkeypatch.setattr(ResultLoader, "load_file", lambda self, path: result)
    loaded = load_result_file(output)
    output.write_text("replacement")
    # Workspace adoption checks the captured source; the underlying store
    # publishes supplied evidence without observing files again.
    controller = WorkspaceController()
    with pytest.raises(result_loading_module.OutputVersionChanged):
        controller.adopt_result(loaded)
    assert not controller.result_store.results
    record = store.add_result(loaded, **kwargs)
    assert record.files is captured and record.output_path == output
    assert record.output_version is captured.outputs.stdout.version
    assert not record.output_version.is_current(output)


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
        return controller.adopt_result(LoadedResult(
            result=result, potential_path=pot,
            atoms=Atoms("Fe", cell=(3, 3, 3), pbc=True),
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

    missing = controller.adopt_result(LoadedResult(result, None, None, ValueError("no structure"))).record
    assert missing.id not in {earlier.id, latest.id, changed_host.id}
    assert controller.result_store.state_for_result(missing) is None
    assert controller.result_store.state_for_result(earlier) is old_state
    output.write_text("different second calculation")
    result = native_output_result(output)
    changed_output = adopt()
    assert changed_output.output_state_id is not None
    assert controller.result_store.results == (changed_output, missing, changed_host, latest, earlier)
