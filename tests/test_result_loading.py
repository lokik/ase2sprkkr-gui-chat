from __future__ import annotations

from types import SimpleNamespace

import pytest
from ase import Atoms
from ase2sprkkr import InputParameters, TaskResult

from ase2sprkkr_gui.gui.application import result_loading as result_loading_module
from ase2sprkkr_gui.gui.application.result_loading import load_result, load_result_file
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController


def test_native_dos_result_selects_control_potfil_clu(tmp_path, monkeypatch):
    """The real DOS result resolves its CLUPOT despite a host FILES entry."""
    from ase2sprkkr import InputParameters
    from ase2sprkkr.outputs.readers.dos import DosResult

    parameters = InputParameters.create("DOS")
    parameters.CONTROL.CLUTYPE = "embedded"
    parameters.CONTROL.POTFIL = "host.pot"
    parameters.CONTROL.POTFIL_CLU = "cluster.clu"
    # The native result requires a concrete host file for provenance,
    # even when this test stubs out potential parsing itself.
    (tmp_path / "host.pot").write_text("host placeholder")
    (tmp_path / "cluster.clu").write_text("cluster placeholder")
    result = DosResult(parameters, None, tmp_path, task_name="dos")
    result.files.add_file("potential", "host.pot")
    parsed_atoms = Atoms("Fe")
    monkeypatch.setattr(
        result_loading_module.ResultLoader, "potential",
        lambda self, path, **kwargs: SimpleNamespace(atoms=parsed_atoms),
    )

    loaded = load_result(result, fallback_directory=tmp_path)

    assert result.is_embedded
    assert loaded.potential_path == (tmp_path / "cluster.clu").resolve()
    assert loaded.atoms is parsed_atoms


def test_embedded_dos_does_not_use_host_when_cluster_reference_is_missing(tmp_path):
    host = tmp_path / "host.pot"
    host.touch()
    parameters = InputParameters.create("DOS")
    parameters.CONTROL.POTFIL = host.name
    parameters.CONTROL.CLUTYPE = "embedded"
    result = TaskResult(parameters, None, tmp_path, task_name="DOS")
    result.files.add_file("potential", host.name)

    loaded = load_result(result, fallback_directory=tmp_path)

    assert loaded.potential_path is None
    assert loaded.atoms is None


def test_imported_embedded_dos_restores_cluster_and_offers_edit_not_build(
    tmp_path, monkeypatch,
):
    """Imported DOS history reopens the original cluster, never its periodic host."""
    from ase.build import bulk
    from ase2sprkkr import SPRKKRAtoms
    from ase2sprkkr_gui.ase.embedding import EmbeddingDraft
    from ase2sprkkr_gui.gui.application import historical_state
    from ase2sprkkr_gui.gui.workflow.model import BuildEmbedding, WorkflowSection
    from ase2sprkkr_gui.gui.workflow.planner import WorkflowPlanner

    host_potential = SPRKKRAtoms.promote_ase_atoms(
        bulk("Fe", "bcc", a=2.87, cubic=True)
    ).potential
    host_potential.SCF_INFO.SCFSTATUS = "CONVERGED"
    draft = EmbeddingDraft(host_potential)
    draft.include([draft.center])
    embedded_atoms = draft.to_atoms()

    host_file = tmp_path / "host.pot"
    cluster_file = tmp_path / "cluster.clu"
    host_file.touch()
    cluster_file.touch()
    parameters = InputParameters.create("DOS")
    parameters.CONTROL.CLUTYPE = "embedded"
    parameters.CONTROL.POTFIL = host_file.name
    parameters.CONTROL.POTFIL_CLU = cluster_file.name
    result = TaskResult(parameters, None, tmp_path, task_name="DOS")
    result.files.add_file("potential", host_file.name)
    monkeypatch.setattr(result_loading_module.ResultLoader, "potential",
                        lambda self, path, **kwargs: SimpleNamespace(atoms=embedded_atoms))

    loaded = load_result(result, fallback_directory=tmp_path)
    controller = WorkspaceController(WorkspaceState())
    record = controller.adopt_external_result(loaded).record
    assert record is not None
    state = controller.result_store.state_for_result(record)
    assert state is not None
    assert state.potential_path == str(cluster_file.resolve())

    def read_state(path, version, *, embedding_host):
        assert Path(path) == cluster_file.resolve()
        assert embedding_host is host_potential
        return embedded_atoms

    monkeypatch.setattr(historical_state, "load_potential_version", read_state)
    controller.use_result_state(record.id)

    assert controller.structure_kind() == "0d"
    assert controller.atoms.embedding_host is host_potential
    actions = WorkflowPlanner().for_workspace(controller).group(WorkflowSection.CREATE)
    assert actions is not None
    assert next(
        action.title for action in actions.actions
        if action.command == BuildEmbedding()
    ) == "Edit Embedded Cluster"


def test_scf_output_without_converged_registration_overrides_input(tmp_path, monkeypatch):
    from ase2sprkkr.outputs.readers.scf import ScfResult

    start = tmp_path / "Fe.pot"
    produced = tmp_path / "Fe.pot_new"
    start.touch()
    produced.touch()
    output_atoms = Atoms("Fe")
    parameters = InputParameters.create("SCF")
    parameters.CONTROL.POTFIL = start.name
    result = ScfResult(parameters, None, tmp_path)
    result.files.add_file("potential", start.name)
    result.return_code = 0
    result.iterations = [{"converged": lambda: False}]

    def read(path):
        assert path == str(produced.resolve())
        return SimpleNamespace(atoms=output_atoms)

    monkeypatch.setattr(result_loading_module.ResultLoader, "potential",
                        lambda self, path, **kwargs: read(path))
    loaded = load_result(result, fallback_directory=tmp_path)

    assert loaded.potential_path == produced.resolve()
    assert loaded.atoms is output_atoms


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

    loaded = load_result(result, fallback_directory=tmp_path / "unused-fallback")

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

    loaded = load_result(Result(None, None, tmp_path, task_name="DOS"), fallback_directory=tmp_path)

    assert loaded.input_parameters is None
    assert loaded.input_parameters_error is error


@pytest.mark.parametrize(
    ("files", "potential_filename", "expected_name"),
    [
        ({"potential": "registered.pot"}, "filename.pot", "filename.pot"),
        ({}, "filename.pot", "filename.pot"),
    ],
)
def test_result_loading_uses_native_potential_path(
    tmp_path, monkeypatch, files, potential_filename, expected_name
):
    potential = tmp_path / expected_name
    potential.touch()
    atoms = Atoms("Fe")
    parameters = InputParameters.create("DOS")
    parameters.CONTROL.POTFIL = potential_filename
    result = TaskResult(parameters, None, tmp_path, task_name="DOS")
    for key, path in files.items():
        result.files.add_file(key, path)

    monkeypatch.setattr(result_loading_module.ResultLoader, "potential",
                        lambda self, path, **kwargs: SimpleNamespace(atoms=atoms))

    loaded = load_result(result, fallback_directory=tmp_path)

    assert loaded.potential_path == potential.resolve()
    assert loaded.atoms is atoms
    assert loaded.potential_error is None


def test_result_loading_uses_output_file_before_explicit_output_fallback(tmp_path):
    result = TaskResult(None, None, tmp_path, output_file="metadata.out", task_name="DOS")

    loaded = load_result(
        result,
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

    loaded = load_result(result, fallback_directory=None)

    assert loaded.potential_path == potential_directory.resolve()
    assert loaded.atoms is None
    assert isinstance(loaded.potential_error, OSError)


def test_missing_output_path_is_advisory_provenance(tmp_path):
    missing_output = tmp_path / "missing.out"
    result = TaskResult(None, None, tmp_path, output_file=missing_output.name, task_name="DOS")

    loaded = load_result(result, fallback_directory=tmp_path)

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
    from ase2sprkkr_gui.gui.application.historical_state import _restore_state_atoms
    from ase2sprkkr_gui.gui.application.result_loading import PotentialVersionChanged

    host, cluster = native_embedded_potentials

    parameters = InputParameters.for_task("DOS")
    parameters.CONTROL.CLUTYPE = "embedded"
    parameters.CONTROL.POTFIL = host.name
    parameters.CONTROL.POTFIL_CLU = cluster.name
    result = DosResult(parameters, None, tmp_path, task_name="dos")
    loaded = load_result(result, fallback_directory=tmp_path)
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
    assert state.potential_path == str(cluster)

    host.write_text("changed host potential")
    with pytest.raises(PotentialVersionChanged, match="changed"):
        _restore_state_atoms(state)


def test_imported_embedded_result_rejects_host_changed_during_loading(tmp_path, native_embedded_potentials, monkeypatch):
    """Do not attach a host version captured after the native potential was read."""
    from ase2sprkkr import InputParameters
    from ase2sprkkr.outputs.readers.dos import DosResult

    host, cluster = native_embedded_potentials

    parameters = InputParameters.for_task("DOS")
    parameters.CONTROL.CLUTYPE = "embedded"
    parameters.CONTROL.POTFIL = host.name
    parameters.CONTROL.POTFIL_CLU = cluster.name
    result = DosResult(parameters, None, tmp_path, task_name="dos")

    class ChangingPotential:
        @property
        def atoms(self):
            host.write_text("changed during import")
            return Atoms("Fe")

    monkeypatch.setattr(result_loading_module.ResultLoader, "potential",
                        lambda self, path, **kwargs: ChangingPotential())
    loaded = load_result(result, fallback_directory=tmp_path)
    assert loaded.atoms is None
    assert loaded.source_dependencies == ()
    assert "changed while" in str(loaded.potential_error)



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
    host_version = FileVersion.capture(host, require_digest=True)
    cluster_version = FileVersion.capture(cluster, require_digest=True)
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



def test_result_rejects_primary_potential_rewritten_during_loading(tmp_path, monkeypatch):
    """A parsed structure must never outlive the file version it came from."""
    from ase2sprkkr.outputs.task_result import TaskResult

    potential = tmp_path / "input.pot"
    potential.write_text("before", encoding="utf-8")
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    result.files.add_file("potential", potential)

    def changed_atoms(*, loader=None):
        potential.write_text("after modification", encoding="utf-8")
        return Atoms("Fe")

    monkeypatch.setattr(result, "get_atoms", changed_atoms)
    loaded = load_result(result, fallback_directory=tmp_path)

    assert loaded.atoms is None
    assert isinstance(
        loaded.potential_error, result_loading_module.PotentialVersionChanged
    )
    assert loaded.parsed_potential_version is None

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


def test_batch_embedded_cache_parses_host_and_clupot_once_without_atoms(
    tmp_path, native_embedded_potentials, monkeypatch,
):
    """Native file parsing and cluster-geometry construction have one batch owner."""
    from ase2sprkkr import InputParameters
    from ase2sprkkr.outputs.readers.dos import DosResult
    from ase2sprkkr.outputs import ResultLoader

    host, cluster = native_embedded_potentials
    params = InputParameters.for_task("DOS")
    params.CONTROL.CLUTYPE = "embedded"
    params.CONTROL.POTFIL = host.name
    params.CONTROL.POTFIL_CLU = cluster.name

    native_from_file = result_loading_module.Potential.from_file
    parsed = []

    def track(_cls, path, *args, **kwargs):
        parsed.append((str(path), kwargs.get("atoms")))
        assert kwargs["atoms"] is False
        return native_from_file(path, *args, **kwargs)

    monkeypatch.setattr(
        result_loading_module.Potential, "from_file", classmethod(track),
    )

    cache = ResultLoader()

    def read():
        result = DosResult(params, None, tmp_path, task_name="dos")
        return load_result(result, fallback_directory=tmp_path, import_cache=cache)

    first, second = read(), read()
    assert first.potential_error is None
    assert second.potential_error is None
    assert first.atoms is second.atoms
    assert len(parsed) == 2  # host and CLUPOT, each parsed without Atoms
    assert set(path for path, _ in parsed) == {str(host), str(cluster)}

    # A new observation scope is explicit; the earlier parsed result stays
    # unchanged even if the original host is replaced.
    host.write_bytes(host.read_bytes() + b"\n")
    cache.file_operations.invalidate()
    third = read()
    assert third.potential_error is None
    assert third.atoms is not second.atoms
    assert len(parsed) == 4


def test_embedded_scf_convergence_does_not_change_shared_clupot(
    tmp_path, native_embedded_potentials,
):
    from shutil import copyfile
    from pathlib import Path

    from ase2sprkkr import InputParameters
    from ase2sprkkr.outputs.readers.dos import DosResult
    from ase2sprkkr.outputs.readers.scf import ScfResult
    from ase2sprkkr.outputs import ResultLoader
    import ase2sprkkr

    host, cluster = native_embedded_potentials
    produced = tmp_path / (cluster.name + "_new")
    examples = Path(ase2sprkkr.__file__).parent / "potentials" / "examples"
    copyfile(examples / "Fe3CoFe3.clu.iterating.pot", produced)

    params = InputParameters.for_task("DOS")
    params.CONTROL.CLUTYPE = "embedded"
    params.CONTROL.POTFIL = host.name
    params.CONTROL.POTFIL_CLU = produced.name
    cache = ResultLoader()
    dos_result = DosResult(params, None, tmp_path, task_name="dos")
    dos = load_result(dos_result, fallback_directory=tmp_path, import_cache=cache)
    assert dos.potential_error is None
    assert dos.atoms.potential.SCF_INFO.SCFSTATUS() == "ITERATING"

    scf_parameters = InputParameters.for_task("SCF")
    scf_parameters.CONTROL.CLUTYPE = "embedded"
    scf_parameters.CONTROL.POTFIL = host.name
    scf_parameters.CONTROL.POTFIL_CLU = cluster.name
    scf_result = ScfResult(scf_parameters, None, tmp_path)
    scf_result.return_code = 0
    scf_result.iterations = [{"converged": lambda: True}]
    scf = load_result(scf_result, fallback_directory=tmp_path, import_cache=cache)

    assert scf.potential_error is None
    assert scf.atoms is not dos.atoms
    assert scf.atoms.potential.SCF_INFO.SCFSTATUS() == "CONVERGED"
    assert scf.atoms.info["sprkkr_embedding_scf_status"] == "CONVERGED"
    assert dos.atoms.potential.SCF_INFO.SCFSTATUS() == "ITERATING"
    assert cache.potential(produced, host=host).atoms is dos.atoms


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

    def parsed(path, *, on_files_parsed=None):
        return FakeSCF(None, None, tmp_path, output_file=path, task_name="SCF")

    monkeypatch.setattr(result_loading_module.TaskResult, "_parse_file", staticmethod(parsed))
    monkeypatch.setattr(
        result_loading_module.ResultLoader, "potential",
        lambda self, filename, **kwargs: SimpleNamespace(atoms=Atoms("Fe")),
    )
    older, newer = load_result_file(first), load_result_file(second)
    assert older.atoms is None
    assert isinstance(older.potential_error, OSError)
    assert newer.atoms is not None and newer.potential_error is None


def test_import_rejects_structure_changed_after_worker_read(tmp_path):
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
    from kkrunner.files import FileVersion

    potential = tmp_path / "Fe.pot"
    potential.write_text("original")
    out = tmp_path / "Fe.out"
    out.write_text("SCF result")
    version = FileVersion.capture(potential)
    loaded = LoadedResult(
        result=SimpleNamespace(
            task_name="scf", produces_potential=True, output_values={},
        ),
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


def test_import_preserves_preparsed_potential_version(tmp_path):
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
    from kkrunner.files import FileVersion

    potential = tmp_path / "Fe.pot"
    potential.write_text("original")
    version = FileVersion.capture(potential)
    loaded = LoadedResult(
        result=SimpleNamespace(
            task_name="scf", produces_potential=True, output_values={},
        ),
        output_path=tmp_path / "Fe.out", potential_path=potential,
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


def test_reimport_same_stdout_with_overwritten_potential_keeps_new_state(tmp_path):
    """Unchanged stdout does not authorize reusing a stale structural record."""
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
    from kkrunner.files import FileVersion

    output = tmp_path / "Fe.out"
    output.write_text("same old stdout")
    pot = tmp_path / "Fe.pot_new"
    pot.write_text("first result")
    controller = WorkspaceController()
    result = SimpleNamespace(
        task_name="scf", produces_potential=True, output_values={},
    )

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


