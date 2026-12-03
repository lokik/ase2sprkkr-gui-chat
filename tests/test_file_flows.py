from __future__ import annotations

import pytest
from ase import Atoms
from ase2sprkkr import TaskResult

from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import DocumentChange, WorkspaceController
from ase2sprkkr_gui.gui.flows import files as file_flows
from ase2sprkkr_gui.gui.flows import structures as structure_flows


@pytest.mark.parametrize("suffix", [".pot", ".pot_new"])
def test_structure_flow_loads_potential_and_document_metadata(tmp_path, monkeypatch, suffix, native_embedded_potentials):
    host, _ = native_embedded_potentials
    path = tmp_path / f"Fe{suffix}"
    path.write_bytes(host.read_bytes())
    native_read = file_flows.Potential.from_file
    reads = []
    monkeypatch.setattr(file_flows.Potential, "from_file",
                        lambda value: reads.append(value) or native_read(value))
    parameters = object()
    controller = WorkspaceController(WorkspaceState(input_parameters=parameters))
    history = RecentFiles(tmp_path / "recent.json")

    assert file_flows.load_structure(controller, history, path, None)
    assert reads == [path.resolve()]
    assert controller.atoms is not None
    state = controller.result_store.state(controller.state_id)
    assert state.potential_version.is_current(path)
    assert state.structure_snapshot is None
    assert controller.directory == str(tmp_path.resolve())
    assert controller.potential_path == str(path.resolve())
    assert not controller.has_unsaved_structure
    assert controller.input_parameters is parameters
    assert history.paths("structure") == (str(path),)


def test_loading_nonpotential_structure_replaces_old_source_and_is_clean_until_edited(tmp_path, monkeypatch):
    from ase2sprkkr_gui.gui.flows import structure_candidates

    atoms = Atoms("Cu", cell=(2.8, 2.8, 2.8), pbc=True)
    path = tmp_path / "Cu.xyz"
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Fe"), potential_path="Fe.pot"))
    history = RecentFiles(tmp_path / "recent.json")
    events = []
    monkeypatch.setattr(file_flows, "ase_read", lambda _path: atoms)
    controller.structureChanged.connect(lambda _atoms: events.append("structure"))
    history.changed.connect(lambda: events.append("actions"))

    def modal(_parent, operation, *, on_success, **_kwargs):
        prepared = on_success(operation())
        events.append("working closed")
        return prepared

    monkeypatch.setattr(structure_candidates, "run_modal_task", modal)
    assert file_flows.load_structure(controller, history, path, object())
    assert events == ["structure", "actions", "working closed"]
    assert controller.atoms is atoms and controller.potential_path is None
    assert not controller.has_unsaved_structure
    controller.apply_structure_edit(lambda original: original.repeat((2, 1, 1)),
                                    expected_structure_generation=controller.structure_generation)
    assert controller.has_unsaved_structure


def test_input_flow_keeps_independent_structure_change(tmp_path, monkeypatch):
    path = tmp_path / "Fe.inp"
    original_parameters = object()
    parsed_parameters = object()
    replacement_atoms = Atoms("Cu")
    controller = WorkspaceController(
        WorkspaceState(
            atoms=Atoms("Fe"),
            input_parameters=original_parameters,
            directory="original",
        )
    )
    history = RecentFiles(tmp_path / "recent.json")
    events = []
    controller.inputParametersChanged.connect(lambda _params: events.append("parameters"))
    history.changed.connect(lambda: events.append("actions"))

    def modal(_parent, operation, *, on_success, **_kwargs):
        prepared = on_success(operation())
        events.append("working closed")
        return prepared

    monkeypatch.setattr(file_flows, "run_modal_task", modal)

    def parse(_path):
        controller.replace_structure(replacement_atoms)
        return parsed_parameters

    monkeypatch.setattr(file_flows.InputParameters, "from_file", staticmethod(parse))
    monkeypatch.setattr(
        file_flows,
        "document_change_applied",
        lambda _parent, change: change is DocumentChange.APPLIED,
    )

    assert file_flows.load_input_parameters(controller, history, path, object())
    assert controller.atoms is replacement_atoms
    assert controller.input_parameters is parsed_parameters
    assert controller.directory == str(tmp_path.resolve())
    assert history.paths("input") == (str(path),)
    assert events == ["parameters", "actions", "working closed"]



def test_file_chooser_and_recent_use_same_structure_loader(tmp_path, monkeypatch):
    path = tmp_path / "Fe.cif"
    path.touch()
    controller = WorkspaceController()
    history = RecentFiles(tmp_path / "recent.json")
    calls = []

    monkeypatch.setattr(file_flows, "load_structure", lambda *args: calls.append(args) or True)
    monkeypatch.setattr(
        file_flows.QFileDialog,
        "getOpenFileName",
        lambda *_args: (str(path), ""),
    )

    assert file_flows.choose_and_load_structure(controller, history, object())
    assert file_flows.open_recent(controller, history, "structure", path, object())
    assert len(calls) == 2


def test_loading_unknown_structure_from_file_warns_but_keeps_it(tmp_path, monkeypatch):
    atoms = Atoms("Fe", cell=(2.8, 2.8, 8.0), pbc=(True, True, False))
    controller = WorkspaceController()
    history = RecentFiles(tmp_path / "recent.json")
    monkeypatch.setattr(file_flows, "ase_read", lambda _source: atoms)
    warnings = []
    monkeypatch.setattr(
        structure_flows.QMessageBox,
        "warning",
        lambda _parent, title, message: warnings.append((title, message)),
    )

    assert file_flows.load_structure(controller, history, tmp_path / "layer.xyz", object())
    assert [title for title, _message in warnings] == ["Unknown Structure Type"]


def test_host_load_rejects_cancel_and_cluster_then_replaces_structure(
    tmp_path, monkeypatch, native_embedded_potentials,
):
    cluster = Atoms("Fe", pbc=False)
    cluster.embedding_host = object()
    controller = WorkspaceController(WorkspaceState(atoms=cluster))
    history = RecentFiles(tmp_path / "recent.json")
    generation = controller.structure_generation
    monkeypatch.setattr(
        file_flows.QFileDialog, "getOpenFileName",
        lambda *_args: ("", ""),
    )
    assert not file_flows.load_host_potential(controller, history, object())
    host_file, cluster_file = native_embedded_potentials
    monkeypatch.setattr(
        file_flows.QFileDialog, "getOpenFileName",
        lambda *_args: (str(cluster_file), ""),
    )
    warning = []
    monkeypatch.setattr(
        file_flows.QMessageBox, "warning",
        lambda _parent, title, message: warning.append((title, message)),
    )
    assert not file_flows.load_host_potential(controller, history, object())
    assert warning and warning[0][0] == "Not a Host Potential"
    assert controller.atoms is cluster
    assert controller.structure_generation == generation
    old_structure_id = controller.structure_id
    monkeypatch.setattr(
        file_flows.QFileDialog, "getOpenFileName",
        lambda *_args: (str(host_file), ""),
    )
    assert file_flows.load_host_potential(controller, history, None)
    assert controller.atoms is not cluster
    assert controller.structure_kind() == "3d"
    assert getattr(controller.atoms, "embedding_host", None) is None
    assert controller.structure_id != old_structure_id
    assert controller.potential_path == str(host_file.resolve())
    assert not controller.has_unsaved_structure
    assert history.paths("structure") == (str(host_file.resolve()),)


e"))
    history.changed.connect(lambda: events.append("actions"))

    def modal(_parent, operation, *, on_success, **_kwargs):
        prepared = on_success(operation())
        events.append("working closed")
        return prepared

    monkeypatch.setattr(structure_candidates, "run_modal_task", modal)
    assert file_flows.load_structure(controller, history, path, object())
    assert events == ["structure", "actions", "working closed"]
    assert controller.atoms is atoms and controller.potential_path is None
    assert not controller.has_unsaved_structure
    controller.apply_structure_edit(lambda original: original.repeat((2, 1, 1)),
                                    expected_structure_generation=controller.structure_generation)
    assert controller.has_unsaved_structure


def test_input_flow_keeps_independent_structure_change(tmp_path, monkeypatch):
    path = tmp_path / "Fe.inp"
    original_parameters = object()
    parsed_parameters = object()
    replacement_atoms = Atoms("Cu")
    controller = WorkspaceController(
        WorkspaceState(
            atoms=Atoms("Fe"),
            input_parameters=original_parameters,
            directory="original",
        )
    )
    history = RecentFiles(tmp_path / "recent.json")
    events = []
    controller.inputParametersChanged.connect(lambda _params: events.append("parameters"))
    history.changed.connect(lambda: events.append("actions"))

    def modal(_parent, operation, *, on_success, **_kwargs):
        prepared = on_success(operation())
        events.append("working closed")
        return prepared

    monkeypatch.setattr(file_flows, "run_modal_task", modal)

    def parse(_path):
        controller.replace_structure(replacement_atoms)
        return parsed_parameters

    monkeypatch.setattr(file_flows.InputParameters, "from_file", staticmethod(parse))
    monkeypatch.setattr(
        file_flows,
        "document_change_applied",
        lambda _parent, change: change is DocumentChange.APPLIED,
    )

    assert file_flows.load_input_parameters(controller, history, path, object())
    assert controller.atoms is replacement_atoms
    assert controller.input_parameters is parsed_parameters
    assert controller.directory == str(tmp_path.resolve())
    assert history.paths("input") == (str(path),)
    assert events == ["parameters", "actions", "working closed"]



def test_file_chooser_and_recent_use_same_structure_loader(tmp_path, monkeypatch):
    path = tmp_path / "Fe.cif"
    path.touch()
    controller = WorkspaceController()
    history = RecentFiles(tmp_path / "recent.json")
    calls = []

    monkeypatch.setattr(file_flows, "load_structure", lambda *args: calls.append(args) or True)
    monkeypatch.setattr(
        file_flows.QFileDialog,
        "getOpenFileName",
        lambda *_args: (str(path), ""),
    )

    assert file_flows.choose_and_load_structure(controller, history, object())
    assert file_flows.open_recent(controller, history, "structure", path, object())
    assert len(calls) == 2


def test_loading_unknown_structure_from_file_warns_but_keeps_it(tmp_path, monkeypatch):
    atoms = Atoms("Fe", cell=(2.8, 2.8, 8.0), pbc=(True, True, False))
    controller = WorkspaceController()
    history = RecentFiles(tmp_path / "recent.json")
    monkeypatch.setattr(file_flows, "ase_read", lambda _source: atoms)
    warnings = []
    monkeypatch.setattr(
        structure_flows.QMessageBox,
        "warning",
        lambda _parent, title, message: warnings.append((title, message)),
    )

    assert file_flows.load_structure(controller, history, tmp_path / "layer.xyz", object())
    assert [title for title, _message in warnings] == ["Unknown Structure Type"]


def test_loading_host_as_structure_replaces_an_existing_cluster(tmp_path, monkeypatch, native_embedded_potentials):
    """Opening a periodic host must never silently attach it to the old cluster."""
    cluster = Atoms("Fe", positions=[[0, 0, 0]], pbc=False)
    cluster.embedding_host = object()
    controller = WorkspaceController(WorkspaceState(atoms=cluster))
    old_structure_id = controller.structure_id
    host_file, _ = native_embedded_potentials
    history = RecentFiles(tmp_path / "recent.json")
    monkeypatch.setattr(
        file_flows.QFileDialog, "getOpenFileName",
        lambda *_args: (str(host_file), ""),
    )
    assert file_flows.load_host_potential(controller, history, None)
    assert controller.atoms is not cluster
    assert controller.structure_kind() == "3d"
    assert getattr(controller.atoms, "embedding_host", None) is None
    assert controller.structure_id != old_structure_id
    assert controller.potential_path == str(host_file.resolve())
    assert not controller.has_unsaved_structure
    assert history.paths("structure") == (str(host_file.resolve()),)


def test_host_load_cancel_or_cluster_file_preserves_current_cluster(
    tmp_path, monkeypatch, native_embedded_potentials,
):
    cluster = Atoms("Fe", pbc=False)
    cluster.embedding_host = object()
    controller = WorkspaceController(WorkspaceState(atoms=cluster))
    history = RecentFiles(tmp_path / "recent.json")
    generation = controller.structure_generation
    monkeypatch.setattr(
        file_flows.QFileDialog, "getOpenFileName",
        lambda *_args: ("", ""),
    )
    assert not file_flows.load_host_potential(controller, history, object())
    _, cluster_file = native_embedded_potentials
    monkeypatch.setattr(
        file_flows.QFileDialog, "getOpenFileName",
        lambda *_args: (str(cluster_file), ""),
    )
    warning = []
    monkeypatch.setattr(
        file_flows.QMessageBox, "warning",
        lambda _parent, title, message: warning.append((title, message)),
    )
    assert not file_flows.load_host_potential(controller, history, object())
    assert warning and warning[0][0] == "Not a Host Potential"
    assert controller.atoms is cluster
    assert controller.structure_generation == generation


@pytest.mark.parametrize("readable", [True, False])


@pytest.mark.parametrize("readable", [True, False])
def test_load_output_remembers_only_reusable_potential_without_activating_it(
    tmp_path, monkeypatch, native_output_result, readable,
):
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult

    output = tmp_path / "SCF.out"
    potential = tmp_path / "SCF.pot_new"
    output.write_text("output")
    if readable:
        potential.write_text("potential")
    loaded = LoadedResult(
        result=native_output_result(output), potential_path=potential,
        atoms=Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True) if readable else None,
        potential_error=None if readable else ValueError("invalid potential"),
        input_parameters=None,
    )
    monkeypatch.setattr(file_flows, "load_result_file", lambda *_args, **_kwargs: loaded)
    warnings, changed = [], []
    monkeypatch.setattr(file_flows.QMessageBox, "warning",
                        lambda _parent, _title, message: warnings.append(message))
    original = Atoms("Cu", cell=(3, 3, 3), pbc=True)
    controller = WorkspaceController(WorkspaceState(atoms=original))
    history = RecentFiles(tmp_path / "recent.json")
    history.changed.connect(lambda: changed.append(True))
    assert file_flows.load_output(controller, history, output, None)
    assert history.paths("output") == (str(output.resolve()),)
    assert history.paths("structure") == ((str(potential.resolve()),) if readable else ())
    assert history.last_kind == "output" and len(changed) == 1
    assert len(warnings) == (0 if readable else 1)
    assert controller.atoms is original and controller.potential_path is None


@pytest.mark.parametrize("from_recent", [False, True])
def test_batch_import_keeps_successes_and_selects_last_adopted_result(
    tmp_path, monkeypatch, native_output_result, from_recent,
):
    from ase2sprkkr_gui.gui.application.result_loading import LoadedResult

    paths = [tmp_path / f"{name}.out" for name in ("a", "b", "c", "d")]
    potential = tmp_path / "a.pot_new"
    missing = tmp_path / "b.clu"
    for path in (*paths, potential, tmp_path / "ignored.log"):
        path.touch()
    history = RecentFiles(tmp_path / "recent.json")
    if from_recent:
        history.remember_many(("output", path) for path in paths)
        history.remember("structure", tmp_path / "previous.cif")
    original = history.read_snapshot()
    parsed, caches, warnings, changed, selections = [], [], [], [], []
    controller = WorkspaceController(WorkspaceState(atoms=Atoms("Cu"), directory=str(tmp_path / "workspace")))
    before = controller.structure_generation, controller.directory_generation

    def load(path, *, cache):
        parsed.append(path)
        caches.append(cache)
        if path == paths[2]:
            raise ValueError("invalid output")
        good = path == paths[0]
        return LoadedResult(
            result=native_output_result(path),
            potential_path=potential if good else missing,
            atoms=Atoms("Fe") if good else None,
            potential_error=None if good else FileNotFoundError(missing),
        )

    def modal(_parent, operation, *, on_success, **kwargs):
        loaded = operation()
        paths[3].write_text("changed after reading")
        return on_success(loaded)

    monkeypatch.setattr(file_flows, "load_result_file", load)
    monkeypatch.setattr(file_flows, "run_modal_task", modal)
    monkeypatch.setattr(file_flows.QMessageBox, "warning",
                        lambda _parent, _title, detail: warnings.append(detail))
    history.changed.connect(lambda: changed.append(True))
    controller.resultViewChanged.connect(selections.append)
    if from_recent:
        imported = file_flows.load_all_recent_outputs(controller, history, None)
        assert history.paths("output") == original.output
        assert history.last_kind == original.last_kind
    else:
        imported = file_flows.load_output_directory(controller, history, tmp_path, None)
        assert history.paths("output") == tuple(map(str, reversed(paths[:2])))
        assert history.last_kind == "output"
    assert imported == tuple(paths[:2])
    assert (controller.structure_generation, controller.directory_generation) == before
    assert parsed == paths and all(cache is caches[0] for cache in caches)
    assert history.paths("structure")[0] == str(potential)
    assert str(missing) not in history.paths("structure")
    assert len(changed) == 1
    newer, older = controller.result_store.results
    assert controller.result_store.state_for_result(newer) is None
    assert controller.result_store.state_for_result(older) is not None
    assert selections == [newer.id]
    warning, = warnings
    assert "Skipped 2 file(s)" in warning and "c.out" in warning and "d.out" in warning
    assert "Results without a reusable structure" in warning and "b.out" in warning
