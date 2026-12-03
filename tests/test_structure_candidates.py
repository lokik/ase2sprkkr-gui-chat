from __future__ import annotations

from types import SimpleNamespace

from ase import Atoms
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr.sprkkr import build as backend_build
import pytest

from ase2sprkkr_gui.gui.dialogs.structures import build_2d as build_2d_dialog
from ase2sprkkr_gui.gui.flows import structure_candidates as candidate_flows
from ase2sprkkr_gui.gui.flows.structure_candidates import StructureCandidate


def test_build_2d_replacement_uses_shared_structure_source(monkeypatch, tmp_path):
    loaded = Atoms("Fe")
    path = tmp_path / "replacement.cif"
    workspace = WorkspaceState(atoms=Atoms("Cu"), potential_path="Cu.pot")
    before = workspace.structure.value, workspace.structure.generation
    recent_files = object()
    assigned = []
    calls = []
    dialog = SimpleNamespace(
        _recent_files=recent_files,
        _set_right_atoms=assigned.append,
    )

    def select(*args, **kwargs):
        calls.append((args, kwargs))
        candidate = candidate_flows.load_structure_candidate(
            path, None, reader=lambda value: loaded if value == path.resolve() else None,
        )
        assert candidate == StructureCandidate(loaded, path.resolve())
        return candidate

    monkeypatch.setattr(build_2d_dialog, "select_structure_source", select)

    build_2d_dialog.Build2DStructureDialog._on_choose_right(dialog)

    assert assigned == [loaded]
    assert (workspace.structure.value, workspace.structure.generation) == before
    assert calls == [
        (
            (dialog,),
            {
                "recent_files": recent_files,
                "title": "Choose Replacement Structure",
            },
        )
    ]


def _build_2d_match_dialog():
    statuses = []
    changed = []
    dialog = SimpleNamespace(
        _axis=SimpleNamespace(currentData=lambda: 2),
        _set_status=lambda message, **kwargs: statuses.append((message, kwargs)),
        _structures_changed=lambda: changed.append(True),
    )
    return dialog, statuses, changed


@pytest.mark.parametrize("failure", ["input", "backend", "pane"])
def test_build_2d_match_axis_distinguishes_invalid_input_from_bug(monkeypatch, failure):
    dialog, statuses, changed = _build_2d_match_dialog()
    def fail(*_args, **_kwargs):
        raise (ValueError if failure == "input" else RuntimeError)(
            "pane bug" if failure == "pane" else "incompatible cell")
    pane = SimpleNamespace(atoms=object(), set_atoms=fail if failure == "pane" else lambda atoms: None)
    other = SimpleNamespace(atoms=object())
    monkeypatch.setattr(build_2d_dialog, "match_structure_axis_length",
                        (lambda *a, **kw: object()) if failure == "pane" else fail)
    match = build_2d_dialog.Build2DStructureDialog._match_axis
    if failure == "input":
        match(dialog, pane, other, "Match axis")
        assert statuses == [("Match axis failed: incompatible cell", {"error": True})]
        assert changed == []
    else:
        with pytest.raises(RuntimeError, match="pane bug" if failure == "pane" else "incompatible cell"):
            match(dialog, pane, other, "Match axis")


def _copyable(value):
    return SimpleNamespace(copy=lambda: value)


def _build_2d_preview_dialog():
    statuses = []
    preview_errors = []
    ok_states = []
    dialog = SimpleNamespace(
        _result_ax=SimpleNamespace(clear=lambda: None),
        _semiinfinite_atoms=object(),
        _update_lattice_panels=lambda: None,
        _ok_button=SimpleNamespace(setEnabled=ok_states.append),
        _repeat_left=SimpleNamespace(value=lambda: 1.0),
        _repeat_right=SimpleNamespace(value=lambda: 1.0),
        _axis=SimpleNamespace(currentData=lambda: 2),
        left=SimpleNamespace(atoms=_copyable("left")),
        right=SimpleNamespace(atoms=_copyable("right")),
        _show_preview_error=preview_errors.append,
        _set_status=lambda message, **kwargs: statuses.append((message, kwargs)),
        _result_canvas=object(),
    )
    return dialog, statuses, preview_errors, ok_states


@pytest.mark.parametrize("failure", ["input", "backend", "plot"])
def test_build_2d_preview_distinguishes_invalid_input_from_bug(monkeypatch, failure):
    dialog, statuses, preview_errors, ok_states = _build_2d_preview_dialog()
    error = (ValueError if failure == "input" else RuntimeError)(
        "plot bug" if failure == "plot" else "incompatible cell")
    def fail(*_args, **_kwargs):
        raise error
    monkeypatch.setattr(backend_build, "semiinfinite_system",
                        (lambda *a, **kw: object()) if failure == "plot" else fail)
    if failure == "plot":
        monkeypatch.setattr(build_2d_dialog, "plot_structure_axis_projection", fail)
    update = build_2d_dialog.Build2DStructureDialog._update_result_preview
    if failure == "input":
        update(dialog)
        assert preview_errors == [error]
        assert dialog._semiinfinite_atoms is None
        assert statuses == [] and ok_states == [False]
    else:
        with pytest.raises(RuntimeError, match=str(error)):
            update(dialog)
        if failure == "plot":
            assert preview_errors == []
            assert dialog._semiinfinite_atoms is None
            assert ok_states == [False]
