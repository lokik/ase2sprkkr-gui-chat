from ase2sprkkr_gui.gui.dialogs.profiles import RunIdentification
import pytest
from ase import Atoms

from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.flows import calculation as calculation_flow


class _Parameters:
    def copy(self, *, copy_values: bool):
        assert copy_values
        return self


def _controller(tmp_path):
    return WorkspaceController(
        WorkspaceState(
            atoms=Atoms("Fe"),
            input_parameters=_Parameters(),
            directory=str(tmp_path),
        )
    )


@pytest.mark.parametrize("tracked, failure", [
    (True, None), (False, None), (True, "track"), (True, "show"), (True, "start"),
])
def test_launch_monitor_ownership_and_failure_cleanup(monkeypatch, tmp_path, tracked, failure):
    controller = _controller(tmp_path)
    parent = object()
    events = []

    def step(name):
        events.append(name)
        if name == failure:
            raise RuntimeError(name)

    class Window:
        def __init__(self, **kwargs):
            assert kwargs["parent"] is (None if tracked else parent)
            assert kwargs["profile_name"] == "cluster"
            assert kwargs["profile_fields"] == (("Profile", "profile:cluster"),)

        def show(self):
            step("show")

        def start(self):
            step("start")

        def close(self):
            step("close")

    monkeypatch.setattr(calculation_flow, "SprkkrRunWindow", Window)
    monkeypatch.setattr(calculation_flow, "_select_profile",
                        lambda *a, **k: (True, "cluster", None, str(tmp_path), None, False, False))
    monkeypatch.setattr(calculation_flow, "profile_summary_fields",
                        lambda name: (("Profile", f"profile:{name}"),))

    def launch():
        return calculation_flow.run_calculation(
            controller, RecentFiles(tmp_path / "recent.json"), parent,
            track_launch_monitor=(lambda _: step("track")) if tracked else None,
        )

    expected = (["track"] if tracked else []) + ["show", "start"]
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            launch()
        expected = expected[:expected.index(failure) + 1] + ["close"]
    else:
        assert isinstance(launch(), Window)
    assert events == expected


def test_cancelled_profile_selection_does_not_construct_window(monkeypatch, tmp_path):
    controller = _controller(tmp_path)
    controller.set_active_project("existing-project")
    constructed = []

    monkeypatch.setattr(
        calculation_flow,
        "_select_profile",
        lambda _parent, **_kwargs: (False, None, None, None, None, False, False),
    )
    monkeypatch.setattr(
        calculation_flow,
        "SprkkrRunWindow",
        lambda **kwargs: constructed.append(kwargs),
    )

    assert calculation_flow.run_calculation(
        controller,
        RecentFiles(tmp_path / "recent.json"),
        object(),
    ) is None
    assert constructed == []
    assert controller.active_project_id == "existing-project"


def test_automatic_profile_is_distinct_from_cancel(monkeypatch, tmp_path):
    controller = _controller(tmp_path)
    captured = {}

    class Window:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def show(self):
            pass

        def start(self):
            pass

    monkeypatch.setattr(calculation_flow, "SprkkrRunWindow", Window)
    monkeypatch.setattr(
        calculation_flow,
        "_select_profile",
        lambda _parent, **_kwargs: (True, None, None, str(tmp_path), None, False, False),
    )
    monkeypatch.setattr(
        calculation_flow,
        "profile_summary_fields",
        lambda name: (("Profile", "automatic"),),
    )

    assert calculation_flow.run_calculation(
        controller,
        RecentFiles(tmp_path / "recent.json"),
        object(),
    ) is not None
    assert captured["profile_name"] is None


def test_directory_is_chosen_with_execution_profile(monkeypatch, tmp_path):
    controller = _controller(tmp_path)
    controller.change_directory(None)
    assert controller.can_calculate()
    events = []

    class Window:
        def __init__(self, **kwargs):
            events.append(("launch", kwargs["request"].directory))

        def show(self):
            pass

        def start(self):
            pass

    def select(_parent, **kwargs):
        events.append(("settings", kwargs["directory"]))
        return True, None, None, str(tmp_path), None, False, False

    monkeypatch.setattr(calculation_flow, "_select_profile", select)
    monkeypatch.setattr(calculation_flow, "SprkkrRunWindow", Window)
    monkeypatch.setattr(calculation_flow, "profile_summary_fields", lambda _: None)

    assert calculation_flow.run_calculation(
        controller, RecentFiles(tmp_path / "recent.json"), object()
    ) is not None
    assert events == [("settings", None), ("launch", str(tmp_path))]
    assert controller.directory == str(tmp_path)


def test_cancelling_execution_setup_with_no_directory_is_side_effect_free(
    monkeypatch, tmp_path
):
    controller = _controller(tmp_path)
    controller.change_directory(None)
    old_generation = controller.directory_generation
    monkeypatch.setattr(
        calculation_flow, "_select_profile",
        lambda _parent, **_kwargs: (False, None, None, None, None, False, False),
    )
    assert calculation_flow.run_calculation(
        controller, RecentFiles(tmp_path / "recent.json"), object()
    ) is None
    assert controller.directory is None
    assert controller.directory_generation == old_generation


def test_selected_project_becomes_active_and_is_bound_to_run(
    monkeypatch, tmp_path
):
    controller = _controller(tmp_path)
    controller.set_active_project("active-project")
    captured = {}

    class Window:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def show(self):
            pass

        def start(self):
            pass

    def select(_parent, **kwargs):
        assert kwargs["active_project_id"] == "active-project"
        return True, None, None, str(tmp_path), "selected-project", False, False

    monkeypatch.setattr(calculation_flow, "_select_profile", select)
    monkeypatch.setattr(calculation_flow, "SprkkrRunWindow", Window)
    monkeypatch.setattr(calculation_flow, "profile_summary_fields", lambda _: None)

    assert calculation_flow.run_calculation(
        controller, RecentFiles(tmp_path / "recent.json"), object()
    ) is not None
    assert captured["project_id"] == "selected-project"
    assert controller.active_project_id == "selected-project"


def test_unassigned_project_is_explicit_even_when_active_project_exists(
    monkeypatch, tmp_path
):
    controller = _controller(tmp_path)
    controller.set_active_project("active-project")
    captured = {}

    class Window:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def show(self):
            pass

        def start(self):
            pass

    monkeypatch.setattr(calculation_flow, "SprkkrRunWindow", Window)
    monkeypatch.setattr(
        calculation_flow, "_select_profile",
        lambda _parent, **_kwargs: (True, None, None, str(tmp_path), None, False, False),
    )
    monkeypatch.setattr(calculation_flow, "profile_summary_fields", lambda _: None)
    assert calculation_flow.run_calculation(
        controller, RecentFiles(tmp_path / "recent.json"), object()
    ) is not None
    assert captured["project_id"] is None
    assert controller.active_project_id is None


def test_stale_project_selection_does_not_change_directory_or_launch(
    monkeypatch, tmp_path
):
    controller = _controller(tmp_path)
    controller.set_active_project("initial")
    directory = str(tmp_path / "selected-directory")
    created = []

    def select(_parent, **kwargs):
        assert kwargs["active_project_id"] == "initial"
        controller.set_active_project("concurrent")
        return True, None, None, directory, "selected", False, False

    monkeypatch.setattr(calculation_flow, "_select_profile", select)
    monkeypatch.setattr(
        calculation_flow, "SprkkrRunWindow",
        lambda **kwargs: created.append(kwargs),
    )
    # Avoid showing a Qt message box for the expected stale selection.
    monkeypatch.setattr(
        calculation_flow, "document_change_applied",
        lambda _parent, change: change.name == "APPLIED",
    )

    assert calculation_flow.run_calculation(
        controller, RecentFiles(tmp_path / "recent.json"), object()
    ) is None
    assert created == []
    assert controller.active_project_id == "concurrent"
    assert controller.directory == str(tmp_path)


def test_back_from_conflict_reopens_run_picker_with_previous_settings(
    monkeypatch, tmp_path
):
    controller = _controller(tmp_path)
    recent = RecentFiles(tmp_path / "recent.json")
    ident = RunIdentification("Fe_collision", "label-2")
    selected = []
    launched = []

    def select(_parent, **kwargs):
        selected.append(kwargs)
        if len(selected) == 1:
            return True, "remote-profile", ident, str(tmp_path), "project-1", False, False
        # The new dialog starts with exactly the previous run setup.
        assert kwargs["selected_profile_name"] == "remote-profile"
        assert kwargs["initial_identification"] == ident
        assert kwargs["directory"] == str(tmp_path)
        assert kwargs["active_project_id"] == "project-1"
        assert kwargs["directory_is_explicit"] is True
        return False, None, None, None, None, False, False

    class Window:
        def __init__(self, **kwargs):
            launched.append(kwargs)

        def show(self):
            pass

        def start(self):
            pass

    monkeypatch.setattr(calculation_flow, "_select_profile", select)
    monkeypatch.setattr(calculation_flow, "_apply_run_identification", lambda _params, _ident: None)
    monkeypatch.setattr(calculation_flow, "SprkkrRunWindow", Window)
    monkeypatch.setattr(calculation_flow, "profile_summary_fields", lambda _: None)

    assert calculation_flow.run_calculation(controller, recent, object()) is not None
    assert len(launched) == 1
    launched[0]["on_back_to_setup"]()
    assert len(selected) == 2
    # Declining a conflicting run does not start the second calculation.
    assert len(launched) == 1


def test_prepare_only_selection_writes_inputs_without_creating_run(monkeypatch, tmp_path):
    controller = _controller(tmp_path)
    calls = []
    monkeypatch.setattr(
        calculation_flow, "_select_profile",
        lambda _parent, **_kw: (
            True, None, None, str(tmp_path), None, True, False,
        ),
    )

    class Execution:
        def __init__(self, request, cancellation, *, profile_name, execution_manager):
            calls.append(("prepare", request.directory, profile_name, execution_manager))

        def prepare_files(self):
            from types import SimpleNamespace
            parameters = SimpleNamespace(
                CONTROL=SimpleNamespace(POTFIL_CLU=lambda: None)
            )
            return parameters, tmp_path / "Fe_SCF.inp", tmp_path / "Fe.pot", None

    monkeypatch.setattr(calculation_flow, "SprkkrExecution", Execution)
    monkeypatch.setattr(calculation_flow, "SprkkrRunWindow", lambda **_kw: pytest.fail(
        "Save-only must not create any monitor or run"
    ))
    monkeypatch.setattr(calculation_flow.QMessageBox, "information",
                        lambda *_args: calls.append("reported"))
    history = RecentFiles(tmp_path / "recent.json")
    manager = object()
    assert calculation_flow.run_calculation(
        controller, history, object(), preparation_manager=manager,
    ) is None
    assert calls == [("prepare", str(tmp_path), None, manager), "reported"]
    assert history.paths("input") == (str((tmp_path / "Fe_SCF.inp").resolve()),)



def test_successful_submission_registers_input_before_result(tmp_path, monkeypatch):
    controller = _controller(tmp_path)
    history = RecentFiles(tmp_path / "recent.json")
    received = []
    input_path = tmp_path / "Fe_SCF.inp"

    class Window:
        def __init__(self, **kwargs):
            self.on_submitted = kwargs["on_submitted"]

        def show(self):
            pass

        def start(self):
            self.on_submitted(str(input_path))
            received.extend(history.paths("input"))

    monkeypatch.setattr(calculation_flow, "SprkkrRunWindow", Window)
    monkeypatch.setattr(calculation_flow, "profile_summary_fields", lambda _: None)
    assert calculation_flow.run_calculation(
        controller, history, object(), select_profile=False,
    ) is not None
    assert received == [str(input_path.resolve())]
    assert history.paths("output") == ()
