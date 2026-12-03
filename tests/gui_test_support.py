"""Small reusable doubles for workspace and persistent-job tests."""
from copy import copy

from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJob
from ase2sprkkr_gui.gui.application.run_file_deletion import FileDeletionPlan


class Parameters:
    def __init__(self, value=None, **fields):
        self.value = value
        self.copy_calls = []
        self.__dict__.update(fields)

    def __contains__(self, name):
        return name in self.__dict__

    def copy(self, *, copy_values):
        assert copy_values
        self.copy_calls.append(copy_values)
        result = copy(self)
        result.copy_calls = []
        return result


class ImmutableParameters:
    def copy(self, *, copy_values):
        assert copy_values
        return self


class JobSource:
    history_warning = None

    def __init__(self, jobs: tuple[PersistentJob, ...]) -> None:
        self._jobs = {job.id: job for job in jobs}
        self.listeners = []
        self.subscribe_calls = 0
        self.job_changed_calls = []

    def subscribe(self, listener):
        self.subscribe_calls += 1
        self.listeners.append(listener)
        return lambda: self.listeners.remove(listener) if listener in self.listeners else None

    def jobs(self):
        return tuple(self._jobs.values())

    def job(self, job_id):
        return self._jobs.get(job_id)

    def referenced_file_deletion(self, job_id):
        return FileDeletionPlan()

    def publish(self, job: PersistentJob) -> None:
        self._jobs[job.id] = job
        for listener in tuple(self.listeners):
            listener((job.id,))

    def job_changed(self, job_id):
        self.job_changed_calls.append(job_id)
        job = self.job(job_id)
        if job is not None:
            for listener in tuple(self.listeners):
                listener((job_id,))
        return job

    def replace_jobs(self, jobs, changed_id):
        self._jobs = {job.id: job for job in jobs}
        for listener in tuple(self.listeners):
            listener((changed_id,))

    def refresh(self):
        return self.jobs()

    def load_result(self, job_id):
        raise OSError(f"No result fixture for {job_id}")




class ResultValue:
    info = ""

    def __init__(self, name="value"):
        self.display_name = name

    def value_label(self):
        return self.display_name

    def actions(self):
        return ()


def display_result(task="dos", name=None, *, produces_potential=None):
    from types import SimpleNamespace

    return SimpleNamespace(
        task_name=task,
        produces_potential=(task.lower() == "scf" if produces_potential is None else produces_potential),
        output_file=f"{name or task}.out",
        output_values={"value": ResultValue(name or "value")},
    )


def equivalent_iron_sites(
    positions=((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)),
    kinds=(0, 0),
    labels=("a.1", "a.2"),
):
    import numpy as np
    from ase import Atoms

    atoms = Atoms(
        "Fe" * len(positions),
        scaled_positions=positions,
        cell=np.eye(3),
        pbc=True,
    )
    atoms.set_array("spacegroup_kinds", np.asarray(kinds, dtype=int))
    atoms.set_array("labels", np.asarray(labels, dtype=object))
    atoms.info["occupancy"] = {
        str(kind): {"Fe": 1.0} for kind in set(kinds)
    }
    return atoms


def wait_until(predicate, timeout=5):
    """Dispatch GUI events while waiting for an asynchronous observable result."""
    import time
    from PyQt6.QtWidgets import QApplication

    deadline = time.monotonic() + timeout
    app = QApplication.instance()
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.005)
    app.processEvents()
    assert predicate(), "Timed out waiting for GUI state"


def job(job_id, *, state="running", file_state="waiting",
        created_at="2026-10-13T08:00:00+00:00", updated_at=None,
        task="SCF", dataset="Fe-SCF", directory=None, target="Local",
        return_code=None, **fields):
    return PersistentJob(
        id=job_id, state=state, file_state=file_state, created_at=created_at,
        updated_at=updated_at or created_at, task=task, dataset=dataset,
        directory=directory if directory is not None else f"/tmp/{job_id}",
        target=target, return_code=return_code, message=None, **fields,
    )


def workspace_controller(tmp_path, *, parameters=None, atoms=None, conflict_resolver=None, **state):
    from ase import Atoms
    from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
    from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController

    return WorkspaceController(WorkspaceState(
        atoms=Atoms("Fe") if atoms is None else atoms,
        input_parameters=Parameters() if parameters is None else parameters,
        directory=str(tmp_path), **state,
    ), conflict_resolver=conflict_resolver)


def task_result(task_name, *, produces_potential=False, **fields):
    from types import SimpleNamespace
    return SimpleNamespace(task_name=task_name, produces_potential=produces_potential, **fields)


def make_gui(tmp_path, **kwargs):
    from ase2sprkkr_gui.main import GuiApplication
    return GuiApplication(recent_files_path=tmp_path / "recent.json",
                          settings_path=tmp_path / "settings.json", **kwargs)


def expert_row(dialog, name):
    from PyQt6.QtCore import Qt
    tree = dialog.tree_editor.tree
    item, = tree.findItems(name, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive, 0)
    return item, tree.itemWidget(item, 2)


def contour_session(task="scf"):
    from ase2sprkkr import InputParameters
    from ase2sprkkr_gui.gui.input_parameters.session import InputParametersSession
    from ase2sprkkr_gui.gui.input_parameters.single_site_contour import SingleSiteContourPlugin

    return InputParametersSession(InputParameters.create("bsfkk" if task == "bsf" else task),
                                  plugins=(SingleSiteContourPlugin(),))


def secondary_ne_binding(session):
    from ase2sprkkr_gui.gui.input_parameters.field_binding import create_field_binding
    from ase2sprkkr_gui.gui.input_parameters.specs.schema import field

    return create_field_binding(session, field("ENERGY", "NE", "Single-site energy points",
                                               "integer", index=1), "energy")


def install_grammar(monkeypatch, option, grammar):
    monkeypatch.setattr(option._definition, "type", grammar)
    monkeypatch.setattr(option._definition, "grammar_type", grammar)


def enter_shell(dialog, source):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    dialog.console.insert_input_text(source)
    QTest.keyClick(dialog.console.edit, Qt.Key.Key_Return)
    for _ in range(10):
        QApplication.instance().processEvents()


def deferred_thread(schedule):
    """Run a worker through an explicitly controlled test scheduler."""
    class Thread:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            schedule(self.target)

    return Thread


def shutdown_monitors(monitors, parent):
    from types import SimpleNamespace
    from ase2sprkkr_gui.main import GuiApplication

    gui = SimpleNamespace(
        persistent_jobs_controller=SimpleNamespace(monitor_windows=lambda: tuple(monitors)),
        _workflow_window=parent,
    )
    return GuiApplication._stop_run_monitors_for_exit(gui)


def result_widget(*, show_values_without_actions=True, **kwargs):
    from ase2sprkkr_gui.gui.widgets.result_actions import ResultActionsWidget
    return ResultActionsWidget(lambda *_: None, show_values_without_actions=show_values_without_actions, **kwargs)


def set_result_store(widget, store, *, structure_id=None, state_id=None, selected_result_id=None):
    from ase2sprkkr_gui.gui.application.result_presentation import present_result_tree
    widget.set_model(present_result_tree(
        store, current_structure_id=structure_id, current_state_id=state_id,
        selected_result_id=selected_result_id,
    ))


def add_result(store, loaded, state_id=None, *, input_parameters=None, directory=None, **kwargs):
    return store.add_result(loaded, input_state_id=state_id,
                            input_parameters=input_parameters, directory=directory, **kwargs)


def workflow_commands(window):
    return tuple(action.command for group in window.workflow_plan.groups for action in group.actions)


def assert_parameter_tooltips(dialog, path, help_text):
    for view in dialog.form.views_for(path):
        for widget in (view.editor, view.label):
            assert f"SPR-KKR parameter: {'.'.join(path)}" in widget.toolTip()
            assert help_text in widget.toolTip()


def cubic_copper_host():
    from ase import Atoms
    return Atoms("Cu", cell=[2., 2., 2.], positions=[[0, 0, 0]], pbc=True)


class RecentSnapshot:
    def __init__(self, *, structures=(), outputs=(), inputs=(), last_kind=None):
        self._paths = {"structure": tuple(structures), "output": tuple(outputs), "input": tuple(inputs)}
        self.last_kind = last_kind

    def paths(self, kind):
        return self._paths.get(kind, ())


def jobs_browser(source, *, auto_load_results=False, bind=True, **kwargs):
    from ase2sprkkr_gui.gui.controllers.persistent_jobs import PersistentJobsController
    from ase2sprkkr_gui.gui.widgets.persistent_jobs import PersistentJobsWidget
    controller = PersistentJobsController(source, **kwargs)
    view = PersistentJobsWidget(lambda *_: None, auto_load_results=auto_load_results)
    if bind:
        controller.bind_view(view)
    return controller, view
