"""Integration contracts with KKRunner project, record, and transport APIs."""

from dataclasses import replace

from kkrunner.backends import BackendConfig
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.projects import ProjectRepository
from kkrunner import RunFileState, RunManager, RunState

from ase2sprkkr_gui.gui.application.persistent_jobs import (
    PersistentJob,
    project_run_manager,
)


def test_project_manager_uses_explicit_repository_and_shared_store(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Project")
    manager = project_run_manager(projects)
    assert isinstance(manager, RunManager)
    assert manager.project_repository is projects
    assert manager.store is projects.run_store
    assert manager.store.directory == tmp_path / "projects_runs"
    record = manager.new_record(
        directory=tmp_path, project_id=project.id,
        metadata={"ase2sprkkr": {
            "task": "SCF",
            "dataset": "Fe",
            "input_definition": "SCF",
        }},
        target=LocalTarget(),
        backend=BackendConfig("kkrunner"),
    )
    assert record.project_id == project.id
    other = projects.create("Other project")
    assert manager.new_record(directory=tmp_path, project_id=other.id).project_id == other.id
    assert manager.new_record(directory=tmp_path).project_id is None
    job = PersistentJob.from_run_record(record)
    assert job.task == "SCF"
    assert job.dataset == "Fe"
    assert job.target == "Local · supervised"
    assert not job.attachable

    attached = replace(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                       execution=record.execution.submitted("native-id"))
    assert PersistentJob.from_run_record(attached).attachable


def test_direct_runs_without_saved_streams_are_not_reattachable(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Project")
    manager = project_run_manager(projects)
    record = manager.new_record(
        directory=tmp_path, project_id=project.id,
        target=SshTarget(host="cluster.example"),
        backend=BackendConfig("direct"),
        metadata={"ase2sprkkr": {"task": "DOS"}},
    )
    running = replace(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                      execution=record.execution.submitted("pid:timestamp"))
    job = PersistentJob.from_run_record(running)
    assert job.target == "SSH · cluster.example"
    assert not job.attachable
    assert job.task == "DOS"
