from __future__ import annotations

from ase2sprkkr import InputParameters, TaskResult
from ase2sprkkr.outputs.reader_registry import reader_registry
from ase2sprkkr.outputs.task_result import KkrOutputReader
from kkrunner.backends import BackendConfig
from kkrunner.targets import LocalTarget
from kkrunner.files import FileManifest
from kkrunner.files.availability import capture_local_manifest
from kkrunner.runs import RunRecord
from dataclasses import replace
from kkrunner.projects import ProjectRepository
from kkrunner import RunFileState, RunManager, RunState

from ase2sprkkr_gui.gui.application.result_loading import LoadedResult
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController


def test_persistent_task_identity_round_trip_preserves_schema(
    monkeypatch,
    tmp_path,
    make_job_source,
):
    """Preserve effective task and schema across native persistence and publication."""
    parameters = InputParameters.create("ARPES")
    parameters.TASK.TASK = "SPLEED"
    parameters.CONTROL.DATASET = "contract"
    assert parameters.definition_name.upper() == "ARPES"
    assert parameters.task_name.upper() == "SPLEED"

    input_path = tmp_path / "contract.inp"
    output_path = tmp_path / "contract.out"
    with input_path.open("w") as stream:
        parameters.save_to_file(stream, validate=False)
    output_path.write_text("synthetic persistent output\n")

    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Test")
    manager = RunManager(project_repository=projects)
    run = RunRecord.new(
        directory=tmp_path, project_id=project.id,
        target=LocalTarget(),
        backend=BackendConfig("kkrunner"),
        metadata={"ase2sprkkr": {
            "task": "SPLEED",
            "input_definition": "ARPES",
            "dataset": "contract",
        }},
        files=capture_local_manifest(FileManifest.from_declarations(
            directory=tmp_path, input_file=input_path, output_file=output_path,
        )),
        processing_required=True,
    )
    run = manager.store.save(replace(run, state=RunState.FINISHED,
                                     file_state=RunFileState.POSTPROCESSED, return_code=0))
    assert run.files.input.version.is_current(input_path)

    class SyntheticParser:
        def __init__(self, print_info=False, on_info=None):
            # The current parser contract accepts an optional live-info observer.
            self.on_info = on_info

        def read_from_file(self, output_file, error_file, results, return_code):
            # Provenance must be attached before parsing, not only to the
            # completed result returned to the GUI.
            assert results[0].run_record.id == run.id
            return None, None, return_code

    class Reader(KkrOutputReader):
        parser_class = SyntheticParser
        result_class = TaskResult

    resolved_tasks = []

    def reader_class_for_task(task):
        resolved_tasks.append(task)
        return Reader

    monkeypatch.setattr(reader_registry, "class_for_task", reader_class_for_task)

    loaded = make_job_source(manager, projects=projects).load_result(run.id)

    assert len(resolved_tasks) == 1
    assert resolved_tasks[0].name == "SPLEED"
    # Native task registry schema is SPLEED; the historical run stores ARPES separately.
    assert resolved_tasks[0].input_parameters_definition_name == "SPLEED"
    assert loaded.task_name.upper() == "SPLEED"
    assert loaded.input_parameters.definition_name.upper() == "ARPES"
    assert loaded.input_parameters.task_name.upper() == "SPLEED"
    assert loaded.run_record.metadata["ase2sprkkr"]["task"] == "SPLEED"
    assert loaded.run_record.metadata["ase2sprkkr"]["input_definition"] == "ARPES"

    controller = WorkspaceController()
    adopted = controller.adopt_result(LoadedResult(
        loaded, input_parameters=loaded.input_parameters, persistent_ref=run.id,
    ))
    record = adopted.record
    assert record.persistent_ref == run.id
    assert record.task_name == "spleed"
    assert record.input_parameters.definition_name.upper() == "ARPES"
    assert record.input_parameters.task_name.upper() == "SPLEED"
    assert controller.input_parameters is None
