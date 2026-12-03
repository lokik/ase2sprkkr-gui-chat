from __future__ import annotations

from types import SimpleNamespace


from ase import Atoms
from ase2sprkkr import SPRKKRAtoms
from ase2sprkkr.input_parameters.input_parameters import InputParameters

from ase2sprkkr_gui.gui.application.recent_files import RecentFiles
from ase2sprkkr_gui.gui.application.workspace import WorkspaceState
from ase2sprkkr_gui.gui.application.workspace_controller import WorkspaceController
from ase2sprkkr_gui.gui.flows import calculation as calculation_flow
from ase2sprkkr_gui.gui.input_parameters.bindings import resolve_option
from ase2sprkkr_gui.gui.input_parameters.tasks import (
    WorkflowStage,
    WorkflowTaskRole,
    guided_task_definition,
    guided_task_definitions,
    workflow_tasks,
)


def _scf_atoms(status="CONVERGED"):
    atoms = SPRKKRAtoms.promote_ase_atoms(
        Atoms("Fe", cell=(2.8, 2.8, 2.8), pbc=True),
        symmetry=False,
    )
    atoms._potential = SimpleNamespace(
        SCF_INFO=SimpleNamespace(SCFSTATUS=lambda: status)
    )
    return atoms


def test_guided_registry_integrates_with_backend_definitions():
    definitions = guided_task_definitions()
    assert definitions
    assert len({definition.backend_task for definition in definitions}) == len(definitions)

    from ase2sprkkr_gui.gui.input_parameters.specs.schema import FieldRole

    for definition in definitions:
        parameters = [InputParameters.create(task) for task in definition.backend_tasks]
        assert [p.task_name.lower() for p in parameters] == list(definition.backend_tasks)
        for is_2d in (False, True):
            spec = definition.build_spec(is_2d=is_2d)
            paths = set(spec.all_paths())
            primary = spec.primary_pages()
            mirrors = [field.path for page in spec.pages for group in page.groups
                       for field in group.fields if field.role is FieldRole.MIRROR]
            assert mirrors and all(path in primary for path in mirrors)
            for p in parameters[:1] if is_2d else parameters:
                for path in paths:
                    resolve_option(p, path)
            if definition is guided_task_definition("scf") and not is_2d:
                assert len(paths) >= 60
                assert {
                    ("CONTROL", "KRWS"),
                    ("SCF", "MIXOP"),
                    ("SCF", "QION"),
                    ("SCF", "MSPIN"),
                    ("CPA", "NITER"),
                    ("TAU", "NKMIN"),
                    ("TAU", "NSHLCLU"),
                    ("ENERGY", "EMIN"),
                    ("MODE", "MDIR"),
                    ("MODE", "UEFF"),
                    ("STRCONST", "RMAX"),
                    ("CONTROL", "FSOHFF"),
                } <= paths


def test_bsf_guided_family_uses_concrete_backend_tasks():
    definition = guided_task_definition("bsf")

    assert definition.backend_task == "bsfek"
    assert definition.backend_tasks == ("bsfek", "bsfkk")
    assert guided_task_definition("bsfek") is definition
    assert guided_task_definition("bsfkk") is definition
    assert definition.accepts_backend_task("BSFEK")
    assert definition.accepts_backend_task("BSFKK")



def test_guided_workflow_stages_are_presentation_metadata():
    scf = guided_task_definition("SCF")
    assert scf.workflow.stage is WorkflowStage.SCF
    assert scf.workflow.role is WorkflowTaskRole.SCF
    assert workflow_tasks(WorkflowStage.SCF) == (scf,)
    assert all(
        definition.workflow.stage is WorkflowStage.POST_SCF and definition.workflow.role is not WorkflowTaskRole.SCF
        for definition in workflow_tasks(WorkflowStage.POST_SCF)
    )


def test_run_calculation_does_not_apply_guided_stage_policy(tmp_path, captured_run_windows):
    controller = WorkspaceController(
        WorkspaceState(
            atoms=_scf_atoms(),
            input_parameters=InputParameters.create("TORQUE"),
            directory=str(tmp_path),
        )
    )

    assert controller.can_calculate()
    controller.use_for_new_calculation(expected_structure_generation=controller.structure_generation)
    assert controller.scf_status() == "START"
    assert controller.can_calculate()

    window = calculation_flow.run_calculation(
        controller,
        RecentFiles(tmp_path / "recent.json"),
        object(),
        select_profile=False,
    )

    assert window is not None
    assert window.shown
    assert window.started
    assert len(captured_run_windows) == 1
    assert captured_run_windows[0]["request"].input_parameters.task_name.lower() == "torque"

