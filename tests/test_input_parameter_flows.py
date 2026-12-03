

from ase2sprkkr.input_parameters.input_parameters import InputParameters
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.flows import input_parameters as input_parameter_flows
from ase2sprkkr_gui.gui.input_parameters.session import create_input_parameters_session


def test_load_input_parameters_accepts_parsed_compatible_task_family(tmp_path, monkeypatch):
    application = QApplication.instance()
    assert application is not None
    session = create_input_parameters_session(InputParameters.create("bsfek"))
    plane = InputParameters.create("bsfkk")
    plane.CONTROL.POTFIL.set("Fe.pot")
    plane.set({
        "ENERGY": {"NE": [1]},
        "TASK": {
            "KA": [[0.0, 0.0, 0.0]],
            "K1": [1.0, 0.0, 0.0],
            "K2": [0.0, 1.0, 0.0],
            "NK1": 45,
            "NK2": 55,
        },
    })
    from ase2sprkkr_gui.gui.dialogs.input_file import InputFileEditor

    editor = InputFileEditor(InputParameters.create("bsfek"))
    editor.editor.setPlainText(plane.to_string(validate=False))
    editor.accept()

    assert editor.parameters is not None
    assert editor.parameters.definition_name.lower() == "bsf"
    assert editor.parameters.task_name.lower() == "bsfkk"

    path = tmp_path / "plane.inp"
    plane.save_to_file(path)

    detected = InputParameters.from_file(path)
    assert detected.task_name.lower() == "bsfkk"
    assert detected.definition_name.lower() == "bsf"

    errors = []
    monkeypatch.setattr(input_parameter_flows.QMessageBox, "critical",
                        lambda _parent, _title, message: errors.append(message))
    assert not input_parameter_flows.load_input_parameters(
        session, path, None, compatible_tasks=("BSFEK",))
    assert session.task_name.lower() == "bsfek"
    assert session.undo_stack.count() == 0
    assert "Expected BSFEK" in errors[0]
    assert input_parameter_flows.load_input_parameters(
        session, path, None, compatible_tasks=("bsfek", "bsfkk"),
    )
    assert session.undo_stack.count() == 1
    command = session.undo_stack.command(0)
    assert command.text() == "Load plane.inp"
    assert command.source_page == "load"
    assert session.task_name.lower() == "bsfkk"
    assert session.working_parameters.definition_name.lower() == "bsf"

    session.undo_stack.undo()
    assert session.task_name.lower() == "bsfek"
    assert session.working_parameters.definition_name.lower() == "bsf"
    assert input_parameter_flows.load_input_parameters(session, path, None)
    assert session.task_name.lower() == "bsfkk"
