import pytest
from PyQt6.QtWidgets import QDialog
from ase2sprkkr.input_parameters.input_parameters import InputParameters

from ase2sprkkr_gui.gui.dialogs.input_file import InputFileEditor


def test_parse_error_highlights_suspected_line_and_keeps_draft(application, monkeypatch):
    parameters = InputParameters.create("scf")
    error = RuntimeError("broken session invariant")
    attempts = []
    def apply(candidate):
        attempts.append(candidate)
        if len(attempts) == 1:
            raise error
    editor = InputFileEditor(parameters, apply_parameters=apply)
    editor.show()
    original_text = editor.editor.toPlainText()
    editor.editor.setPlainText(InputParameters.create("dos").to_string(validate=False))
    editor.accept()
    assert editor.parameters is None
    assert editor.error_label.text()
    def broken_copy(*args, **kwargs):
        raise AssertionError("text parsing must not copy the original model")
    monkeypatch.setattr(type(parameters), "copy", broken_copy)
    source = original_text.replace("NITER=200", "NITER=invalid")
    expected_line = next(i for i, line in enumerate(source.splitlines(), 1) if "NITER=invalid" in line)
    editor.editor.setPlainText(source)
    editor.accept()
    assert editor.isVisible()
    assert editor.parameters is None
    assert editor.error_line == expected_line
    assert editor.editor.extraSelections()[0].cursor.blockNumber() == expected_line - 1
    assert "Suspected location" in editor.error_label.text()
    assert editor.editor.toPlainText() == source
    assert parameters.SCF.NITER() == 200
    editor.editor.setPlainText(source.replace("NITER=invalid", "NITER=135"))
    assert not editor.editor.extraSelections()
    assert not attempts  # Invalid input must never reach publication.
    with pytest.raises(RuntimeError, match="broken session invariant") as raised:
        editor.accept()
    assert raised.value is error and editor.parameters is None
    assert editor.error_line is None and not editor.error_label.text()
    assert not editor.editor.extraSelections()
    editor.accept()
    assert editor.result() == QDialog.DialogCode.Accepted
    assert len(attempts) == 2 and attempts[-1] is editor.parameters
    assert editor.parameters.SCF.NITER() == 135
    assert editor.parameters is not parameters
    assert editor.parameters.task_name == "SCF"
    assert parameters.SCF.NITER() == 200


def test_same_input_schema_can_change_effective_task(application):
    original = InputParameters.create("bsfek")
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
    editor = InputFileEditor(original)
    editor.editor.setPlainText(plane.to_string(validate=False))
    editor.accept()

    assert editor.parameters is not None
    assert editor.parameters.definition_name.lower() == "bsf"
    assert editor.parameters.task_name.lower() == "bsfkk"
