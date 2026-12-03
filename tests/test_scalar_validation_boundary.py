import pytest
from ase2sprkkr.common.warnings import DataValidityError

from ase2sprkkr_gui.gui.input_parameters.field_binding import FieldValue
from ase2sprkkr_gui.gui.widgets.input_parameters.scalar import IntegerEditor


def _editor(apply_value):
    value = {"current": 200}
    editor = IntegerEditor(nullable=False)
    editor.setRange(0, 1000)
    editor.bind(lambda: FieldValue(value["current"]), apply_value)
    return editor


@pytest.mark.parametrize("error", [DataValidityError("NE must be at least 2"),
                                   RuntimeError("session invariant")])
def test_scalar_editor_distinguishes_validation_from_programming_error(error):
    def reject(_value):
        raise error

    editor = _editor(reject)
    editor.setValue(1)
    if isinstance(error, DataValidityError):
        assert not editor.commit()
        assert str(error) in editor.toolTip()
    else:
        with pytest.raises(RuntimeError, match=str(error)):
            editor.commit()
        assert not editor.error
