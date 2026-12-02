import gc
import os
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtWidgets import QApplication, QWidget

from ase2sprkkr_gui.gui.widgets.input_parameters.commit import (
    EditorCommit,
    EditorValidationError,
)


@pytest.fixture
def application():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("user_error", [False, True])
def test_editor_commit_reports_validation_but_propagates_programming_errors(application, user_error):
    widget = QWidget()
    value = {"current": "old"}

    def apply_value(_draft):
        if user_error:
            raise EditorValidationError("invalid user value")
        raise RuntimeError("session invariant")

    commit = EditorCommit(widget, lambda: value["current"], apply_value)
    value["current"] = "draft"
    if user_error:
        assert not commit.commit()
        assert commit.error == widget.toolTip() == "invalid user value"
    else:
        with pytest.raises(RuntimeError, match="session invariant"):
            commit.commit()
        assert commit.error == widget.toolTip() == ""


def test_editor_commit_does_not_retain_bound_callback_target(application):
    class CallbackOwner:
        def read_value(self):
            return "old"

        def apply_value(self, _draft):
            pass

    widget = QWidget()
    owner = CallbackOwner()
    owner_ref = weakref.ref(owner)
    commit = EditorCommit(widget, owner.read_value, owner.apply_value)

    del owner
    gc.collect()

    assert owner_ref() is None
    with pytest.raises(RuntimeError, match="callback target no longer exists"):
        commit.refresh()
