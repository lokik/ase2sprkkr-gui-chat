import pytest
from types import SimpleNamespace
from unittest.mock import Mock

from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree import ExpertInputTreeEditor
from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree_renderer import ExpertTreeRole


@pytest.mark.parametrize("related", [False, True])
def test_changed_state_propagates_comparator_and_related_path_errors(related):
    context = SimpleNamespace(parameters={})
    option = SimpleNamespace(is_changed=Mock(return_value=False) if related else
                             Mock(side_effect=RuntimeError("comparator bug")))
    paths = (("missing",),) if related else ()
    item = SimpleNamespace(data=lambda _, role: paths if role == ExpertTreeRole.RELATED_PATHS else None)
    with pytest.raises(KeyError if related else RuntimeError, match=None if related else "comparator bug"):
        ExpertInputTreeEditor._update_changed_style(context, option, item)
