from __future__ import annotations

import pytest
from types import SimpleNamespace
from unittest.mock import Mock

from ase2sprkkr_gui.gui.dialogs.profiles import ProfilesDialog
from ase2sprkkr_gui.gui.widgets.settings.run_configurations import RunConfigurationsPage

from ase2sprkkr_gui.gui.application import execution_profiles as profile_application
from ase2sprkkr_gui.gui.application.execution_profiles import (
    ExecutionProfileEditor,
    ExecutionProfileStore,
)


def test_profile_store_persists_mutable_profiles_and_default_lifecycle(monkeypatch):
    profiles = Mock()
    profiles.reserved_names = {"ase", "legacy"}
    profiles.items.return_value = [
        ("ase", SimpleNamespace(read_only=True, as_dict=lambda **kw: {"command": "/opt/sprkkr/kkrscf"})),
        ("local", SimpleNamespace(read_only=False, as_dict=lambda **kw: {"executor": "local", "mpi": 4})),
    ]
    default = SimpleNamespace(value=None)
    config = SimpleNamespace(
        profiles=profiles,
        default_profile=Mock(side_effect=lambda: default.value),
        save_user_preferences=Mock(),
    )
    config.default_profile.set.side_effect = lambda value: setattr(default, "value", value)
    profiles.resolve_name.return_value = "ase"
    store = ExecutionProfileStore(config)
    seen = []
    monkeypatch.setattr(
        profile_application,
        "profile_description",
        lambda name, *, configuration=None: seen.append((name, configuration)) or "ok",
    )

    assert store.describe("local") == "ok"
    assert seen == [("local", config)]
    dialog = ProfilesDialog(store=store)
    assert isinstance(dialog.page, RunConfigurationsPage)
    assert dialog.form is dialog.page.form
    assert dialog.delete_button is dialog.page.delete_button
    assert dialog.findChildren(RunConfigurationsPage) == [dialog.page]
    assert not dialog.delete_button.isEnabled()
    assert not dialog.form.form_widget.isEnabled()
    dialog.close()
    editor = ExecutionProfileEditor(store)
    assert editor.drafts["ase"].read_only
    assert not editor.drafts["local"].read_only
    editor.drafts["local"].values["mpi"] = 12
    store.save(editor.drafts)
    profiles.set.assert_called_once_with({"local": {"executor": "local", "mpi": 12}})
    config.save_user_preferences.assert_called_once()
    assert config.default_profile() is None

    editor.set_default("local")
    assert editor.default_profile == "local" and config.default_profile() is None
    with pytest.raises(ValueError, match="Unknown execution profile"):
        editor.set_default("missing")
    editor.save()
    assert config.default_profile() == "local"
    editor.drafts["local"].values["mpi"] = 8
    store.save(editor.drafts)
    assert config.default_profile() == "local"
    profiles.set.assert_called_with({"local": {"executor": "local", "mpi": 8}})

    draft = editor.add("cluster")
    assert draft.values == {"executor": "local", "mpi": "auto", "mpi_warning": True}
    for name in ("cluster", "ase"):
        with pytest.raises(ValueError, match="already exists or is reserved"):
            editor.add(name)
    with pytest.raises(ValueError, match="read-only"):
        editor.delete("ase")
    editor.delete("cluster")
    assert "cluster" not in editor.drafts
    editor.delete("local")
    assert editor.default_profile is None
    store.save(editor.drafts)
    profiles.set.assert_called_with({})
    assert config.default_profile() is None
