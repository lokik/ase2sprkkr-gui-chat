from __future__ import annotations

import pytest

from ase2sprkkr_gui.gui.application import execution_profiles as profile_application
from ase2sprkkr_gui.gui.application.execution_profiles import (
    ExecutionProfileEditor,
    ExecutionProfileStore,
)


class _Option:
    def __init__(self, value=None):
        self.value = value

    def __call__(self):
        return self.value

    def set(self, value):
        self.value = value


class _Profile:
    def __init__(self, values, *, read_only=False):
        self._values = dict(values)
        self.read_only = read_only

    def as_dict(self, *args, **kwargs):
        return dict(self._values)


class _Profiles:
    reserved_names = frozenset(("ase", "legacy"))

    def __init__(self):
        self.values = {
            "ase": _Profile({"command": "/opt/sprkkr/kkrscf"}, read_only=True),
            "local": _Profile({"executor": "local", "mpi": 4}, read_only=False),
        }
        self.saved = None

    def __iter__(self):
        return iter(self.values)

    def items(self):
        return self.values.items()

    def resolve_name(self, name):
        return name

    def set(self, values):
        self.saved = values


class _Config:
    def __init__(self, *, default_profile=None):
        self.profiles = _Profiles()
        self.default_profile = _Option(default_profile)
        self.saved = False

    def save_user_preferences(self):
        self.saved = True


def test_profile_store_persists_mutable_profiles_and_default_lifecycle():
    config = _Config()
    store = ExecutionProfileStore(config)
    editor = ExecutionProfileEditor(store)
    assert editor.drafts["ase"].read_only
    assert not editor.drafts["local"].read_only
    editor.drafts["local"].values["mpi"] = 12
    store.save(editor.drafts)
    assert config.profiles.saved == {"local": {"executor": "local", "mpi": 12}}
    assert config.saved and config.default_profile() is None

    editor.set_default("local")
    assert editor.default_profile == "local" and config.default_profile() is None
    with pytest.raises(ValueError, match="Unknown execution profile"):
        editor.set_default("missing")
    editor.save()
    assert config.default_profile() == "local"
    editor.drafts["local"].values["mpi"] = 8
    store.save(editor.drafts)
    assert config.default_profile() == "local"
    assert config.profiles.saved == {"local": {"executor": "local", "mpi": 8}}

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
    assert config.profiles.saved == {} and config.default_profile() is None


def test_profile_store_description_uses_injected_configuration(monkeypatch):
    config = _Config()
    seen = []
    monkeypatch.setattr(
        profile_application,
        "profile_description",
        lambda name, *, configuration=None: seen.append((name, configuration)) or "ok",
    )

    assert ExecutionProfileStore(config).describe("local") == "ok"
    assert seen == [("local", config)]
