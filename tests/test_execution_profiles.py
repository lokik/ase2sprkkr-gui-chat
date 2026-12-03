from __future__ import annotations


from dataclasses import replace

from ase2sprkkr.sprkkr.profile import SPRKKRProfile

from ase2sprkkr_gui.gui.application import execution_profiles
from ase2sprkkr_gui.gui.application.execution_profiles import ProfileDraft
from ase2sprkkr_gui.gui.dialogs import profiles as profiles_dialogs
from ase2sprkkr_gui.gui.widgets.execution_profiles import ProfileForm


class _ReadOnlyStore:
    def default_profile_name(self):
        return None

    def resolved_name(self, name):
        return "ase" if name is None else name

    def drafts(self):
        return {
            "ase": ProfileDraft(
                "ase",
                {"executor": "local"},
                read_only=True,
            )
        }


def test_read_only_profile_cannot_be_deleted_or_edited():
    dialog = profiles_dialogs.ProfilesDialog(store=_ReadOnlyStore())

    from ase2sprkkr_gui.gui.widgets.settings.run_configurations import RunConfigurationsPage
    assert isinstance(dialog.page, RunConfigurationsPage)
    assert dialog.form is dialog.page.form
    assert dialog.delete_button is dialog.page.delete_button
    assert dialog.findChildren(RunConfigurationsPage) == [dialog.page]
    assert not dialog.delete_button.isEnabled()
    assert not dialog.form.form_widget.isEnabled()
    dialog.close()


def test_profiles_dialog_handles_yaml_error_on_save(monkeypatch):
    from ruamel.yaml.error import YAMLError
    from PyQt6.QtWidgets import QDialog, QMessageBox

    class FailingStore(_ReadOnlyStore):
        def drafts(self):
            return {
                "local": ProfileDraft(
                    "local", {"executor": "local"}, read_only=False
                )
            }

        def resolved_name(self, name):
            return "local" if name is None else name

        def save(self, drafts, *, default_profile=None):
            raise YAMLError("invalid YAML document")

    messages = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda _parent, title, message: messages.append((title, message)),
    )
    dialog = profiles_dialogs.ProfilesDialog(store=FailingStore())
    dialog.form.executable_dir.setText("/new/path")
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Rejected
    assert messages == [("Cannot Save Profiles", "invalid YAML document")]
    dialog.close()


def test_profile_summary_fields_preserve_the_legacy_description(monkeypatch):
    profile = SPRKKRProfile(
        executor="local",
        backend="direct",
        mpi="auto",
        executable_dir="/home/user/SPRKKR",
        executable_suffix="",
    )
    monkeypatch.setattr(
        execution_profiles, "resolve_sprkkr_profile",
        lambda _name, *, configuration=None: profile,
    )

    assert execution_profiles.profile_summary_fields(None) == (
        ("Execution", "Local execution · direct"),
        ("Executables", "/home/user/SPRKKR"),
        ("MPI", "automatic"),
    )
    assert execution_profiles.profile_description(None) == (
        "Local execution · direct · MPI automatic\n"
        "Executables: /home/user/SPRKKR"
    )


    for selected, value, description in (
        (False, "disabled", "MPI disabled"),
        (True, "enabled", "MPI enabled"),
        (None, "automatic", "MPI automatic"),
        (4, "4 processes", "MPI: 4 processes"),
        (("mpirun", "-np", "4"), "mpirun -np 4", "MPI: mpirun -np 4"),
    ):
        profile = replace(profile, mpi=selected)
        assert execution_profiles.profile_summary_fields(None)[2] == ("MPI", value)
        assert f"· {description}\n" in execution_profiles.profile_description(None)

    profile = replace(profile, detached=True)
    for executor, host, expected in (
        ("local", None, "Local execution · direct (detached)"),
        ("ssh", "cluster", "SSH to cluster · direct (detached)"),
    ):
        profile = replace(profile, executor=executor, host=host)
        assert execution_profiles.profile_summary_fields(None)[0] == ("Execution", expected)
        assert execution_profiles.profile_description(None).startswith(expected + " · MPI ")

    profile = SPRKKRProfile(executor="ssh", backend="kkrunner", host="example.org")
    assert "supervised" in execution_profiles.profile_description("run")
    profile = SPRKKRProfile(
        executor="ssh", backend="psij", host="cluster.example",
        psij_backend="slurm", mpi=8, executable_dir="/opt/sprkkr",
        executable_suffix="_v8",
    )
    assert execution_profiles.profile_summary_fields("cluster") == (
        ("Execution", "SSH to cluster.example + PSI/J (slurm)"),
        ("Executables", "/opt/sprkkr (suffix _v8)"),
        ("MPI", "8 processes"),
    )
    assert execution_profiles.profile_description("cluster") == (
        "SSH to cluster.example + PSI/J (slurm) · MPI: 8 processes\n"
        "Executables: /opt/sprkkr (suffix _v8)"
    )
