from __future__ import annotations




from ase2sprkkr_gui.gui.application.execution_profiles import ProfileDraft
from ase2sprkkr_gui.gui.widgets.execution_profiles import MpiEditor, ProfileForm


def test_profile_form_serializes_and_explains_each_execution_type():
    form = ProfileForm()
    cases = (
        ("local", "Local computer", "Run directly on this computer."),
        ("ssh", "Remote computer (SSH)", "Run on another computer over SSH with the KKRunner supervisor."),
        ("psij", "Workload manager (PSI/J)", "Submit the calculation to a workload manager accessible from this computer."),
        ("ssh-psij", "Remote workload manager (SSH + PSI/J)", "Connect to a remote cluster over SSH and submit the calculation to its workload manager."),
    )
    assert [(form.kind.itemData(i), form.kind.itemText(i)) for i in range(form.kind.count())] == [
        (kind, label) for kind, label, _ in cases
    ]
    for kind, _, description in cases:
        form.kind.setCurrentIndex(form.kind.findData(kind))
        ssh = "ssh" in kind
        psij = "psij" in kind
        assert form.run_target_description.text() == description
        assert form.ssh_box.isHidden() == (not ssh)
        if kind != "psij":
            assert form.host.isHidden() == (not ssh)
        assert form.supervised.isHidden() == psij
        if not psij:
            assert form.supervised.isChecked() == ssh
        assert form.psij_box.isHidden() == (not psij)
        assert form.psij_backend.isHidden() == (not psij)
        if ssh:
            form.host.setText("user@cluster")
            form.ssh_options.setText("-p 2222")
        form.mpi.set_value(8)
        if psij:
            form.psij_backend.setText("slurm")
        values = form.values()
        assert values["executor"] == ("ssh" if ssh else kind)
        assert values["mpi"] == 8 and values["mpi_warning"] is True
        if ssh:
            assert values["host"] == "user@cluster"
            assert values["ssh_options"] == ["-p", "2222"]
        if psij:
            assert values["psij_backend"] == "slurm"
        else:
            assert "psij_backend" not in values
        if not ssh and psij:
            assert "host" not in values
        if ssh and psij:
            assert values["backend"] == "psij"
        else:
            assert "backend" not in values
    form.load(ProfileDraft("cluster", {
        "executor": "ssh", "host": "cluster", "backend": "psij", "psij_backend": "slurm",
        "shared_filesystem": True, "input_sync": "always", "output_sync": "missing",
        "local_root": "/mnt/work", "remote_root": "/scratch/work",
    }))
    assert form.kind.currentData() == "ssh-psij"
    assert form.shared_filesystem.isChecked()
    assert not form.input_sync.isEnabled() and not form.output_sync.isEnabled()
    values = form.values()
    assert (values["executor"], values["backend"], values["psij_backend"], values["host"]) == ("ssh", "psij", "slurm", "cluster")
    assert values["shared_filesystem"] is True
    assert (values["local_root"], values["remote_root"]) == ("/mnt/work", "/scratch/work")
    form.shared_filesystem.setChecked(False)
    assert form.input_sync.isEnabled() and form.output_sync.isEnabled()
    assert not form.values().get("shared_filesystem", False)
    assert form.values()["input_sync"] == "always" and form.values()["output_sync"] == "missing"
    form.kind.setCurrentIndex(form.kind.findData("local"))
    assert not form.values().get("shared_filesystem", False)
    for executor, supervised in (("local", False), ("ssh", True)):
        form.load(ProfileDraft("default", {"executor": executor}))
        assert form.supervised.isChecked() is supervised
        assert "backend" not in form.values()
    form.kind.setCurrentIndex(form.kind.findData("local"))
    assert not form.supervised.isChecked()
    assert "backend" not in form.values()
    form.close()


def test_mpi_editor_supports_all_modes():
    editor = MpiEditor()

    assert not hasattr(editor, "setText")

    for mode, value in (
        ("auto", "auto"),
        ("enabled", True),
        ("disabled", False),
    ):
        editor.mode.setCurrentIndex(editor.mode.findData(mode))
        assert editor.value() == value

    editor.mode.setCurrentIndex(editor.mode.findData("processes"))
    editor.processes.setValue(12)
    assert editor.value() == 12
    assert editor.detail.currentWidget() is editor.processes

    editor.mode.setCurrentIndex(editor.mode.findData("command"))
    editor.command.setText("mpirun --bind-to core")
    assert editor.value() == ["mpirun", "--bind-to", "core"]
    assert editor.detail.currentWidget() is editor.command
    for value, mode in (
        (None, "auto"), ("auto", "auto"), (True, "enabled"), (False, "disabled"),
        (8, "processes"), (["srun", "-n", "4"], "command"),
    ):
        editor.set_value(value)
        assert editor.mode.currentData() == mode
    assert editor.command.text() == "srun -n 4"
    editor.close()


def test_profile_form_defaults_to_simple_with_only_common_settings():
    form = ProfileForm()
    assert form.mode.currentData() == "simple"
    assert not form.kind.isHidden()
    assert not form.mpi.isHidden()
    assert not form.executable_dir.isHidden()
    assert form.executable_suffix.isHidden()
    assert form.mpi_warning.isHidden()

    form.kind.setCurrentIndex(form.kind.findData("ssh"))
    for field in (form.host, form.local_root, form.remote_root):
        assert not field.isHidden()
    for field in (
        form.ssh_options,
        form.remote_command,
        form.input_sync,
        form.output_sync,
    ):
        assert field.isHidden()
        assert form._ssh_form.labelForField(field).isHidden()

    form.kind.setCurrentIndex(form.kind.findData("ssh-psij"))
    assert not form.psij_backend.isHidden()
    assert form.psij_url.isHidden()
    assert form._psij_form.labelForField(form.psij_url).isHidden()
    form.mode.setCurrentIndex(form.mode.findData("expert"))
    for field in (form.executable_suffix, form.ssh_options, form.remote_command,
                  form.input_sync, form.output_sync, form.psij_url, form.mpi_warning):
        assert not field.isHidden()
    form.mpi.set_value(8)
    assert form.mpi_warning.isHidden()
    form.mode.setCurrentIndex(form.mode.findData("simple"))
    assert form.remote_command.isHidden()
    assert not form.remote_root.isHidden()
    form.mode.setCurrentIndex(form.mode.findData("expert"))
    assert not form.remote_command.isHidden()
    form.mpi.set_value("auto")
    assert not form.mpi_warning.isHidden()
    assert form.mpi_warning.isChecked()
    form.mpi_warning.setChecked(False)
    form.mpi.set_value(8)
    assert form.mpi_warning.isHidden()
    assert form.values()["mpi_warning"] is False

    form.mpi.set_value("auto")
    assert not form.mpi_warning.isHidden()
    assert not form.mpi_warning.isChecked()
    form.load(ProfileDraft("default", {"mpi": "auto"}))
    assert form.mpi_warning.isChecked()
    form.load(ProfileDraft("quiet", {"mpi": "auto", "mpi_warning": False}))
    assert not form.mpi_warning.isChecked()
    assert form.values()["mpi_warning"] is False
    form.close()


def test_simple_mode_preserves_advanced_values_when_editing_common_settings():
    form = ProfileForm()
    configured = {
        "executor": "ssh",
        "mpi": "auto",
        "mpi_warning": False,
        "executable_dir": "/opt/sprkkr",
        "executable_suffix": "_v8",
        "host": "user@cluster",
        "local_root": "/local/work",
        "remote_root": "/remote/work",
        "ssh_options": ["-p", "2222"],
        "remote_command": ["ase2sprkkr", "remote"],
        "input_sync": "never",
        "output_sync": "always",
        "psij_backend": "slurm",
        "psij_url": "ssh://batch.example",
    }
    form.load(ProfileDraft("cluster", configured))
    assert form.mode.currentData() == "simple"
    expected = {**configured, "backend": "psij"}
    assert form.values() == expected

    form.host.setText("other@cluster")
    expected = {**expected, "host": "other@cluster"}
    assert form.values() == expected
    form.mode.setCurrentIndex(form.mode.findData("expert"))
    assert form.values() == expected
    form.mode.setCurrentIndex(form.mode.findData("simple"))
    assert form.values() == expected
    form.close()


def test_supervision_selection_roundtrips_and_reaches_profile_backend():
    from ase2sprkkr.sprkkr.profile import SPRKKRProfile
    from ase2sprkkr_gui.gui.application.execution_profiles import draft_kind

    form = ProfileForm()
    assert form.supervised.text() == "KKRunner supervisor"
    for phrase in ("reconnecting", "SSH connection", "KKRunner must be installed", "project is a separate setting"):
        assert phrase in form.supervised.toolTip()
    for executor, supervised in (
        ("local", True), ("local", False),
        ("ssh", True), ("ssh", False),
    ):
        selected = "kkrunner" if supervised else "direct"
        values = {"executor": executor, "backend": selected, "host": "example.org"}
        if executor == "ssh" and supervised:
            values["psij_backend"] = "slurm"
        assert draft_kind(values) == executor
        form.load(ProfileDraft("run", values))
        assert form.kind.currentData() == executor
        assert "psij_backend" not in form.values()
        assert form.supervised.isChecked() is supervised
        assert form.values()["backend"] == selected
        assert SPRKKRProfile(
            executor=executor, backend=form.values()["backend"],
            host="example.org",
        ).backend_config.name == selected

    form.load(ProfileDraft("default", {"executor": "local"}))
    form.supervised.setChecked(True)
    assert form.values()["backend"] == "kkrunner"
    assert form.run_target_description.text() == "Run on this computer with the KKRunner supervisor."
    form.kind.setCurrentIndex(form.kind.findData("ssh"))
    assert form.supervised.isChecked()
    assert form.run_target_description.text() == "Run on another computer over SSH with the KKRunner supervisor."
    form.supervised.setChecked(False)
    assert form.values()["backend"] == "direct"
    assert form.run_target_description.text() == "Run directly on another computer connected over SSH."

    for kind in ("local", "ssh"):
        form.load(ProfileDraft("direct", {"executor": kind, "backend": "direct", "detached": True}))
        assert not form.detached.isHidden()
        assert form.detached.isChecked()
        assert form.values()["detached"] is True
        form.supervised.setChecked(True)
        assert form.detached.isHidden()
        assert "detached" not in form.values()
        form.supervised.setChecked(False)
        assert not form.detached.isHidden()
        form.detached.setChecked(False)
        assert "detached" not in form.values()
    form.load(ProfileDraft("scheduler", {"executor": "psij"}))
    assert form.detached.isHidden()
    assert "detached" not in form.values()
    form.close()
