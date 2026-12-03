from __future__ import annotations


from dataclasses import replace

from ase2sprkkr.sprkkr.profile import SPRKKRProfile

from ase2sprkkr_gui.gui.application import execution_profiles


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
        assert execution_profiles.profile_description(None).startswith(expected + " · MPI: ")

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
