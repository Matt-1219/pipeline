"""Sandbox resource limits fit the host (no Docker needed)."""

from pipeline_agents import sandbox


def test_cpu_limit_never_exceeds_the_hosts_cpus(monkeypatch):
    # Docker refuses `--cpus` above the host's CPU count: on a 2-CPU CI runner every sandbox
    # run that asked for 4 failed before any test ran.
    monkeypatch.setattr(sandbox.os, "cpu_count", lambda: 2)
    assert sandbox.cpu_limit(4) == "2"
    assert sandbox.cpu_limit(1) == "1"
    monkeypatch.setattr(sandbox.os, "cpu_count", lambda: 64)
    assert sandbox.cpu_limit(4) == "4"
    monkeypatch.setattr(sandbox.os, "cpu_count", lambda: None)
    assert sandbox.cpu_limit(4) == "1"
