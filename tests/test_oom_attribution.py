"""Fault injection for OOM attribution (Q8): fake /proc/vmstat and cgroup trees."""

from pipeline_agents.oom_attribution import classify, limited_non_container_units, snapshot


class Host:
    def __init__(self, tmp):
        self.vm = tmp / "vmstat"
        self.slice = tmp / "system.slice"
        self.slice.mkdir()
        self.set(vm=6, oom=6, kill=6)

    def set(self, vm, oom=None, kill=None, events=True):
        self.vm.write_text(f"nr_free_pages 1\noom_kill {vm}\n")
        ev = self.slice / "memory.events"
        if events:
            ev.write_text(f"low 0\nhigh 0\nmax 237\noom {oom}\noom_kill {kill}\n")
        elif ev.exists():
            ev.unlink()

    def unit(self, name, limit):
        d = self.slice / name
        d.mkdir()
        (d / "memory.max").write_text(f"{limit}\n")

    def snap(self):
        return snapshot(self.vm, self.slice)


def test_no_oom(tmp_path):
    h = Host(tmp_path)
    a = h.snap()
    assert classify(a, h.snap(), h.slice)[0] == "none"


def test_container_limit_kill_is_local(tmp_path):
    h = Host(tmp_path)
    h.unit("docker-" + "a" * 64 + ".scope", 536870912)  # a live sandbox with a cap
    h.unit("ollama.service", "max")
    a = h.snap()
    h.set(vm=7, oom=7, kill=7)
    verdict, detail = classify(a, h.snap(), h.slice)
    assert verdict == "container_local" and detail["slice_kill_delta"] == 1


def test_global_oom_outside_slice_is_host(tmp_path):
    h = Host(tmp_path)
    a = h.snap()
    h.set(vm=7, oom=6, kill=6)  # victim in user.slice (e.g. a model server)
    assert classify(a, h.snap(), h.slice)[0] == "host"


def test_global_oom_of_a_slice_service_is_not_local(tmp_path):
    h = Host(tmp_path)
    a = h.snap()
    h.set(vm=7, oom=6, kill=7)  # killed inside the slice but no limit was hit
    assert classify(a, h.snap(), h.slice)[0] == "ambiguous"


def test_mixed_events_fail_safe(tmp_path):
    h = Host(tmp_path)
    a = h.snap()
    h.set(vm=9, oom=7, kill=7)  # one container kill plus two kills elsewhere
    assert classify(a, h.snap(), h.slice)[0] == "ambiguous"


def test_unreadable_or_reset_counters_fail_safe(tmp_path):
    h = Host(tmp_path)
    a = h.snap()
    h.set(vm=7, events=False)
    assert classify(a, h.snap(), h.slice)[0] == "ambiguous"
    h.set(vm=7, oom=1, kill=1)  # counters went backwards
    assert classify(a, h.snap(), h.slice)[0] == "ambiguous"


def test_limited_non_container_unit_disables_local_attribution(tmp_path):
    h = Host(tmp_path)
    h.unit("some-capped.service", 1073741824)
    assert limited_non_container_units(h.slice) == ["some-capped.service"]
    a = h.snap()
    h.set(vm=7, oom=7, kill=7)
    assert classify(a, h.snap(), h.slice)[0] == "ambiguous"


def test_pool_guard_breach_uses_attribution(tmp_path, monkeypatch):
    """The live guard: a container-limit kill is recorded and does not stop the pool;
    a host kill stops it; so does exceeding the per-session container-OOM cap."""
    from pipeline_agents import oom_attribution, pool_runtime

    h = Host(tmp_path)
    monkeypatch.setattr(oom_attribution, "VMSTAT", h.vm)
    monkeypatch.setattr(oom_attribution, "CGROUP_SLICE", h.slice)
    monkeypatch.setattr(oom_attribution.snapshot, "__defaults__", (h.vm, h.slice))
    monkeypatch.setattr(oom_attribution.classify, "__defaults__", (h.slice,))
    gib = pool_runtime.GIB
    state = {"vm": 6}
    monkeypatch.setattr(pool_runtime, "meminfo",
                        lambda: {"available": 90 * gib, "swap_used": 0, "total": 121 * gib})
    monkeypatch.setattr(pool_runtime, "oom_kills", lambda: state["vm"])
    session = tmp_path / "session"
    session.mkdir()
    guard = pool_runtime._Guard(session, [], (1, 1), 60, None, 0)
    guard.baseline = {"available": 90 * gib, "swap_used": 0, "oom_kill": 6}
    guard.min_available = 90 * gib
    guard.oom_snap, guard.container_ooms = oom_attribution.snapshot(), 0

    state["vm"] = 7
    h.set(vm=7, oom=7, kill=7)
    assert guard.breach() is None
    assert guard.status["events"][-1]["kind"] == "container_oom"
    state["vm"] = 8
    h.set(vm=8, oom=7, kill=7)  # next kill is outside the slice: host
    assert guard.breach() == "kernel_oom"

    guard.baseline["oom_kill"], guard.oom_snap = 8, oom_attribution.snapshot()
    guard.container_ooms = pool_runtime.MAX_CONTAINER_OOMS
    state["vm"] = 9
    h.set(vm=9, oom=8, kill=8)
    assert guard.breach() == "kernel_oom"  # cap reached: fail safe
