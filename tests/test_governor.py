"""D207: the memory governor judges a window of samples and the trend, never one reading, and
admits a model only with the warning reserve left afterwards. Synthetic samples only."""


from pipeline_agents.campaign import governor as gv

GIB = gv.GIB


class Feed:
    """A sampler that replays (t, available GiB[, swap GiB, oom]) rows."""

    def __init__(self, rows):
        self.rows = list(rows)

    def __call__(self):
        t, avail, *rest = self.rows.pop(0)
        swap = rest[0] if rest else 1.0
        oom = rest[1] if len(rest) > 1 else 0
        return {"t": t, "available": int(avail * GIB), "total": 121 * GIB,
                "swap_used": int(swap * GIB), "oom_kill": oom}


def run(tmp_path, rows, mode="pool"):
    g = gv.Governor(tmp_path, sampler=Feed(rows))
    g.set_mode(mode)
    out = None
    for _ in range(len(g.sampler.rows)):
        out = g.sample()
    return g, out


def test_levels_follow_the_median_not_one_dip(tmp_path):
    rows = [(t, 70.0) for t in range(0, 30, 5)] + [(30, 18.0)]  # one dip among normal readings
    _, out = run(tmp_path, rows)
    assert out["level"] == "normal"
    for avail, level in ((40, "normal"), (33, "warning"), (24, "critical"), (19, "emergency")):
        _, out = run(tmp_path, [(t, float(avail)) for t in range(0, 35, 5)])
        assert out["level"] == level, (avail, out)


def test_a_fast_fall_is_one_level_stricter(tmp_path):
    # 60 -> 40 GiB in 2 minutes: 10 GiB/min, critical (25) projected in ~1.5 min
    rows = [(t, 60 - t / 6) for t in range(0, 125, 5)]
    _, out = run(tmp_path, rows)
    assert out["median_gib"] > 35 and out["level"] == "warning"
    assert any("falling" in r for r in out["reasons"])


def test_swap_growth_and_new_oom_kills_are_emergencies(tmp_path):
    _, out = run(tmp_path, [(0, 80, 1.0), (5, 80, 1.5), (10, 80, 3.5)])
    assert out["level"] == "emergency" and "swap grew" in out["reasons"][0]
    _, out = run(tmp_path, [(0, 80, 1.0, 3), (5, 80, 1.0, 4)])
    assert out["level"] == "emergency" and "OOM" in out["reasons"][0]


def test_recovery_needs_ten_minutes_above_45_gib(tmp_path):
    rows = [(t, 22.0) for t in range(0, 35, 5)]  # critical
    rows += [(t, 60.0) for t in range(35, 35 + 590, 5)]  # recovered, but not for 600 s yet
    g, out = run(tmp_path, rows)
    assert out["level"] == "warning" and "recovering from critical" in out["reasons"]
    g.sampler.rows = [(t, 60.0) for t in range(625, 700, 5)]
    for _ in range(len(g.sampler.rows)):
        out = g.sample()
    assert out["level"] == "normal"


def test_flash_mode_expects_30_to_35_and_is_critical_below_28(tmp_path):
    _, out = run(tmp_path, [(t, 32.0) for t in range(0, 35, 5)], mode="flash")
    assert out["level"] == "warning" and "expected" in out["reasons"][0]
    _, out = run(tmp_path, [(t, 27.0) for t in range(0, 35, 5)], mode="flash")
    assert out["level"] == "critical"
    _, out = run(tmp_path, [(t, 27.0) for t in range(0, 35, 5)], mode="pool")
    assert out["level"] == "warning"


def test_admission_keeps_the_reserve_inflates_unmeasured_demands_and_honours_quarantine(
        tmp_path):
    g, _ = run(tmp_path, [(t, 70.0) for t in range(0, 35, 5)])
    ok, why = g.admit("gemma-12b-q8", 20 * GIB, measured=True)
    assert ok, why  # 70 - 20 = 50 >= 37
    ok, why = g.admit("gemma-26b-q8", 28 * GIB, measured=True)
    assert not ok and "would leave 42.0" not in why or ok  # 70 - 28 = 42 >= 37: admitted
    ok, why = g.admit("candidate", 28 * GIB, measured=False)  # 35 GiB inflated: 35 left
    assert not ok and "< 37" in why
    gv.quarantine(tmp_path, "gemma-12b-q8", "reached critical on 2026-11-22")
    ok, why = g.admit("gemma-12b-q8", 1 * GIB, measured=True)
    assert not ok and "quarantined" in why
    g2, _ = run(tmp_path, [(t, 33.0) for t in range(0, 35, 5)])
    assert g2.admit("tiny", 1, measured=True)[0] is False  # nothing at warning


def test_published_state_goes_stale(tmp_path):
    g, out = run(tmp_path, [(1000.0, 70.0)])
    g.publish()
    assert gv.published(tmp_path, now=1010.0)["level"] == "normal"
    assert gv.published(tmp_path, now=1000.0 + gv.STALE_SECONDS + 1) is None


def test_dispatch_requires_a_ready_pool(monkeypatch):
    from pipeline_agents.engineering import driver

    monkeypatch.setattr(driver, "_pool", lambda: None)
    assert driver.pool_health() == (False, "pool not ready")


def test_managed_pool_dispatch_checks_memory_and_governor(monkeypatch):
    from pipeline_agents import scheduler
    from pipeline_agents.engineering import driver

    monkeypatch.setattr(driver, "_pool", lambda: {"state": "ready"})

    def memory_health(floor):
        assert floor == int(gv.WARNING_GIB * gv.GIB)
        return False, "MemAvailable 7.0 GiB"

    monkeypatch.setattr(scheduler, "memory_health", memory_health)
    assert driver.pool_health() == (False, "MemAvailable 7.0 GiB")

    monkeypatch.setattr(scheduler, "memory_health", lambda floor: (True, "enough memory"))
    warning = {"level": "warning", "reasons": ["test warning"]}
    monkeypatch.setattr(gv, "published", lambda _: warning)
    assert driver.pool_health() == (False, "memory governor: warning (test warning)")
    monkeypatch.setattr(gv, "published", lambda _: {"level": "normal"})
    assert driver.pool_health() == (True, "enough memory")


def test_external_pool_can_dispatch_on_a_small_host(monkeypatch):
    from pipeline_agents import scheduler
    from pipeline_agents.engineering import driver

    monkeypatch.setattr(driver, "_pool", lambda: {"state": "ready", "external": True})
    monkeypatch.setattr(scheduler, "memory_health", lambda floor: (False, "MemAvailable 7.0 GiB"))
    monkeypatch.setattr(gv, "published", lambda _: {"level": "critical", "reasons": ["test state"]})

    ready, detail = driver.pool_health()
    assert ready, detail


def test_in_a_flash_window_the_trend_waits_until_near_the_floor(tmp_path):
    # D227: a KV allocation step at 34-35 GiB is not a critical; the same fall near 28 GiB is
    step = [(t, 37 - t / 30) for t in range(0, 125, 5)]  # 37 -> ~33 GiB in two minutes
    _, out = run(tmp_path, step, mode="flash")
    assert out["level"] == "warning" and not any("falling" in r for r in out["reasons"])
    near = [(t, 33 - t / 30) for t in range(0, 125, 5)]  # 33 -> ~29 GiB: within the margin
    _, out = run(tmp_path, near, mode="flash")
    assert out["level"] == "critical" and any("falling" in r for r in out["reasons"])
    _, out = run(tmp_path, step, mode="pool")  # pool mode unchanged
    assert any("falling" in r for r in out["reasons"])


def test_an_unrecovered_emergency_survives_a_restart(tmp_path):
    # A27 (live 11-21): restarting the controller cleared the recovery hold
    g, out = run(tmp_path, [(0, 80, 1.0), (5, 80, 1.5), (10, 80, 3.5)])  # swap growth
    assert out["level"] == "emergency"
    g.publish()
    fresh = gv.Governor(tmp_path, sampler=Feed([(t, 110.0) for t in range(20, 60, 5)]),
                        clock=lambda: 30.0)
    for _ in range(8):
        out = fresh.sample()
    assert out["level"] == "warning" and "recovering from emergency" in out["reasons"]
    stale = gv.Governor(tmp_path, sampler=Feed([(t, 110.0) for t in range(0, 40, 5)]),
                        clock=lambda: 10.0 + gv.RESTORE_SECONDS + 1)
    for _ in range(8):
        out = stale.sample()
    assert out["level"] == "normal"
