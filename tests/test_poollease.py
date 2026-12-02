"""D204: pool leases and drains. A planned pool stop can no longer cut model work, and a planning
attempt lost to an unavailable pool is retried instead of failing the goal (the reproduction of
2026-11-20 03:34, tinydb-group-by). Real processes and file locks; no models."""

import json
import os
import subprocess
import sys
import time

import pytest

from pipeline_agents.contracts import InfrastructureFailure
from pipeline_agents.engineering import driver, poollease

HOLD = r"""
import sys, time
from pipeline_agents.engineering import poollease
with poollease.lease(sys.argv[1], "planning g", root="r"):
    print("held", flush=True)
    time.sleep(float(sys.argv[2]))
"""


def _holder(pool, seconds):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.Popen([sys.executable, "-c", HOLD, str(pool), str(seconds)],
                            stdout=subprocess.PIPE, text=True, env=env)  # fmt: skip
    assert proc.stdout.readline().strip() == "held"
    return proc


def test_a_lease_held_by_another_process_is_live_and_blocks_a_drain(tmp_path):
    proc = _holder(tmp_path, 30)
    try:
        live = poollease.active(tmp_path)
        assert [x["what"] for x in live] == ["planning g"] and live[0]["pid"] == proc.pid
        poollease.begin_drain(tmp_path, "strategic window")
        assert poollease.wait_drained(tmp_path, timeout=0.2, poll=0.05)  # still held
    finally:
        proc.kill()
        proc.wait()


def test_a_dead_holders_lease_is_stale_and_removed(tmp_path):
    proc = _holder(tmp_path, 30)
    proc.kill()  # SIGKILL: no cleanup ran, the file stays, the kernel released the lock
    proc.wait()
    files = list((tmp_path / "leases").glob("*.json"))
    assert len(files) == 1
    os.utime(files[0], (time.time() - 60, time.time() - 60))
    assert poollease.active(tmp_path) == [] and not files[0].exists()


def test_a_young_unlocked_lease_file_counts_as_live(tmp_path):
    # a holder between its O_EXCL create and its flock must not be removed by a status listing
    (tmp_path / "leases").mkdir()
    (tmp_path / "leases" / "1-ab.json").write_text("")
    assert poollease.active(tmp_path)[0]["nascent"] is True


def test_no_lease_is_granted_while_draining_and_one_is_after(tmp_path):
    poollease.begin_drain(tmp_path, "study block")
    with pytest.raises(poollease.PoolDraining), poollease.lease(tmp_path, "scheduler pass"):
        pass
    assert poollease.active(tmp_path) == []
    poollease.end_drain(tmp_path)
    with poollease.lease(tmp_path, "scheduler pass") as path:
        assert path.exists() and poollease.active(tmp_path)
    assert not path.exists() and poollease.active(tmp_path) == []


def test_a_drain_that_begins_after_the_check_is_still_seen(tmp_path, monkeypatch):
    # the ordering rule: the holder checks DRAINING again after creating its lease
    calls = []
    real = poollease.draining

    def racing(pool):
        calls.append(1)
        if len(calls) == 1:
            out = real(pool)
            poollease.begin_drain(pool, "strategic window")  # the drainer acts in between
            return out
        return real(pool)

    monkeypatch.setattr(poollease, "draining", racing)
    with pytest.raises(poollease.PoolDraining), poollease.lease(tmp_path, "planning g"):
        pytest.fail("the work must not start")
    assert list((tmp_path / "leases").glob("*.json")) == []


def _root(tmp_path, *keys):
    root = tmp_path / "root"
    (root / "goals").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    for i, key in enumerate(keys):
        path = root / "goals" / f"{key}.json"
        path.write_text(json.dumps({"key": key}))
        os.utime(path, (1000 + i, 1000 + i))
    return root


def test_reproduction_connection_refused_while_the_pool_is_down_is_not_a_goal_failure(
        tmp_path, monkeypatch):
    """2026-11-20 03:34: the planner of tinydb-group-by hit "connection refused" because the
    session had stopped the pool for strategic window 1; the goal was recorded as failed."""
    root = _root(tmp_path, "tinydb-group-by")

    def refused(root, key, log=print):
        raise InfrastructureFailure("model server unreachable: <urlopen error [Errno 111] "
                                    "Connection refused>")

    monkeypatch.setattr(driver, "plan_objective", refused)
    assert driver.plan_queued(root, "tinydb-group-by", log=lambda m: None) is False
    plans = root / "plans" / "tinydb-group-by"
    assert not (plans / "queue-failed.json").exists()
    assert len(json.loads((plans / "infra-retries.json").read_text())) == 1
    assert driver.queued_goals(root) == ["tinydb-group-by"]  # still queued for the next pool


def test_infrastructure_retries_are_bounded_and_then_recorded_as_such(tmp_path, monkeypatch):
    root = _root(tmp_path, "g")
    monkeypatch.setattr(driver, "plan_objective", lambda root, key, log=print: (_ for _ in ()
                        ).throw(InfrastructureFailure("model server unreachable")))
    results = [driver.plan_queued(root, "g", log=lambda m: None)
               for _ in range(driver.MAX_PLAN_INFRA_RETRIES)]
    assert results == [False] * (driver.MAX_PLAN_INFRA_RETRIES - 1) + [True]
    failed = json.loads((root / "plans/g/queue-failed.json").read_text())
    assert failed["class"] == "infrastructure" and "lost to pool" in failed["error"]
    assert driver.queued_goals(root) == []


def test_a_task_failure_is_final_and_classed_as_task(tmp_path, monkeypatch):
    root = _root(tmp_path, "g")

    def broken(root, key, log=print):
        raise ValueError("bad goal")

    monkeypatch.setattr(driver, "plan_objective", broken)
    assert driver.plan_queued(root, "g") is True
    assert json.loads((root / "plans/g/queue-failed.json").read_text())["class"] == "task"


def test_failure_classes():
    assert driver.failure_class(InfrastructureFailure("x")) == "infrastructure"
    assert driver.failure_class(poollease.PoolDraining("x")) == "infrastructure"
    assert driver.failure_class(RuntimeError("pool host is not ready")) == "infrastructure"
    assert driver.failure_class(ConnectionRefusedError()) == "infrastructure"
    assert driver.failure_class(RuntimeError("plan review rejected")) == "task"


def test_a_driver_meeting_a_drain_does_not_plan_and_waits_for_the_next_pool(tmp_path,
                                                                             monkeypatch):
    from pipeline_agents import topology

    root = _root(tmp_path, "g")
    planned = []
    monkeypatch.setattr(driver, "plan_objective",
                        lambda root, key, log=print: planned.append(key))
    monkeypatch.setattr(driver, "verify_finished", lambda root: {})
    monkeypatch.setattr(driver, "PLAN_MIN_SECONDS", 0)
    poollease.begin_drain(topology.POOL_STATE, "strategic window")
    out = driver._run(root, 7200, 4, 6, "worker", False, idle=True)
    assert out["reason"] == "pool_drain" and planned == []  # D214: exit 77, after the drain
    assert driver.queued_goals(root) == ["g"]
    assert not (root / "plans" / "g" / "infra-retries.json").exists()  # refused, not lost


# ---- the session drains before a planned stop


def _session(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.dirname(__file__))
    from test_unattended import Fake
    from test_unattended import _root as uroot

    from pipeline_agents.engineering import unattended

    roots = [uroot(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, strategic=1.0)
    started = []
    s._start_window = lambda reason: started.append(reason)
    monkeypatch.setattr(unattended, "DRAIN_MAX_SECONDS", 3600)
    return s, started, unattended


def test_a_window_waits_for_live_leases_and_opens_once_drained(tmp_path, monkeypatch):
    s, started, _ = _session(tmp_path, monkeypatch)
    proc = _holder(s.pool_state, 30)
    try:
        s._begin_drain("strategic", "2 open message(s) for Flash")
        assert started == [] and poollease.draining(s.pool_state)
        s._drain_step(time.time())
        assert started == []  # still held: the window waits, the work is not cut
    finally:
        proc.terminate()  # the work finishes; its lease is released
        proc.wait()
    s._drain_step(time.time())
    assert started == ["2 open message(s) for Flash"] and s.drain_pending is None
    kinds = [json.loads(x)["event"] for x in (s.dir / "events.jsonl").read_text().splitlines()]
    assert "pool_drain_wait" in kinds and "pool_drained" in kinds


def test_a_drain_that_does_not_complete_is_abandoned_and_the_pool_takes_work_again(
        tmp_path, monkeypatch):
    s, started, un = _session(tmp_path, monkeypatch)
    monkeypatch.setattr(un, "DRAIN_MAX_SECONDS", 0)
    proc = _holder(s.pool_state, 30)
    try:
        s._begin_drain("strategic", "scheduled strategic review")
        assert started == [] and s.drain_pending is None
        assert poollease.draining(s.pool_state) is None  # new work is admitted again
        assert s.drain_abandoned_at > 0
    finally:
        proc.kill()
        proc.wait()


def test_a_new_pool_clears_a_stale_drain(tmp_path, monkeypatch):
    s, _, _ = _session(tmp_path, monkeypatch)
    poollease.begin_drain(s.pool_state, "left by a crashed session")
    s.start_pool()
    try:
        assert poollease.draining(s.pool_state) is None
        assert s.pool_ready(timeout=20)  # the fake pool is up before it is asked to stop
    finally:
        s.stop_pool()
