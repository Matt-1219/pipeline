"""D165: long-duration observability: heartbeat, bounded sampling, model health (slow is not
stalled), root states, and the operator summary. Synthetic samples and roots only."""

import json
import os
import time

from pipeline_agents.engineering import driver
from pipeline_agents.engineering.monitor import (
    MODEL_STALL_SECONDS,
    Heartbeat,
    load_samples,
    model_health,
    read_heartbeat,
    root_state,
    run_monitor,
    summary,
    utilization,
)
from pipeline_agents.engineering.supervise import record


def _samples(slots_by_t, predicted_by_t, server="manager", start=1000.0, step=60.0):
    out = []
    for i, (slots, predicted) in enumerate(zip(slots_by_t, predicted_by_t, strict=True)):
        out.append({"t": start + i * step, "pool": {"state": "ready"}, "avail_mib": 70000 - i,
                    "swap_used_mib": 457 + i, "oom_kills": 7,
                    "servers": {server: {"slots": slots, "predicted": predicted,
                                         "deferred": 1 if i % 2 else 0}}})  # fmt: skip
    return out


def _busy(decoded):
    return [{"id": 0, "processing": True, "decoded": decoded}, {"id": 1, "processing": False,
                                                                 "decoded": 0}]


def test_a_slow_model_is_working_and_a_frozen_one_is_unresponsive():
    n = MODEL_STALL_SECONDS // 60 + 1
    decoding = _samples([_busy(i * 30) for i in range(n)], [100.0 + i * 30 for i in range(n)])
    assert model_health(decoding, "manager") == "slow"  # 0.5 tok/s: slow, not stalled
    fast = _samples([_busy(i * 600) for i in range(n)], [100.0 + i * 600 for i in range(n)])
    assert model_health(fast, "manager") == "working"
    frozen = _samples([_busy(400)] * n, [500.0] * n)
    assert model_health(frozen, "manager") == "unresponsive"
    prefill = _samples([_busy(0)] * (n - 1) + [_busy(5)], [500.0] * (n - 1) + [505.0])
    assert model_health(prefill, "manager") != "unresponsive"  # a long prompt, then tokens
    idle = _samples([[{"id": 0, "processing": False, "decoded": 0}]] * n, [500.0] * n)
    assert model_health(idle, "manager") == "idle"
    assert model_health(frozen[:3], "manager") == "unknown"  # too short a window


def test_utilization_counts_busy_time_tokens_across_restarts_and_the_host():
    rows = _samples([_busy(1), [{"id": 0, "processing": False, "decoded": 0}], _busy(2),
                     _busy(3)], [100.0, 150.0, 20.0, 80.0])  # restart between 2 and 3
    u = utilization(rows)
    s = u["servers"]["manager"]
    assert s["busy"] == 0.75 and s["all_slots"] == 0 and s["tokens"] == 50 + 20 + 60
    assert u["host"] == {"min_avail_mib": 69997, "max_swap_mib": 460, "swap_growth_mib": 3,
                         "oom_kills": 0, "min_disk_free_gib": None, "disk_used_gib": None}


def test_the_monitor_is_bounded_and_stops_on_request(tmp_path):
    out = tmp_path / "monitor"
    calls = []

    def sleep(seconds):
        calls.append(seconds)
        if len(calls) == 2:
            (out / "STOP").write_text("")

    n = run_monitor(out, tmp_path / "no-pool", 3600, every=60, sleep=sleep)
    assert n == 2
    rows = load_samples(out)
    assert len(rows) == 2 and rows[0]["pool"] is None and "avail_mib" in rows[0]
    assert rows[0]["disk_free_gib"] > 0
    with open(next(out.glob("samples-*.jsonl")), "a") as fh:
        fh.write('{"t": 1')  # a line cut by a crash is skipped
    assert len(load_samples(out)) == 2


def test_heartbeat_records_the_phase(tmp_path):
    hb = Heartbeat(tmp_path, every=0.05).start()
    hb.phase("replanning x")
    time.sleep(0.15)
    beat = read_heartbeat(tmp_path)
    assert beat["phase"] == "replanning x" and beat["pid"] == os.getpid()
    hb.stop()
    assert read_heartbeat(tmp_path)["phase"] == "ended"


def _root(tmp_path, *goals):
    root = tmp_path / "root"
    (root / "goals").mkdir(parents=True)
    (root / "runtime").mkdir()
    (root / "engineering.json").write_text("{}")
    for i, key in enumerate(goals):
        path = root / "goals" / f"{key}.json"
        path.write_text(json.dumps({"key": key}))
        os.utime(path, (1000 + i, 1000 + i))
    return root


def test_root_states_tell_waiting_for_the_operator_from_idle_and_not_running(tmp_path):
    root = _root(tmp_path, "a", "b")
    assert root_state(root)[0] == "not running"
    record(root, "start", attempt=1, pid=os.getpid(), seconds=60)  # "alive": this process
    Heartbeat(root).write()
    assert root_state(root) == ("waiting", "idle poll; queued: a, b")
    obj = driver.objectives(root)
    for key in ("a", "b"):
        obj.create(key, key)
    obj.park("a", "spent", {})
    obj.db.execute("UPDATE objectives SET state='done' WHERE key='b'")
    obj.close()
    assert root_state(root) == ("waiting", "operator: parked a")
    beat = json.loads((root / "runtime" / "heartbeat.json").read_text())
    beat["time"] -= 3600
    (root / "runtime" / "heartbeat.json").write_text(json.dumps(beat))
    state, detail = root_state(root)
    assert state == "stalled" and "heartbeat" in detail


def test_the_summary_reports_verifications_parkings_and_utilization(tmp_path):
    root = _root(tmp_path, "a", "b")
    obj = driver.objectives(root)
    for key in ("a", "b"):
        obj.create(key, key)
    obj.set_acceptance("a", "def test_x():\n    pass\n", "base")
    obj.record_verification("a", "c0ffee" * 6, {"verified": True})
    obj.park("b", "replan limit 1 reached; automatic recovery is spent", {})
    obj.close()
    mon = tmp_path / "monitor"
    mon.mkdir()
    now = time.time()
    rows = _samples([_busy(i) for i in range(4)], [10.0, 20.0, 30.0, 40.0], start=now - 300)
    (mon / "samples-x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = summary([root], now - 3600, mon, now=now)
    assert "VERIFIED: a at c0ffeec0ffee" in text
    assert "b [parked]: replan limit 1 reached" in text
    assert "verified objectives 1" in text and "parked 1" in text
    assert "manager: busy 100% (idle 0%)" in text and "30 tokens" in text


def test_the_summary_reports_goal_supply_and_provenance(tmp_path):
    """D173/D177: admissions by provenance, the reserve, automatic rounds."""
    import json as _json
    import time as _time

    from pipeline_agents.engineering import monitor as m
    from pipeline_agents.engineering import supply

    root = tmp_path / "runs" / "r1"
    (root / "goals").mkdir(parents=True)
    supply._append(tmp_path, {"event": "done", "id": "1", "key": "k", "root": "r1",
                              "provenance": "automatic"})
    auto = tmp_path / "runs" / "goalgen" / "20261118T170000-auto-r1"
    auto.mkdir(parents=True)
    (auto / "auto-round.json").write_text(_json.dumps({"reserved": ["a", "b"]}))
    lines = m.supply_lines([root], _time.time() - 60)
    assert "- admitted from the reserve: automatic 1" in lines
    assert "- automatic generation rounds finished: 1, goals reserved by them: 2" in lines
    (root / "goals" / "k.json").write_text(_json.dumps({"key": "k", "generated": {
        "proposer": "x", "provenance": "flash-operator"}}))
    assert m._provenance(root, "k") == "flash-operator" and m._provenance(root, "z") == \
        "unrecorded"
