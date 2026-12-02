"""D157: a run root is a queue of goals; an idle driver plans the next one. The planner and
the scheduler are fakes: these tests show the loop's control flow, never model ability."""

import json
import os
import threading
import time

from pipeline_agents.engineering import driver


def root_with_goals(tmp_path, *keys):
    root = tmp_path / "root"
    (root / "goals").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    for i, key in enumerate(keys):
        path = root / "goals" / f"{key}.json"
        path.write_text(json.dumps({"key": key}))
        os.utime(path, (1000 + i, 1000 + i))  # recording order
    return root


def test_queued_goals_are_the_unplanned_ones_oldest_first(tmp_path):
    root = root_with_goals(tmp_path, "b-first", "a-second", "planned", "failed", "adopted")
    (root / "plans" / "planned").mkdir(parents=True)
    (root / "plans" / "planned" / "outcome.json").write_text("{}")
    (root / "plans" / "failed").mkdir(parents=True)
    (root / "plans" / "failed" / "queue-failed.json").write_text("{}")
    obj = driver.objectives(root)
    obj.create("adopted", "t")
    obj.close()
    assert driver.queued_goals(root) == ["b-first", "a-second"]
    held = driver._planning_lock(root, "b-first")
    try:
        assert driver.queued_goals(root) == ["a-second"]  # being planned elsewhere
    finally:
        held.close()
    (root / "engineering.json").write_text(json.dumps({"auto_plan": False}))
    assert driver.queued_goals(root) == []


def test_planning_failures_leave_the_queue_and_a_missing_pool_stops_the_run(tmp_path, monkeypatch):
    root = root_with_goals(tmp_path, "g")

    def gone(root, key, log=print):
        raise RuntimeError("pool host is not ready")

    monkeypatch.setattr(driver, "plan_objective", gone)
    assert driver.plan_queued(root, "g") is False and driver.queued_goals(root) == ["g"]

    def broken(root, key, log=print):
        raise ValueError("bad goal")

    monkeypatch.setattr(driver, "plan_objective", broken)
    assert driver.plan_queued(root, "g") is True
    assert "bad goal" in json.loads((root / "plans/g/queue-failed.json").read_text())["error"]
    assert driver.queued_goals(root) == []


class FakeScheduler:
    def __init__(self, runs):
        self.runs, self.store = runs, None

    def run(self, max_seconds, drain_seconds=0):
        self.runs.append(max_seconds)
        return {"reason": "complete"}

    def close(self):
        pass


def fake_loop(monkeypatch, planned):
    runs = []
    monkeypatch.setattr(driver, "scheduler", lambda *a, **k: FakeScheduler(runs))
    monkeypatch.setattr(driver, "verify_finished", lambda root: {})
    monkeypatch.setattr(driver, "contract_precheck", lambda root: None)
    monkeypatch.setattr(driver, "plan_freshness", lambda root: None)
    monkeypatch.setattr(driver, "replan_needed", lambda obj, key: False)

    def plan(root, key, log=print):
        planned.append(key)
        (root / "plans" / key).mkdir(parents=True, exist_ok=True)
        (root / "plans" / key / "outcome.json").write_text(json.dumps({"approved": False}))
        return {"approved": False}

    monkeypatch.setattr(driver, "plan_objective", plan)
    return runs


def test_an_idle_run_plans_each_queued_goal_in_turn_then_stops(tmp_path, monkeypatch):
    root = root_with_goals(tmp_path, "first", "second")
    planned = []
    fake_loop(monkeypatch, planned)
    monkeypatch.setattr(driver, "PLAN_MIN_SECONDS", 0)
    driver._run(root, 3600, 4, 6, "worker", False)
    assert planned == ["first", "second"]


def test_with_idle_the_run_waits_for_a_goal_recorded_later(tmp_path, monkeypatch):
    root = root_with_goals(tmp_path)
    planned = []
    fake_loop(monkeypatch, planned)
    monkeypatch.setattr(driver, "PLAN_MIN_SECONDS", 0)
    sleeps = []
    real_sleep = time.sleep

    def sleep(seconds):
        # only the driver's idle wait counts (D269 tick, 11-26: another thread's 1 ms sleep in
        # the same process took the first slot and the test failed intermittently)
        if threading.current_thread() is not threading.main_thread() or seconds < 1:
            return real_sleep(min(seconds, 0.01))
        sleeps.append(seconds)
        if len(sleeps) == 1:  # a goal arrives while the driver waits
            (root / "goals" / "late.json").write_text("{}")
        else:
            raise SystemExit  # end the test run
    monkeypatch.setattr(time, "sleep", sleep)
    try:
        driver._run(root, 3600, 4, 6, "worker", False, idle=True)
    except SystemExit:
        pass
    assert planned == ["late"] and len(sleeps) == 2


def test_fleet_keeps_open_work_and_counts_settled_objectives(monkeypatch, tmp_path):
    lines = ["RUN r", "supervision: driver pid 1 running (start 1, code pin, ends ...)",
             "plan x: approved=True round=1 items=2", "queued goals (planned when ...): g2",
             "objective old [done]: 2 integrated", "  - a [integrated]",
             "  verification at abc: verified=True", "objective cur [active]: 1 submitted",
             "  - b [submitted]", "  in flight: b implement by w for 9 s",
             "tasks: 1 running"]  # fmt: skip
    monkeypatch.setattr(driver, "status", lambda root: "\n".join(lines))
    shown = driver.fleet([tmp_path]).splitlines()
    assert shown == ["RUN r", lines[1], lines[3], lines[7], lines[9],
                     "(1 objective(s) done or abandoned)"]


def test_a_queued_goal_met_while_the_pool_is_gone_ends_the_run_for_the_next_pool(
        tmp_path, monkeypatch):
    """D166: an idle driver whose planning finds no pool exits for the next pool (76), so its
    supervisor waits instead of ending the supervision."""
    root = root_with_goals(tmp_path, "g")
    planned = []
    fake_loop(monkeypatch, planned)

    def gone(root, key, log=print):
        raise RuntimeError("pool host is not ready")

    monkeypatch.setattr(driver, "plan_objective", gone)
    monkeypatch.setattr(driver, "_pool", lambda: None)
    out = driver._run(root, 7200, 4, 6, "worker", False, idle=True)
    assert out["reason"] == "pool_ending" and driver.queued_goals(root) == ["g"]
