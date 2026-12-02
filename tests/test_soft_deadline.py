"""D162: soft deadlines. A scheduler pass dispatches until its soft deadline, lets the units
in flight finish for a bounded time, and cuts (uncharged) what is still running then; the
driver gives it the time left after its replans, bounded by the pool's own deadline.

Live 2026-11-17: the cachetools driver computed its time left before a 1 h 28 min replan and
handed that value to the scheduler, which then ran 88 minutes past the deadline; the pool had
stopped 53 minutes before the driver did."""

import json
import threading
import time

import pytest
from test_scheduler import Fleet, events, setup, spec

from pipeline_agents.engineering.driver import POOL_MARGIN_SECONDS, time_window
from pipeline_agents.scheduler import STOP_MARKER, Scheduler


def test_time_window_is_the_time_left_when_the_pool_outlives_the_run():
    assert time_window(3600, 3000, None) == (3600, 3000)
    pool = {"deadline_at": 1000 + 3600 + 3000 + POOL_MARGIN_SECONDS + 10}
    assert time_window(3600, 3000, pool, now=1000) == (3600, 3000)


def test_time_window_ends_dispatch_so_work_can_finish_before_the_pool_stops():
    pool = {"deadline_at": 1000 + 4000 + POOL_MARGIN_SECONDS}  # the pool ends in 4,000 s
    assert time_window(7200, 3000, pool, now=1000) == (1000, 3000)
    assert time_window(7200, 3000, {"deadline_at": 1000 + 2000}, now=1000)[0] == 0
    assert time_window(-5, 3000, None) == (0, 2995)


def test_after_the_soft_deadline_units_in_flight_finish_and_nothing_new_starts(tmp_path):
    def slow(agent, context):
        time.sleep(2.5)

    _, s = setup(tmp_path, Fleet(on_implement=slow))
    s.submit(spec("alpha"), "complex", "manager-research")
    started = time.monotonic()
    summary = s.run(max_seconds=1, drain_seconds=60)
    assert summary["reason"] == "deadline"
    assert time.monotonic() - started < 30
    (stopped,) = events(s.store, "dispatch_stopped")
    assert json.loads(stopped["data"])["in_flight"] == ["implement:manager-research"]
    kinds = [r["kind"] for r in s.store.db.execute("SELECT kind FROM assignments")]
    assert kinds == ["implement"]  # its review did not start after the deadline
    assert s.store.task("alpha")["state"] != "running"
    assert not (tmp_path / "runtime" / STOP_MARKER).exists()


def test_units_still_running_at_the_hard_limit_are_cut_uncharged_and_resume(tmp_path):
    release, first = threading.Event(), {"blocked": False}

    def hang_once(agent, context):
        if not first["blocked"]:
            first["blocked"] = True
            release.wait(60)
            raise RuntimeError("the cut session would have ended here")

    fleet = Fleet(on_implement=hang_once)
    repo, s = setup(tmp_path, fleet)
    s.submit(spec("alpha"), "complex", "manager-research")
    started = time.monotonic()
    summary = s.run(max_seconds=1, drain_seconds=1)
    assert summary["reason"] == "deadline_cut" and time.monotonic() - started < 15
    marker = json.loads((tmp_path / "runtime" / STOP_MARKER).read_text())
    assert marker["cause"] == "deadline_cut"
    try:
        s2 = Scheduler(tmp_path / "runtime", repo, fleet, s.sandbox_factory, poll=0.02,
                       health=lambda: (True, "fixture"))  # fmt: skip
        summary = s2.run(max_seconds=60)
        assert summary["states"] == {"integrated": 1}
        task = s2.store.task("alpha")
        (recovered,) = events(s2.store, "worker_recovered")
        assert json.loads(recovered["data"])["cause"] == "deadline_cut"
        budget = s2.store.budget(task)
        assert budget["operator_stops"] == 1 and budget["infrastructure_interruptions"] == 0
        assert budget["charged_attempts"] == 1 and task["attempts"] == 2  # the cut one is free
    finally:
        release.set()


@pytest.mark.parametrize("drain", [-1, 3 * 3600])
def test_a_drain_is_bounded(tmp_path, drain):
    _, s = setup(tmp_path, Fleet())
    with pytest.raises(ValueError, match="drain"):
        s.run(max_seconds=60, drain_seconds=drain)


def test_a_run_whose_pool_ends_first_reports_pool_ending(tmp_path, monkeypatch):
    """D166: the driver stops dispatching for the pool's end, not its own: its supervisor
    restarts it on the next pool."""
    from pipeline_agents.engineering import driver

    root = tmp_path / "root"
    (root / "runtime").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    monkeypatch.setattr(driver, "_pool", lambda: {"deadline_at": time.time() + 600})
    monkeypatch.setattr(driver, "verify_finished", lambda root: {})
    monkeypatch.setattr(driver, "replan_needed", lambda obj, key: False)
    out = driver._run(root, 7200, 4, 6, "worker", False, finish=3000)
    assert out["reason"] == "pool_ending" and out["passes"] == 0
    monkeypatch.setattr(driver, "_pool", lambda: None)
    monkeypatch.setattr(driver, "scheduler", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("no pass expected with 30 s left")))
    out = driver._run(root, 30, 4, 6, "worker", False, finish=3000)
    assert out.get("reason") != "pool_ending"


def test_a_pass_cut_short_by_the_pool_ends_the_run_with_pool_ending(tmp_path, monkeypatch):
    """D170: a pass whose dispatch window was the pool's (not the run's) ends at "deadline";
    the run then reports pool_ending (its supervisor waits for the next pool) instead of
    ending as finished. Live 2026-11-18 02:49: two supervisions ended 35 minutes before a
    pool rotation with 6.7 h of their run left."""
    from pipeline_agents.engineering import driver

    root = tmp_path / "root"
    (root / "runtime").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    pool = {"deadline_at": time.time() + 3000 + POOL_MARGIN_SECONDS + 600}
    passes = []

    class Sched:
        store = None

        def run(self, max_seconds, drain_seconds):
            passes.append((max_seconds, drain_seconds))
            pool["deadline_at"] = time.time() + 3000  # the dispatch window has gone by
            return {"reason": "deadline"}

        def close(self):
            pass

    monkeypatch.setattr(driver, "_pool", lambda: pool)
    monkeypatch.setattr(driver, "scheduler", lambda *a, **k: Sched())
    monkeypatch.setattr(driver, "verify_finished", lambda root: {})
    monkeypatch.setattr(driver, "replan_needed", lambda obj, key: False)
    monkeypatch.setattr(driver, "contract_precheck", lambda root: None)
    monkeypatch.setattr(driver, "plan_freshness", lambda root: None)
    out = driver._run(root, 7200, 4, 6, "worker", False, finish=3000)
    assert out["reason"] == "pool_ending" and out["passes"] == 1
    assert len(passes) == 1 and 500 < passes[0][0] <= 600


def test_a_pass_that_ends_with_the_run_still_ends_the_run(tmp_path, monkeypatch):
    from pipeline_agents.engineering import driver

    root = tmp_path / "root"
    (root / "runtime").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    clock = {"t": 0.0}

    class Sched:
        store = None

        def run(self, max_seconds, drain_seconds):
            clock["t"] += max_seconds  # the pass used the run's whole time
            return {"reason": "deadline"}

        def close(self):
            pass

    monkeypatch.setattr(driver.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(driver, "_pool", lambda: None)
    monkeypatch.setattr(driver, "scheduler", lambda *a, **k: Sched())
    monkeypatch.setattr(driver, "verify_finished", lambda root: {})
    monkeypatch.setattr(driver, "replan_needed", lambda obj, key: False)
    monkeypatch.setattr(driver, "contract_precheck", lambda root: None)
    monkeypatch.setattr(driver, "plan_freshness", lambda root: None)
    out = driver._run(root, 3600, 4, 6, "worker", False, finish=3000)
    assert out["reason"] == "deadline" and out["passes"] == 1


def test_a_submission_made_during_the_drain_is_reviewed_when_enough_drain_is_left(tmp_path):
    """D175: the review (and gate check) of work submitted after the soft deadline may start
    while drain_review_seconds of the drain remain; new implementation never starts."""
    def slow(agent, context):
        time.sleep(1.5)

    _, s = setup(tmp_path, Fleet(on_implement=slow))
    s.drain_review_seconds = 10
    s.submit(spec("alpha"), "complex", "manager-research")
    s.submit(spec("beta"), "complex", "manager-engineering")
    summary = s.run(max_seconds=1, drain_seconds=60)
    kinds = [r["kind"] for r in s.store.db.execute("SELECT kind FROM assignments ORDER BY rowid")]
    assert kinds.count("review") >= 1 and kinds.count("implement") <= 2
    assert events(s.store, "review_started_in_drain")
    assert summary["reason"] == "deadline"


def test_no_follow_on_review_starts_when_too_little_drain_is_left(tmp_path):
    def slow(agent, context):
        time.sleep(1.5)

    _, s = setup(tmp_path, Fleet(on_implement=slow))
    s.drain_review_seconds = 3600  # more than the drain
    s.submit(spec("alpha"), "complex", "manager-research")
    s.run(max_seconds=1, drain_seconds=60)
    kinds = [r["kind"] for r in s.store.db.execute("SELECT kind FROM assignments")]
    assert kinds == ["implement"] and not events(s.store, "review_started_in_drain")
