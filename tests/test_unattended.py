"""D166: an unattended session owns the pool, the supervisors and the monitor for one window:
preflight, readiness, bounded pool restarts, stop requests, ordered shutdown. The pool host
and the supervisors are small fake processes (no models)."""

import json
import os
import sys
import time

from pipeline_agents.engineering.unattended import Session, parse_until

FAKE_POOL = r"""
import json, os, sys, time
state, seconds = sys.argv[1], float(sys.argv[2])
os.makedirs(state, exist_ok=True)
def write(**kw):
    tmp = os.path.join(state, "pool.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(kw, fh)
    os.replace(tmp, os.path.join(state, "pool.json"))
try:
    os.unlink(os.path.join(state, "STOP"))
except FileNotFoundError:
    pass
write(state="ready", pid=os.getpid(), deadline_at=time.time() + seconds)
if os.path.exists(os.path.join(state, "crash-once")):
    os.unlink(os.path.join(state, "crash-once"))
    time.sleep(0.3)
    sys.exit(1)
end = time.time() + seconds
while time.time() < end and not os.path.exists(os.path.join(state, "STOP")):
    time.sleep(0.05)
done = time.time() >= end
write(state="stopped", pid=os.getpid(), final={"reason": "deadline" if done else "stopped"})
"""


class Fake(Session):
    def __init__(self, tmp_path, roots, until, supervisor="import time; time.sleep(1.0)", **kw):
        super().__init__(tmp_path / "main", roots, until, finish=5, poll=0.1,
                         pool_state=tmp_path / "main" / "runs" / "pool-host",
                         sessions=tmp_path / "sessions", monitor=False, **kw)  # fmt: skip
        self.supervisor = supervisor

    def pool_command(self, seconds):
        return [sys.executable, "-c", FAKE_POOL, str(self.pool_state), str(min(seconds, 600))]

    def supervisor_command(self, root, seconds):
        return [sys.executable, "-c", self.supervisor]

    def preflight(self):
        problems = super().preflight()
        return [p for p in problems if not any(w in p for w in ("memory", "disk", "runtimes"))]


def _root(tmp_path, name, pinned=True):
    main = tmp_path / "main"
    (main / "runs").mkdir(parents=True, exist_ok=True)
    root = main / "runs" / name
    (root / "runtime").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    if pinned:
        code = tmp_path / f"pin-{name}"
        (code / "src").mkdir(parents=True)
        (code / "runs").symlink_to(main / "runs")
        (root / "runtime" / "code-pin").write_text(str(code))
    return root


def events(session):
    return [json.loads(x)["event"] for x in (session.dir / "events.jsonl").read_text().splitlines()]


def test_a_session_starts_the_pool_then_the_supervisors_and_stops_the_pool_last(tmp_path):
    roots = [_root(tmp_path, "a"), _root(tmp_path, "b")]
    s = Fake(tmp_path, roots, time.time() + 3600)
    out = s.run()
    assert out["state"] == "ended" and out["why"] == "every supervision ended"
    seen = events(s)
    assert seen.index("pool_ready") < seen.index("supervisor_started")
    assert seen.index("supervisor_ended") < seen.index("pool_stopped") < seen.index("ended")
    record = json.loads((s.pool_state / "pool.json").read_text())
    assert record["state"] == "stopped"
    assert (s.dir / "summary.md").exists()
    assert json.loads((s.dir / "session.json").read_text())["state"] == "ended"


def test_a_pool_that_dies_early_is_restarted_bounded(tmp_path):
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, supervisor="import time; time.sleep(3)")
    s.pool_state.mkdir(parents=True)
    (s.pool_state / "crash-once").write_text("")
    s.sleep = lambda seconds: time.sleep(min(seconds, 0.1))
    out = s.run()
    assert out["pool_restarts"] == 1 and out["pool_starts"] == 2
    assert "pool_restart" in events(s)


def test_a_stop_file_stops_the_supervisors_and_then_the_pool(tmp_path):
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, supervisor="import time; time.sleep(60)")
    original = s.save

    def save():
        original()
        if s.supervisors and not (s.dir / "STOP").exists():
            (s.dir / "STOP").write_text("operator")

    s.save = save
    started = time.time()
    out = s.run()
    assert out["why"] == "STOP file" and time.time() - started < 30
    seen = events(s)
    assert seen.index("stopping") < seen.index("supervisor_ended") < seen.index("pool_stopped")


def test_preflight_refuses_unpinned_roots_long_sessions_and_a_running_pool(tmp_path):
    unpinned = _root(tmp_path, "a", pinned=False)
    s = Fake(tmp_path, [unpinned], time.time() + 3600)
    assert any("no code pin" in p for p in s.preflight())
    long = Fake(tmp_path, [_root(tmp_path, "b")], time.time() + 72 * 3600)
    assert any("authorization" in p for p in long.preflight())
    long.authorization = "operator approval for the 72 h test, scope note of 2026-11-24"
    assert not long.preflight()
    long.pool_state.mkdir(parents=True, exist_ok=True)
    (long.pool_state / "pool.json").write_text(json.dumps({"state": "ready",
                                                           "pid": os.getpid()}))
    assert any("already running" in p for p in long.preflight())
    out = s.run()
    assert out["state"] == "refused" and "pool_started" not in events(s)


def test_parse_until():
    now = time.mktime((2026, 11, 17, 20, 0, 0, 0, 0, -1))
    assert parse_until("21:30", now) == now + 5400
    assert parse_until("09:30", now) == now + 13.5 * 3600  # the next 09:30
    assert parse_until("2026-11-18 09:30", now) == now + 13.5 * 3600


def test_a_pool_that_reaches_its_own_deadline_is_replaced_without_counting(tmp_path):
    """D166: a pool lives at most 12 h; a longer session rotates it."""
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, supervisor="import time; time.sleep(4)")
    s.pool_command = lambda seconds: [sys.executable, "-c", FAKE_POOL, str(s.pool_state), "1.5"]
    out = s.run()
    assert out["pool_restarts"] == 0 and out["pool_starts"] >= 2
    assert "pool_rotation" in events(s)


def test_an_unresponsive_model_gets_a_clean_pool_restart_under_stopped_supervisors(tmp_path):
    """D166: stop the supervisors (uncharged), restart the pool, start them again."""
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, supervisor="import time; time.sleep(2)")
    calls = {"n": 0}

    def health():
        calls["n"] += 1
        return {"manager": "unresponsive" if calls["n"] == 3 else "working"}

    s.health = health
    out = s.run()
    seen = events(s)
    assert out["pool_restarts"] == 1 and out["pool_starts"] == 2
    i = seen.index("maintenance")
    assert seen[i + 1] == "stopping" and "pool_stopped" in seen[i:]
    assert seen.count("supervisor_started") == 2


def test_a_session_ends_gracefully_when_the_disk_runs_low(tmp_path):
    """D166 resource limit: stop the supervisors, then the pool, before the disk fills."""
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, supervisor="import time; time.sleep(60)")
    free = iter([500.0, 500.0, 5.0])
    s.disk_free_gib = lambda: next(free, 5.0)
    out = s.run()
    assert out["why"].startswith("disk") and "stopping" in events(s)


def test_a_drained_session_rotates_its_pool_early(tmp_path):
    """D166: every driver waits for the next pool: start it now, not at the deadline."""
    from pipeline_agents.engineering.supervise import record

    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, supervisor="import time; time.sleep(3)")
    s.finish = 600  # the fake pool lives 600 s: within finish + 900

    original = s.start_pool

    def start_pool():
        original()
        if s.pool_starts == 1:
            time.sleep(0.05)
            record(roots[0], "pool_rotation_wait", attempt=1, limit=60)

    s.start_pool = start_pool
    out = s.run()
    seen = events(s)
    assert "pool_rotation_early" in seen and out["pool_restarts"] == 0
    assert out["pool_starts"] == 2  # rotated once, not again for the new pool


def test_an_error_in_the_session_loop_is_recorded_and_survived(tmp_path):
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, supervisor="import time; time.sleep(1.5)")
    calls = {"n": 0}

    def health():
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("samples unreadable")
        return {}

    s.health = health
    out = s.run()
    assert out["why"] == "every supervision ended" and "loop_error" in events(s)


REVIVED = r"""
import json, os, sys
runtime = os.path.join(sys.argv[1], "runtime")
count = os.path.join(runtime, "starts")
n = int(open(count).read()) + 1 if os.path.exists(count) else 1
open(count, "w").write(str(n))
outcome = "pool_unavailable" if n <= int(sys.argv[2]) else "deadline"
json.dump({"outcome": outcome}, open(os.path.join(runtime, "supervision.json"), "w"))
"""


class Reviving(Fake):
    def __init__(self, *a, gave_up=1, **kw):
        super().__init__(*a, **kw)
        self.gave_up = gave_up

    def supervisor_command(self, root, seconds):
        return [sys.executable, "-c", REVIVED, str(root), str(self.gave_up)]

    def _pool_is_ready(self):
        return True  # the fake pool has no servers to ask


def test_a_supervisor_that_gave_up_waiting_for_a_pool_is_revived_bounded(tmp_path):
    # D169: an ended supervision whose outcome is pool_unavailable is started again once the
    # session has a ready pool; a deadline ends it; the revivals are bounded per window
    roots = [_root(tmp_path, "a")]
    s = Reviving(tmp_path, roots, time.time() + 3600)
    out = s.run()
    assert out["state"] == "ended"
    seen = events(s)
    assert seen.count("supervisor_revived") == 1 and seen.count("supervisor_ended") == 2
    assert (roots[0] / "runtime" / "starts").read_text() == "2"
    roots = [_root(tmp_path / "x", "b")]
    s = Reviving(tmp_path / "x", roots, time.time() + 3600, gave_up=99)
    s.run()
    assert events(s).count("supervisor_revived") == 3  # MAX_REVIVALS
    assert (roots[0] / "runtime" / "starts").read_text() == "4"


def test_no_revival_near_the_end_of_the_session(tmp_path):
    roots = [_root(tmp_path, "a")]
    s = Reviving(tmp_path, roots, time.time() + 1700)  # within 30 minutes of the end
    s.run()
    assert "supervisor_revived" not in events(s)


def test_pool_restarts_are_bounded_within_a_window(tmp_path):
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600)
    s.sleep = lambda seconds: None
    s.start_pool = lambda: None
    old = time.time() - 13 * 3600
    s.pool_restart_times = [old, old, old]
    assert s._restart_pool("test") is True  # three restarts long ago: still allowed
    s.pool_restart_times = [time.time()] * 3
    assert s._restart_pool("test") is False
    assert "pool_gave_up" in events(s)


def test_a_bounded_pool_lifetime_makes_the_session_rotate_inside_its_window(tmp_path):
    """D173: --pool-hours bounds each pool's lifetime; the session replaces it (uncounted)."""
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, supervisor="import time; time.sleep(0.5)",
             pool_seconds=2)
    given = []
    real = s.pool_command
    s.pool_command = lambda seconds: given.append(seconds) or real(seconds)
    s.run()
    started = [json.loads(x) for x in (s.dir / "events.jsonl").read_text().splitlines()
               if '"pool_started"' in x]
    assert started[0]["seconds"] == 2 and given[0] == 60  # start_pool's 60 s floor
    assert all(e["seconds"] > 2 for e in started[1:])  # only the first pool is bounded
    big = Fake(tmp_path, roots, time.time() + 3600, pool_seconds=10**9)
    assert big.pool_seconds == 12 * 3600  # never above the pool's own 12-hour bound


def test_the_session_admits_reserved_goals_when_queues_run_low_and_not_near_the_end(
        tmp_path, monkeypatch):
    from pipeline_agents.engineering import supply, unattended

    calls = []

    def replenish(main, roots, low):
        calls.append(low)
        return [{"root": "a", "key": "k1", "provenance": "flash-operator"}] if len(calls) == 1 \
            else []

    monkeypatch.setattr(supply, "replenish", replenish)
    monkeypatch.setattr(unattended, "SUPPLY_EVERY", 0.2)
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 7200, supervisor="import time; time.sleep(1.5)",
             supply_low=1)
    s.run()
    assert calls and calls[0] == 1
    lines = [json.loads(x) for x in (s.dir / "events.jsonl").read_text().splitlines()]
    admitted = [e for e in lines if e["event"] == "goal_admitted"]
    assert admitted == [{**admitted[0], "root": "a", "key": "k1",
                         "provenance": "flash-operator"}]
    assert json.loads((s.dir / "session.json").read_text())["admissions"] == 1
    # within SUPPLY_CUTOFF of the soft deadline there is no admission round
    calls.clear()
    s2 = Fake(tmp_path, roots, time.time() + 1000, supervisor="import time; time.sleep(1)",
              supply_low=1)
    s2.run()
    assert calls == []


class _ExitsBetweenPolls:
    """A supervisor process whose first poll says running and every later poll says exited:
    the exit falls between the session loop's checks."""

    pid = 4242
    returncode = None

    def __init__(self):
        self.polls = 0

    def poll(self):
        self.polls += 1
        if self.polls > 1:
            self.returncode = 0
        return self.returncode

    def send_signal(self, sig):
        pass

    def kill(self):
        pass

    def wait(self, timeout=None):
        return 0


def test_a_supervisor_exiting_between_two_polls_is_recorded_and_considered_for_revival(tmp_path):
    # 2026-11-19 regression (found by the failure capture: the revival test failed 3 of 15 runs):
    # the loop polled each supervisor twice; an exit between the polls ended the session with
    # the supervision neither recorded as ended nor revived
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600)
    real = s._spawn
    s._spawn = lambda name, command, env=None: (
        _ExitsBetweenPolls() if name.startswith("supervise-") else real(name, command, env))
    out = s.run()
    assert out["state"] == "ended"
    assert events(s).count("supervisor_ended") == 1


WINDOW = r"""
import json, os, sys, time
folder = os.path.join(sys.argv[1], "w1")
os.makedirs(folder, exist_ok=True)
time.sleep(0.5)
json.dump({"window": "w1", "initiator": "supervisor", "state": "finished", "started": time.time(),
           "packages": ["r/k"], "resolved": []}, open(os.path.join(folder, "window.json"), "w"))
"""


def test_a_strategic_window_stops_the_pool_runs_flash_then_restores_the_pool(tmp_path,
                                                                             monkeypatch):
    # 2026-11-19: the session starts a window when one is due; supply and generation pause; the
    # pool is stopped before the window and started again after it; supervision rides through
    from pipeline_agents.strategy import authority

    monkeypatch.setattr(authority, "WINDOWS", tmp_path / "windows")
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, supervisor="import time; time.sleep(4)",
             strategic=1.0)  # fmt: skip
    due = iter(["2 open message(s) for Flash"])
    s._strategic_due = lambda now: next(due, None)
    s.window_command = lambda reason: [sys.executable, "-c", WINDOW, str(tmp_path / "windows")]
    import pipeline_agents.engineering.unattended as un

    monkeypatch.setattr(un, "STRATEGIC_CHECK_EVERY", 0)
    out = s.run()
    seen = events(s)
    assert out["state"] == "ended"
    i = seen.index("strategic_window_start")
    assert seen[i + 1] == "pool_stopped" and "strategic_window_end" in seen[i:]
    assert seen.count("pool_started") == 2 and seen.count("pool_ready") == 2
    end = [json.loads(x) for x in (s.dir / "events.jsonl").read_text().splitlines()
           if '"strategic_window_end"' in x][0]
    assert end["packages"] == ["r/k"] and end["exit"] == 0
    assert "supervisor_killed" not in seen


def test_without_an_authorization_no_window_starts_and_the_reason_is_recorded_once(tmp_path,
                                                                                    monkeypatch):
    from pipeline_agents.strategy import authority

    monkeypatch.setattr(authority, "AUTHORIZATION", tmp_path / "none.json")
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 4 * 3600, strategic=1.0)
    assert s._strategic_due(time.time()) is None
    assert s._strategic_due(time.time()) is None
    assert events(s).count("strategic_not_authorized") == 1


def test_strategic_sessions_evaluate_flagged_runs_but_start_no_automatic_rounds(tmp_path,
                                                                               monkeypatch):
    from pipeline_agents.engineering import autogen

    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 6 * 3600, generate=5, strategic=2.0)
    s.pool = type("P", (), {"poll": lambda self: None})()
    s._pool_is_ready = lambda: True
    monkeypatch.setattr("pipeline_agents.engineering.monitor.read_heartbeat",
                        lambda root: {"phase": "idle"})
    monkeypatch.setattr(autogen, "pending", lambda main: [])
    monkeypatch.setattr(autogen, "due", lambda main, roots: list(roots))
    started = []
    s._spawn = lambda name, command, env=None: started.append(command) or type(
        "P", (), {"pid": 1, "poll": lambda self: None})()
    s._generate(time.time())
    assert started == []  # due roots, but strategic mode: no automatic round



def test_evaluating_flagged_runs_does_not_spend_the_generation_budget(tmp_path, monkeypatch):
    """D253 (live 11-23 01:30): `--generate 10` was spent by evaluation rounds (four of them by
    the A40 loop), so three Flash packages delegated at 00:47 waited for the next segment.
    Evaluations of flagged runs are bounded per run instead; automatic rounds keep the budget."""
    from pipeline_agents.engineering import autogen, unattended

    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 6 * 3600, generate=1, strategic=2.0)
    s.pool = type("P", (), {"pid": 2, "poll": lambda self: None})()
    s._pool_is_ready = lambda: True
    monkeypatch.setattr("pipeline_agents.engineering.monitor.read_heartbeat",
                        lambda root: {"phase": "idle"})
    base = s.main / "runs" / "goalgen"
    flagged = [base / "run-1", base / "run-2"]
    monkeypatch.setattr(autogen, "pending", lambda main: list(flagged))
    started = []

    def spawn(name, command, env=None):
        started.append(command[command.index("--run") + 1])
        return type("P", (), {"pid": 1, "returncode": 0, "poll": lambda self: 0})()

    s._spawn = spawn
    for _ in range(2 * unattended.MAX_EVALUATIONS_PER_RUN + 3):
        s.generated_at = 0.0
        s._generate(time.time())
    per_run = unattended.MAX_EVALUATIONS_PER_RUN
    assert started[:per_run] == ["run-1"] * per_run  # more than generate=1, bounded per run
    assert started[per_run:] == ["run-2"] * per_run
    assert s.generations == 0  # the automatic-round budget is untouched


def test_generate_zero_still_starts_no_evaluation(tmp_path, monkeypatch):
    from pipeline_agents.engineering import autogen

    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 6 * 3600, generate=0, strategic=2.0)
    s.pool = type("P", (), {"poll": lambda self: None})()
    s._pool_is_ready = lambda: True
    monkeypatch.setattr(autogen, "pending",
                        lambda main: [s.main / "runs" / "goalgen" / "run-1"])
    s._spawn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("spawned"))
    s._generate(time.time())

BLOCK = r"""
import json, os, sys, time
folder = os.path.join(sys.argv[1], "runs", "strategy", "blocks")
os.makedirs(folder, exist_ok=True)
time.sleep(0.3)
json.dump({"pages": 2, "seconds": 1, "results": []}, open(os.path.join(folder, "b.json"), "w"))
"""


def test_a_study_block_reads_with_the_pool_down_then_flash_explains_then_the_pool_returns(
        tmp_path, monkeypatch):  # fmt: skip
    """D200: a due block stops the pool, reads; pages read -> a supervisor research window;
    then the pool is started again and supervision rides through."""
    from pipeline_agents.strategy import authority

    monkeypatch.setattr(authority, "WINDOWS", tmp_path / "windows")
    monkeypatch.setattr(authority, "problem", lambda initiator, **k: None)
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 4 * 3600, supervisor="import time; time.sleep(5)",
             study=4.0)  # fmt: skip
    due = iter(["3 page(s) queued for study"])
    s._study_due = lambda now: next(due, None)
    s.block_command = lambda: [sys.executable, "-c", BLOCK, str(s.main)]
    launched = []

    def research(reason):
        launched.append(reason)
        return [sys.executable, "-c", WINDOW, str(tmp_path / "windows")]

    s.research_command = research
    import pipeline_agents.engineering.unattended as un

    monkeypatch.setattr(un, "STRATEGIC_CHECK_EVERY", 0)
    out = s.run()
    seen = events(s)
    assert out["state"] == "ended"
    i = seen.index("study_block_start")
    assert seen[i + 1] == "pool_stopped"
    assert seen[i:].index("study_block_end") < seen[i:].index("strategic_window_start")
    assert launched and "2 page(s)" in launched[0]
    end = [json.loads(x) for x in (s.dir / "events.jsonl").read_text().splitlines()
           if '"strategic_window_end"' in x][0]
    assert end["kind"] == "research"
    assert seen.count("pool_started") == 2 and "supervisor_killed" not in seen


def test_no_study_block_near_the_end_or_within_the_gap(tmp_path):
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 3600, study=4.0)
    assert s._study_due(time.time()) is None  # within STUDY_CUTOFF of the end
    s = Fake(tmp_path, roots, time.time() + 9 * 3600, study=4.0)
    s.last_block_at = time.time() - 3600
    assert s._study_due(time.time()) is None  # one block every 4 hours at most


def test_window_policy_drains_busy_roots_only_for_a_decision_while_one_starves():
    from pipeline_agents.engineering.unattended import window_policy

    review = ["scheduled strategic review (1.6 h)"]
    msgs = ["2 open message(s) for Flash"]
    assert window_policy([], 4, review, 6000, 1.5) == review[0]  # all quiet: any reason
    assert window_policy(["numkit"], 4, review, 6000, 1.5) is None  # routine review waits
    out = window_policy(["numkit"], 4, msgs, 6000, 1.5)
    assert out.startswith(msgs[0]) and "draining busy root(s): numkit" in out
    assert window_policy(["a", "b", "c", "d"], 4, msgs, 6000, 1.5) is None  # nobody starving
    assert "draining" in window_policy(["a", "b", "c", "d"], 4, review, 11000, 1.5)  # overdue
    assert window_policy([], 4, [], 99999, 1.5) is None


def test_idle_roots_without_any_work_are_named_for_flash(tmp_path):
    # D219: a root with nothing queued, active or reserved is starving (a window reason)
    roots = [_root(tmp_path, "empty"), _root(tmp_path, "queued")]
    (roots[1] / "goals").mkdir()
    (roots[1] / "goals" / "g.json").write_text(json.dumps({"key": "g"}))
    s = Fake(tmp_path, roots, time.time() + 3600)
    phases = {roots[0]: "idle", roots[1]: "idle"}
    assert s._starving_roots(phases) == ["empty"]
    assert s._starving_roots({roots[0]: "scheduler pass"}) == []


def test_old_messages_to_flash_make_a_window_urgent():
    """D233 (live 11-21): open Flash messages waited 6.5 h behind a failing flagged evaluation.
    A message waiting 2 h, or a window overdue, is urgent: it drains busy roots for a decision
    even when no root starves; a routine review alone still waits."""
    from pipeline_agents.engineering.unattended import (
        FLASH_MESSAGE_WAIT,
        urgent_window,
        window_policy,
    )

    assert not urgent_window(0, 3600, 1.5) and not urgent_window(FLASH_MESSAGE_WAIT - 1, 0, 1.5)
    assert urgent_window(FLASH_MESSAGE_WAIT, 0, 1.5) and urgent_window(0, 3 * 3600, 1.5)
    assert not urgent_window(0, 99999, 0)  # no strategic review configured: never overdue
    msgs = ["2 open message(s) for Flash"]
    review = ["scheduled strategic review (1.6 h)"]
    busy = ["a", "b", "c", "d"]
    assert window_policy(busy, 4, msgs, 6000, 1.5) is None  # nobody starves, not urgent
    out = window_policy(busy, 4, msgs, 6000, 1.5, urgent=True)
    assert out.startswith(msgs[0]) and "draining busy root(s)" in out
    assert window_policy(busy, 4, review, 6000, 1.5, urgent=True) is None  # nothing to decide


def test_a_strategic_drain_stops_a_running_generation_round_once_no_lease_remains(tmp_path):
    """D240 (replaces D233's wait): a generation round can run for hours; once no lease is
    held, the drain stops it (recorded) and the window opens; with a lease held it waits."""
    import subprocess

    from pipeline_agents.engineering import poollease

    roots = [_root(tmp_path, "r")]
    s = Fake(tmp_path, roots, time.time() + 3600)
    gen = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        s.generators[gen] = "run:x"
        s.evaluations["x"] = 2  # D253 amendment: the stopped round is given back
        started = []
        s._start_window = lambda reason: started.append(reason)
        s.pool_state.mkdir(parents=True, exist_ok=True)
        with poollease.lease(s.pool_state, "planning k", "r"):
            s.drain_pending = {"since": time.time(), "kind": "strategic", "reason": "msgs"}
            s._drain_step(time.time())
            assert not started and gen.poll() is None  # a lease is held: wait, round untouched
        s._drain_step(time.time())
        assert started == ["msgs"] and gen.poll() is not None
        assert "generation_stopped_for_drain" in events(s)
        assert s.evaluations["x"] == 1  # a round the drain stopped is not charged
    finally:
        if gen.poll() is None:
            gen.kill()