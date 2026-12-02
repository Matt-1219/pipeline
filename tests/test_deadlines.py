"""Run deadlines (dispatch, completion, hard) across the planner, the tool loop, the driver and
the supervisor, on a controlled clock.

Regression for the live failure of 2026-12-01: a replan's second planning round began at about
04:29, after the driver's dispatch deadline (04:22), because the planner's rounds were bounded by
count only. Now no planning session, premise adjudication or plan review starts after the
dispatch deadline; the outcome is *deferred* (nothing counted) and the next run resumes at the
step that did not run.
"""

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from pipeline_agents import deadlines
from pipeline_agents.deadlines import Deadline, DeadlineReached, Watchdog
from pipeline_agents.durable import atomic_json
from pipeline_agents.engineering import planner
from pipeline_agents.engineering.toolloop import Tool, ToolLoop, ToolResult


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


# ---- the deadline itself


def test_phases_follow_the_clock():
    clock = Clock()
    d = Deadline(100, 200, 260, clock)
    assert d.phase() == "dispatch" and d.may_start() and d.may_start(99)
    assert not d.may_start(100)  # not enough dispatch time left for that much work
    clock.t = 100
    assert d.phase() == "wind_down" and not d.may_start()
    assert d.bound(500) == 100 and d.finish_left() == 100
    clock.t = 200
    assert d.phase() == "expired" and d.bound(500) == 0
    clock.t = 260
    assert d.phase() == "hard"


def test_a_deadline_must_be_ordered():
    with pytest.raises(ValueError):
        Deadline(10, 5, 20)


def test_without_an_active_deadline_nothing_is_limited():
    assert deadlines.current() is None
    assert deadlines.may_start(10**9) and not deadlines.finished()
    deadlines.require_start("anything")


def test_active_installs_and_restores():
    clock = Clock()
    outer, inner = Deadline(10, 20, 30, clock), Deadline(1, 2, 3, clock)
    with deadlines.active(outer):
        with deadlines.active(inner):
            assert deadlines.current() is inner
        assert deadlines.current() is outer
        clock.t = 15
        with pytest.raises(DeadlineReached, match="dispatch deadline"):
            deadlines.require_start("planning round 2")
    assert deadlines.current() is None


# ---- the planner's rounds (the observed failure)

GOAL = planner.Goal("g", "Goal", "1. Do the thing.")
PLAN = {"items": [{"key": "a", "title": "A"}], "summary": "s", "report": "r"}


def fake_sessions(monkeypatch, clock, calls, verdicts, plan_seconds=600, review_seconds=600,
                  plan_status="submitted"):
    """Planner and plan-review sessions that take time on ``clock`` and record their calls."""

    class Plan:
        def __init__(self, workspace, client, log, goal, tests=None, **kw):
            self.log = Path(log)

        def salvage(self):
            return None

        def run(self):
            calls.append(("plan", self.log.name))
            clock.t += plan_seconds
            if plan_status == "deadline":
                return {"status": "deadline", "plan": None, "draft": [], "outcome": {}}
            result = {"status": plan_status, "plan": PLAN, "draft": PLAN["items"],
                      "outcome": {"steps": 3}}
            atomic_json(self.log / "result.json", result)
            return result

    class Review:
        def __init__(self, workspace, client, log, goal, plan, **kw):
            self.log = Path(log)

        def run(self):
            calls.append(("review", self.log.name))
            clock.t += review_seconds
            approved = verdicts.pop(0)
            result = {"status": "submitted", "outcome": {"steps": 2},
                      "review": {"approved": approved, "findings": [] if approved else [
                          {"item": "a", "problem": "the plan misses requirement 1",
                           "basis": "plan"}]}}
            atomic_json(self.log / "result.json", result)
            return result

    monkeypatch.setattr(planner, "PlanSession", Plan)
    monkeypatch.setattr(planner, "PlanReviewSession", Review)


def plan(tmp_path, rounds=2):
    return planner.plan_goal(GOAL, lambda: None, "planner", "reviewer", tmp_path / "plan",
                             rounds=rounds, log_fn=lambda *_: None)


def test_no_planning_round_starts_after_the_dispatch_deadline(tmp_path, monkeypatch):
    """Round 1 is planned and reviewed (rejected) while dispatch is open; the review ends after
    the dispatch deadline: round 2 must not start (live 2026-12-01 it did)."""
    clock, calls = Clock(), []
    fake_sessions(monkeypatch, clock, calls, verdicts=[False, True])
    with deadlines.active(Deadline(1000, 2000, 2300, clock)):
        outcome = plan(tmp_path)
    assert calls == [("plan", "round-1-plan"), ("review", "round-1-review")]
    assert outcome["deferred"] and not outcome["approved"]
    assert outcome["step"] == "round 2 plan"
    # nothing final is recorded: the replan or planning attempt is not counted
    assert not (tmp_path / "plan" / "outcome.json").exists()
    assert json.loads((tmp_path / "plan" / "deferred.json").read_text())["deferred"]
    # the next run resumes at round 2 and does not plan or review round 1 again
    clock.t = 0
    with deadlines.active(Deadline(5000, 6000, 6300, clock)):
        outcome = plan(tmp_path)
    assert calls[2:] == [("plan", "round-2-plan"), ("review", "round-2-review")]
    assert outcome["approved"] and outcome["round"] == 2
    assert (tmp_path / "plan" / "outcome.json").exists()


def test_a_plan_finished_after_the_dispatch_deadline_is_kept_and_reviewed_next_run(
        tmp_path, monkeypatch):
    clock, calls = Clock(), []
    fake_sessions(monkeypatch, clock, calls, verdicts=[True], plan_seconds=1500)
    with deadlines.active(Deadline(1000, 2000, 2300, clock)):
        outcome = plan(tmp_path)
    assert calls == [("plan", "round-1-plan")] and outcome["step"] == "round 1 review"
    assert (tmp_path / "plan" / "round-1-plan" / "result.json").exists()
    clock.t = 0
    with deadlines.active(Deadline(5000, 6000, 6300, clock)):
        outcome = plan(tmp_path)
    assert calls[1:] == [("review", "round-1-review")] and outcome["approved"]


def test_a_planning_session_stopped_by_the_completion_deadline_is_resumed(tmp_path, monkeypatch):
    clock, calls = Clock(), []
    fake_sessions(monkeypatch, clock, calls, verdicts=[True], plan_status="deadline")
    with deadlines.active(Deadline(1000, 2000, 2300, clock)):
        outcome = plan(tmp_path)
    assert outcome["deferred"] and outcome["step"] == "round 1 plan"
    assert not (tmp_path / "plan" / "round-1-plan" / "result.json").exists()
    assert not (tmp_path / "plan" / "outcome.json").exists()


def test_nothing_starts_once_dispatch_has_closed(tmp_path, monkeypatch):
    clock, calls = Clock(1500), []
    fake_sessions(monkeypatch, clock, calls, verdicts=[True])
    with deadlines.active(Deadline(1000, 2000, 2300, clock)):
        assert plan(tmp_path)["deferred"]
    assert calls == []


def test_without_a_deadline_the_rounds_run_as_before(tmp_path, monkeypatch):
    clock, calls = Clock(), []
    fake_sessions(monkeypatch, clock, calls, verdicts=[False, True], plan_seconds=10**6)
    outcome = plan(tmp_path)
    assert outcome["approved"] and len(calls) == 4


# ---- sessions in flight: the tool loop


class Scripted:
    def __init__(self, turns, clock=None, step=0.0):
        self.turns, self.calls, self.clock, self.step = list(turns), 0, clock, step

    def chat(self, messages, tools, max_tokens, timeout):
        turn = self.turns[self.calls]
        self.calls += 1
        if self.clock is not None:
            self.clock.t += self.step
        calls = [{"id": f"c{self.calls}-{i}", "name": n, "arguments": json.dumps(a)}
                 for i, (n, a) in enumerate(turn)]
        return {"content": "", "reasoning": "", "tool_calls": calls,
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def tools(log):
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    return [Tool("bump", "bump", schema, lambda a: log.append(a["n"]) or ToolResult("ok")),
            Tool("done", "done", {"type": "object", "properties": {}},
                 lambda a: ToolResult("ok", finish={"done": True}))]


def test_a_deadline_aware_session_stops_at_the_completion_deadline_and_resumes(tmp_path):
    clock, log = Clock(), []
    model = Scripted([[("bump", {"n": 1})], [("bump", {"n": 2})]], clock, step=600)
    with deadlines.active(Deadline(500, 1000, 1300, clock)):
        loop = ToolLoop(model, tools(log), "s", "t", tmp_path / "s", deadline_aware=True)
        outcome = loop.run()
    # the second call ended after the completion deadline: its tool call ran (a safe
    # boundary), then the session ended before another model call
    assert outcome.status == "deadline" and log == [1, 2] and model.calls == 2
    second = Scripted([[("done", {})]])
    outcome = ToolLoop(second, tools(log), "s", "t", tmp_path / "s", deadline_aware=True).run()
    assert outcome.status == "finished" and log == [1, 2]


def test_scheduler_sessions_are_not_cut_by_the_process_deadline(tmp_path):
    """Implementation units are bounded by the scheduler's own drain (uncharged cuts), not by
    the tool loop: a session that is not deadline-aware runs on."""
    clock, log = Clock(5000), []
    model = Scripted([[("bump", {"n": 1})], [("done", {})]])
    with deadlines.active(Deadline(500, 1000, 1300, clock)):
        outcome = ToolLoop(model, tools(log), "s", "t", tmp_path / "s").run()
    assert outcome.status == "finished"


def test_a_model_call_never_outlives_the_hard_deadline(tmp_path):
    clock, seen = Clock(900), []

    class Client:
        def chat(self, messages, tools_, max_tokens, timeout):
            seen.append(timeout)
            return {"content": "", "reasoning": "", "tool_calls": [
                {"id": "c1", "name": "done", "arguments": "{}"}], "usage": {}}

    with deadlines.active(Deadline(500, 1000, 1040, clock)):
        ToolLoop(Client(), tools([]), "s", "t", tmp_path / "s", deadline_aware=True).run()
    assert seen and seen[0] <= 140


# ---- the driver: planning of a queued goal, stop causes


def test_a_deferred_planning_stays_queued_and_is_not_a_failure(tmp_path, monkeypatch):
    from pipeline_agents.engineering import driver

    monkeypatch.setattr(driver, "plan_objective", lambda root, key, log=print: {
        "approved": False, "deferred": True, "reason": "deadline", "rounds": []})
    assert driver.plan_queued(tmp_path, "g", log=lambda *_: None) is True
    assert not (tmp_path / "plans" / "g" / "queue-failed.json").exists()


def test_the_run_deadline_has_a_hard_stop_after_the_completion_deadline():
    from pipeline_agents.engineering import driver

    clock = Clock(100)
    d = driver.run_deadline_for(3600, 600, clock=clock)
    assert (d.dispatch_at, d.finish_at) == (3700, 4300)
    assert d.hard_at == 4300 + driver.HARD_GRACE_SECONDS


def test_hard_deadline_and_supervisor_loss_are_uncharged_stop_causes(tmp_path):
    from pipeline_agents.scheduler import consume_stop_marker, write_stop_marker

    for cause in ("hard_deadline", "supervisor_lost"):
        write_stop_marker(tmp_path, signal.SIGTERM, cause)
        assert consume_stop_marker(tmp_path) == cause


# ---- the watchdog


def test_the_watchdog_fires_once_at_the_hard_deadline():
    clock, stops, kills = Clock(), [], []
    w = Watchdog(Deadline(10, 20, 30, clock), stops.append, kill=lambda: kills.append(1))
    assert w.check() is None
    clock.t = 30
    assert w.check() == "hard_deadline"
    w.fire(w.check())
    w.fire("hard_deadline")
    assert stops == ["hard_deadline"] and kills == [1]


def test_the_watchdog_sees_a_lost_supervisor():
    parent = {"pid": 4242}
    w = Watchdog(None, lambda c: None, supervisor_pid=4242, parent=lambda: parent["pid"],
                 kill=lambda: None)
    assert w.check() is None
    parent["pid"] = 1  # reparented: the supervisor died
    assert w.check() == "supervisor_lost"


def test_an_unsupervised_process_is_never_stopped_for_its_parent():
    w = Watchdog(None, lambda c: None, supervisor_pid=None, parent=lambda: 1, kill=lambda: None)
    assert w.check() is None


@pytest.mark.skipif(sys.platform != "linux", reason="process reparenting semantics")
def test_a_driver_stops_itself_when_its_supervisor_is_killed(tmp_path):
    """Integration: a stand-in supervisor starts a child in its own session (as the real
    supervisor does) and is then killed with SIGKILL (its SIGTERM handler cannot forward
    anything). The child's watchdog sees the loss and stops the child."""
    marker = tmp_path / "stopped.json"
    child = textwrap.dedent(f"""
        import json, os, time
        from pipeline_agents.deadlines import Watchdog, supervisor_pid_from_env
        def record(cause):
            open({str(marker)!r}, "w").write(json.dumps({{"cause": cause}}))
        Watchdog(None, record, supervisor_pid=supervisor_pid_from_env(), poll=0.1).start()
        time.sleep(60)
    """)
    supervisor = textwrap.dedent(f"""
        import os, subprocess, sys, time
        env = dict(os.environ, PIPELINE_SUPERVISOR_PID=str(os.getpid()))
        p = subprocess.Popen([sys.executable, "-c", {child!r}], env=env, start_new_session=True)
        print(p.pid, flush=True)
        time.sleep(60)
    """)
    sup = subprocess.Popen([sys.executable, "-c", supervisor], stdout=subprocess.PIPE, text=True)
    child_pid = int(sup.stdout.readline())
    time.sleep(1.0)  # the child's watchdog is running
    os.kill(sup.pid, signal.SIGKILL)
    sup.wait()
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        try:  # reap it if it became our child (it does not: it is reparented)
            os.waitpid(child_pid, os.WNOHANG)
        except ChildProcessError:
            pass
        time.sleep(0.1)
    else:
        os.kill(child_pid, signal.SIGKILL)
        pytest.fail("the child ran on after its supervisor was killed")
    assert json.loads(marker.read_text())["cause"] == "supervisor_lost"
