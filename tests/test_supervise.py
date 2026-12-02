"""D108: bounded autonomous recovery around ``driver run``. The children here are small real
processes standing in for the driver (they exit, crash, hang or hold the run root); the
real-model restart tests are recorded in the session log, not here."""

import json
import signal
import subprocess
import sys
import threading

import pytest

from pipeline_agents.engineering import supervise
from pipeline_agents.engineering.driver import RootBusy, hold_root, stale_replan
from pipeline_agents.engineering.supervise import Supervisor, classify_exit, records
from pipeline_agents.scheduler import consume_stop_marker, write_stop_marker
from pipeline_agents.storage import MAX_INTERRUPTIONS, Store


class Scripted(Supervisor):
    """A supervisor whose 'driver' runs the next script of a list (python source)."""

    def __init__(self, root, scripts, **kw):
        kw.setdefault("poll", 0.05)
        kw.setdefault("backoff", (0.1,))
        super().__init__(root, [], 600, **kw)
        self.scripts = list(scripts)
        self.commands, self.remainings = [], []

    def command(self, remaining):
        source = self.scripts.pop(0) if self.scripts else "import sys; sys.exit(0)"
        self.commands.append(source)
        self.remainings.append(remaining)
        return [sys.executable, "-c", source]


CRASH = "raise RuntimeError('driver died: InfrastructureFailure 500')"
FINISH = "print('done')"
HANG = "import time\nwhile True: time.sleep(0.05)"


def events(root):
    return [r["event"] for r in records(root)]


def test_a_crashed_driver_is_restarted_and_a_clean_finish_ends_the_supervision(tmp_path):
    sup = Scripted(tmp_path, [CRASH, FINISH])
    sup.max_restarts = 3
    out = sup.run()
    assert out == {"outcome": "finished", "starts": 2, "restarts": 1}
    ev = events(tmp_path)
    assert ev == ["supervise", "start", "crash", "restart", "start", "finished",
                  "supervision_ended"]  # fmt: skip
    crash = next(r for r in records(tmp_path) if r["event"] == "crash")
    assert crash["exit"] == 1 and "InfrastructureFailure 500" in crash["detail"]
    assert json.loads((tmp_path / "runtime" / "supervision.json").read_text())["restarts"] == 1


def test_restarts_are_bounded_and_a_crash_loop_stops_the_supervision(tmp_path):
    loop = Scripted(tmp_path / "loop", [CRASH] * 10)
    assert loop.run()["outcome"] == "crash_loop"
    assert events(tmp_path / "loop").count("start") == supervise.LOOP_CRASHES
    limited = Scripted(tmp_path / "lim", [CRASH] * 10, max_restarts=1)
    assert limited.run() == {"outcome": "restart_limit", "starts": 2, "restarts": 1}


def test_an_operator_stop_or_a_held_root_is_not_restarted(tmp_path):
    other = Scripted(tmp_path / "o", ["import os, signal; os.kill(os.getpid(), signal.SIGTERM)"])
    assert other.run()["outcome"] == "stopped"
    assert next(r for r in records(tmp_path / "o") if r["event"] == "stopped")["by"] == (
        "another process")
    # a root held by a driver whose supervisor died: wait for it, then continue
    held = hold_root(tmp_path / "b")
    threading.Timer(0.4, held.close).start()
    busy = Scripted(tmp_path / "b", [f"import sys; sys.exit({supervise.BUSY_EXIT})", FINISH])
    out = busy.run()
    assert out["outcome"] == "finished" and out["restarts"] == 0
    assert "busy_wait" in events(tmp_path / "b") and "root_free" in events(tmp_path / "b")
    sup = Scripted(tmp_path / "s", [HANG])
    threading.Timer(0.5, lambda: setattr(sup, "stop_requested", True)).start()
    out = sup.run()
    assert out["outcome"] == "stopped" and out["starts"] == 1
    assert classify_exit(-signal.SIGTERM, False) == "stopped"
    assert classify_exit(-signal.SIGKILL, False) == "crash"


def test_a_changed_pin_reloads_the_driver_with_an_uncharged_stop_marker(tmp_path):
    pin = tmp_path / "pin"
    pin.write_text("/code/a\n")
    sup = Scripted(tmp_path, [HANG, FINISH], pin=pin)
    threading.Timer(0.5, lambda: pin.write_text("/code/b\n")).start()
    out = sup.run()
    assert out["outcome"] == "finished" and out["starts"] == 2 and out["restarts"] == 0
    reload = next(r for r in records(tmp_path) if r["event"] == "reload")
    assert reload["code"] == "/code/b"
    starts = [r["code"] for r in records(tmp_path) if r["event"] == "start"]
    assert starts == ["/code/a", "/code/b"]
    assert consume_stop_marker(tmp_path / "runtime") == "supervised_reload"
    assert sup.env("/code/b")["PYTHONPATH"] == "/code/b/src"


def test_the_supervisor_waits_for_the_model_server_bounded(tmp_path):
    ready = {"n": 0}

    def pool():
        ready["n"] += 1
        return ready["n"] > 3

    sup = Scripted(tmp_path / "w", [FINISH], pool_ready=pool)
    assert sup.run()["outcome"] == "finished"
    assert events(tmp_path / "w")[:3] == ["supervise", "pool_wait", "pool_ready"]
    never = Scripted(tmp_path / "n", [FINISH], pool_ready=lambda: False, pool_wait=0.2)
    assert never.run() == {"outcome": "pool_unavailable", "starts": 0, "restarts": 0}


def test_the_driver_gets_the_time_left_after_the_pool_wait(tmp_path):
    """D162: live 2026-11-17 a driver started after a 415 s pool wait got the full time."""
    import time

    began = time.monotonic()
    sup = Scripted(tmp_path / "w", [FINISH], pool_ready=lambda: time.monotonic() - began > 2.2)
    assert sup.run()["outcome"] == "finished"
    assert sup.remainings and sup.remainings[0] <= 597


def test_a_torn_recovery_record_is_ignored(tmp_path):
    supervise.record(tmp_path, "start", attempt=1)
    with (tmp_path / "runtime" / "recovery.jsonl").open("a") as f:
        f.write('{"time": 1, "event": "cra')  # a crash while the line was written
    assert [r["event"] for r in records(tmp_path)] == ["start"]


def test_one_driver_per_run_root(tmp_path):
    held = hold_root(tmp_path)
    with pytest.raises(RootBusy, match="held by driver pid"):
        hold_root(tmp_path)
    # also across processes
    code = ("import sys; from pathlib import Path\n"
            "from pipeline_agents.engineering.driver import hold_root, RootBusy\n"
            f"try:\n    hold_root(Path({str(tmp_path)!r}))\nexcept RootBusy:\n    sys.exit(3)\n")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 3
    held.close()
    hold_root(tmp_path).close()  # released


def test_an_interrupted_replan_briefed_on_an_outdated_state_is_set_aside(tmp_path):
    folder = tmp_path / "plans" / "g" / "replan-1"
    assert stale_replan(folder, "h1", "brief", ["a"], None) == ""
    (folder / "round-1-plan").mkdir()  # a planner session started, then the driver died
    assert stale_replan(folder, "h1", "brief", ["a"], None) == ""  # same inputs: resume
    reason = stale_replan(folder, "h1", "brief v2", ["a", "b"], None)
    assert "outdated state" in reason and "reserved" in reason and "brief_sha256" in reason
    assert not (folder / "round-1-plan").exists()
    aside = [p.name for p in folder.parent.iterdir() if p.name.startswith("stale-replan-1-")]
    assert len(aside) == 1 and (folder.parent / aside[0] / "round-1-plan").exists()
    (folder / "outcome.json").write_text("{}")  # a finished replan is never moved
    assert stale_replan(folder, "h9", "other", [], None) == ""


def test_a_supervised_reload_is_an_uncharged_interruption_bounded_with_operator_stops(tmp_path):
    from pipeline_agents.contracts import TaskSpec

    store = Store(tmp_path / "state.db")
    created = store.create(TaskSpec("t", "o", ("a.py",), "m", "def test_x():\n    pass\n"))
    task = store.task(created) if isinstance(created, str) else created
    for _ in range(MAX_INTERRUPTIONS + 1):
        store.claim(task["id"], "w")
        write_stop_marker(tmp_path, signal.SIGTERM, "supervised_reload")
        store.recover(restart=True, cause=consume_stop_marker(tmp_path))
    budget = store.budget(store.task(task["id"]))
    assert budget["infrastructure_interruptions"] == 0 and budget["exhausted"] is None
    assert budget["operator_stops"] == MAX_INTERRUPTIONS + 1
    with pytest.raises(ValueError):
        write_stop_marker(tmp_path, None, "crash")
    store.close()


def test_the_real_driver_reports_a_held_root_with_its_exit_code(tmp_path):
    held = hold_root(tmp_path)
    try:
        r = subprocess.run([sys.executable, "-m", "pipeline_agents.engineering.driver", "run",
                            str(tmp_path), "--seconds", "120"], capture_output=True, text=True,
                           timeout=60)  # fmt: skip
    finally:
        held.close()
    assert r.returncode == supervise.BUSY_EXIT, r.stderr[-500:]
    assert "held by driver pid" in r.stderr


def test_a_state_file_killed_mid_write_is_whole_and_leftovers_are_invisible(tmp_path):
    """Fault injection: SIGKILL a process that keeps rewriting a large durable record."""
    import os

    from pipeline_agents.durable import atomic_json

    target = tmp_path / "gate" / "record.json"
    code = ("import sys\nfrom pathlib import Path\n"
            "from pipeline_agents.durable import atomic_json\n"
            f"p = Path({str(target)!r})\ni = 0\n"
            "while True:\n    i += 1\n"
            "    atomic_json(p, {'version': i, 'payload': 'x' * 2_000_000})\n"
            "    print(i, flush=True)\n")
    for delay in (0.3, 0.7, 1.1):
        child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        child.stdout.readline()  # at least one complete write
        threading.Event().wait(delay)
        os.kill(child.pid, signal.SIGKILL)
        child.wait()
        data = json.loads(target.read_text())  # never torn
        assert data["version"] >= 1 and len(data["payload"]) == 2_000_000
    assert [p.name for p in target.parent.glob("*.json")] == ["record.json"]
    atomic_json(target, {"version": 0})  # writing again works with leftovers present
    assert json.loads(target.read_text()) == {"version": 0}


def test_a_replan_lost_after_a_review_resumes_from_the_reviewed_plan_and_its_findings():
    from pipeline_agents.engineering.driver import resume_reviewed_draft

    finding = {"item": "core", "problem": "commit failure path unspecified", "change": "say it"}
    lost = {"approved": False, "items": [{"key": "core"}], "rounds": [
        {"round": 1, "plan_status": "submitted", "review_status": "submitted",
         "approved": False, "findings": [finding]},
        {"round": 2, "plan_status": "timeout"}]}
    previous, findings = resume_reviewed_draft([lost], None)
    assert previous == [{"key": "core"}] and "commit failure path unspecified" in findings[0]
    rejected_last = {**lost, "rounds": lost["rounds"][:1]}  # its last round was a review
    assert resume_reviewed_draft([rejected_last], None) == (None, ())
    assert resume_reviewed_draft([{**lost, "approved": True}], None) == (None, ())
    assert resume_reviewed_draft([lost], ["draft"]) == (["draft"], ())  # D102 retry wins


def test_a_replan_counts_only_when_its_final_plan_was_judged():
    from pipeline_agents.engineering.driver import judged, resume_reviewed_draft

    rejected = {"round": 1, "plan_status": "submitted", "review_status": "submitted",
                "approved": False, "findings": [{"item": "a", "problem": "p"}]}
    unjudged = {"round": 2, "plan_status": "submitted", "review_status": "silent"}
    assert judged({"approved": True})
    assert judged({"rounds": [rejected]})
    assert judged({"rounds": [rejected, {"round": 2, "plan_status": "timeout"}]})
    assert not judged({"rounds": [{"round": 1, "plan_status": "timeout"}]})
    lost = {"approved": False, "items": [{"key": "a2"}], "rounds": [rejected, unjudged]}
    assert not judged(lost)
    # the never-judged final plan is reviewed as it is, without another planning session
    assert resume_reviewed_draft([lost], None) == ([{"key": "a2"}], ())


def test_an_approval_of_a_plan_that_fails_validation_is_reported_invalid():
    from pipeline_agents.engineering.driver import invalid_approval

    files = {"kv/__init__.py": "", "kv/db.py": "class DB:\n    pass\n"}
    core = {"key": "core", "scope": ["kv/batch.py"], "provides": ["kv/batch.py::Batch(db)"],
            "depends_on": [], "tests": "def test_x(db):\n    db.batch()\n"}
    api = {"key": "api", "scope": ["kv/db.py"], "provides": ["kv/db.py::DB.batch(self)"],
           "depends_on": ["core"], "tests": "def test_y():\n    pass\n"}
    [problem] = invalid_approval({"approved": True, "items": [core, api]}, files)
    assert "cannot pass its own tests" in problem
    assert invalid_approval({"approved": False, "items": [core, api]}, files) == []
    assert invalid_approval({"approved": True, "items": [{**core, "tests": "def test_x():\n"
                                                          "    pass\n"}, api]}, files) == []


def test_predecessors_are_ranked_by_the_operator_tests_their_work_passes(tmp_path, monkeypatch):
    """D113: the best work of an objective's lineage is inherited first."""
    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.planner import Goal
    from pipeline_agents.engineering.testrun import TestReport
    from pipeline_agents.repository import create_repository

    repo = create_repository(tmp_path / "src", {"a.py": "A = 0\n"})
    root = tmp_path / "run"
    subprocess.run(["git", "clone", "-q", "--bare", str(repo), str(root / "repo.git")],
                   check=True)
    head = subprocess.run(["git", "--git-dir", str(root / "repo.git"), "rev-parse",
                           "refs/heads/main"], capture_output=True, text=True).stdout.strip()
    (root / "inference").mkdir(parents=True)
    for name, text in (("weak", "A = 1\n"), ("strong", "A = 2\n")):
        (root / "inference" / f"draft-{name}.json").write_text(json.dumps(
            {"base": head, "files": {"a.py": text}}))

    class Fake:
        def run(self, commit, overlay, files, checks=None, probe=None):
            good = 3 if overlay.get("a.py") == "A = 2\n" else 1
            return TestReport(False, {f"checks/g.py::t{i}": "pass" if i < good else "fail"
                                      for i in range(3)}, reported=True)

    monkeypatch.setattr(driver, "service", lambda root, cfg=None: Fake())
    preds = [{"item": "newest", "draft": "draft-weak.json", "base": head, "paths": ["a.py"]},
             {"item": "older", "draft": "draft-strong.json", "base": head, "paths": ["a.py"]}]
    goal = Goal("g", "G", "goal", "def test_g():\n    pass\n")
    ranked = driver.rank_predecessors(root, preds, head, goal)
    assert [p["item"] for p in ranked] == ["older", "newest"]
    assert ranked[0]["goal_tests"] == "3 of 3 visible operator tests pass"
    oracle = driver.inherited_oracle(root, ranked, head, goal)
    assert oracle["files"] == {"a.py": "A = 2\n"}  # the best lineage alone


def _ranking_root(tmp_path, drafts):
    from pipeline_agents.repository import create_repository

    repo = create_repository(tmp_path / "src", {"a.py": "A = 0\n"})
    root = tmp_path / "run"
    subprocess.run(["git", "clone", "-q", "--bare", str(repo), str(root / "repo.git")],
                   check=True)
    head = subprocess.run(["git", "--git-dir", str(root / "repo.git"), "rev-parse",
                           "refs/heads/main"], capture_output=True, text=True).stdout.strip()
    (root / "inference").mkdir(parents=True)
    for name, text in drafts.items():
        (root / "inference" / f"draft-{name}.json").write_text(json.dumps(
            {"base": head, "files": {"a.py": text}}))
    return root, head


def test_tied_predecessors_rank_review_rejected_work_last(tmp_path, monkeypatch):
    """D117: equal goal tests; work a review rejected comes after work none rejected."""
    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.planner import Goal
    from pipeline_agents.engineering.testrun import TestReport

    root, head = _ranking_root(tmp_path, {"rejected": "A = 1\n", "unjudged": "A = 2\n",
                                          "weak": "A = 3\n"})

    class Fake:
        def run(self, commit, overlay, files, checks=None, probe=None):
            good = 1 if overlay.get("a.py") == "A = 3\n" else 3
            return TestReport(False, {f"checks/g.py::t{i}": "pass" if i < good else "fail"
                                      for i in range(3)}, reported=True)

    monkeypatch.setattr(driver, "service", lambda root, cfg=None: Fake())
    preds = [{"item": n, "draft": f"draft-{n}.json", "base": head, "paths": ["a.py"],
              "review_rejected": n == "rejected"} for n in ("weak", "rejected", "unjudged")]
    goal = Goal("g", "G", "goal", "def test_g():\n    pass\n")
    ranked = driver.rank_predecessors(root, preds, head, goal)
    assert [p["item"] for p in ranked] == ["unjudged", "rejected", "weak"]
    assert ranked[1]["goal_tests"].endswith("rejected by an independent review")
    assert driver.inherited_oracle(root, ranked, head, goal)["files"] == {"a.py": "A = 2\n"}
    # a rejected predecessor that passes more operator tests still ranks first
    preds[1]["draft"] = "draft-unjudged.json"
    preds[2]["draft"] = "draft-weak.json"
    ranked = driver.rank_predecessors(root, preds, head, goal)
    assert ranked[0]["item"] == "rejected"


def test_review_rejected_judges_the_current_candidate_only(tmp_path):
    """D117: only a review of the candidate being inherited counts."""
    from pipeline_agents.engineering.driver import review_rejected

    store = Store(tmp_path / "s.db")

    def ev(task, kind, data):
        store.db.execute("INSERT INTO events(task_id, kind, data, time) VALUES(?,?,?,0)",
                         (task, kind, json.dumps(data)))

    ev("t1", "submitted", {"candidate": "c1"})
    ev("t1", "reviewed", {"approved": False, "findings": []})
    assert review_rejected(store, {"id": "t1", "candidate_commit": "c1"})
    assert not review_rejected(store, {"id": "t1", "candidate_commit": "c2"})
    ev("t1", "submitted", {"candidate": "c2"})  # resubmitted, not yet reviewed
    assert not review_rejected(store, {"id": "t1", "candidate_commit": "c2"})
    ev("t2", "submitted", {"candidate": "c3"})
    ev("t2", "reviewed", {"approved": True})
    assert not review_rejected(store, {"id": "t2", "candidate_commit": "c3"})
    assert not review_rejected(store, {"id": "t3", "candidate_commit": "c4"})
    store.close()


def test_a_replan_inherits_the_best_draft_of_a_task_that_regressed(tmp_path):
    """D117 (D115 across replans): a blocked task's best draft, not its broken latest one."""
    from pipeline_agents.engineering.driver import best_draft

    folder = tmp_path / "inference"
    folder.mkdir()

    def put(name, base, passed, text):
        data = {"base": base, "files": {"a.py": text}}
        if passed is not None:
            data["score"] = {"passed": passed, "of": 14, "reported": True}
        (folder / name).write_text(json.dumps(data))

    put("draft-t1.json", "b1", 0, "broken")
    put("best-draft-t1.json", "b1", 12, "good")
    path, data = best_draft(folder, "t1")
    assert path.name == "best-draft-t1.json" and data["files"]["a.py"] == "good"
    put("draft-t2.json", "b1", 12, "latest")  # the latest is as good: it is kept
    put("best-draft-t2.json", "b1", 12, "older")
    assert best_draft(folder, "t2")[1]["files"]["a.py"] == "latest"
    put("draft-t3.json", "b2", 0, "rebased")  # a best draft on another base is not used
    put("best-draft-t3.json", "b1", 12, "old base")
    assert best_draft(folder, "t3")[1]["files"]["a.py"] == "rebased"
    put("draft-t4.json", "b1", None, "unscored")  # an unscored latest is kept (as D115 does)
    put("best-draft-t4.json", "b1", 3, "scored")
    assert best_draft(folder, "t4")[1]["files"]["a.py"] == "unscored"
    put("best-draft-t5.json", "b1", 3, "only best")
    assert best_draft(folder, "t5")[1]["files"]["a.py"] == "only best"
    assert best_draft(folder, "t6") == (None, None)


# ---------------------------------------------------------------- D121: stops and hangups
def test_a_stop_request_ends_the_supervision_and_an_older_one_is_ignored(tmp_path):
    from pipeline_agents.engineering.supervise import request_stop

    sup = Scripted(tmp_path, [HANG])
    threading.Timer(0.5, lambda: request_stop(tmp_path, "operator: wrong setup")).start()
    out = sup.run()
    assert out["outcome"] == "stopped"
    ev = events(tmp_path)
    assert "stop_requested" in ev and "stop_request_seen" in ev
    stopped = next(r for r in records(tmp_path) if r["event"] == "stopped")
    assert stopped["by"] == "supervisor"
    # the request is older than a later supervision: it does not stop that one
    later = Scripted(tmp_path, [FINISH])
    assert later.run()["outcome"] == "finished"


def test_request_stop_signals_only_this_roots_driver(tmp_path):
    from pipeline_agents.engineering.supervise import is_driver_of, lock_holder, request_stop

    holder_code = ("import fcntl, os, sys, time\n"
                   "h = open(sys.argv[3] + '/runtime/driver.lock', 'a+')\n"
                   "fcntl.flock(h, fcntl.LOCK_EX)\n"
                   "h.seek(0); h.truncate(); h.write(str(os.getpid())); h.flush()\n"
                   "print('held', flush=True)\n"
                   "time.sleep(60)\n")

    def holder(root, marker):
        (root / "runtime").mkdir(parents=True)
        proc = subprocess.Popen([sys.executable, "-c", holder_code, marker, "run", str(root)],
                                stdout=subprocess.PIPE, text=True)
        assert proc.stdout.readline().strip() == "held"
        return proc

    driver_root = tmp_path / "d"
    proc = holder(driver_root, "pipeline_agents.engineering.driver")
    try:
        assert lock_holder(driver_root) == proc.pid and is_driver_of(proc.pid, driver_root)
        assert not is_driver_of(proc.pid, tmp_path / "elsewhere")
        out = request_stop(driver_root, "operator")
        assert out["driver_signalled"] == proc.pid
        assert proc.wait(timeout=10) == -signal.SIGTERM
    finally:
        proc.kill()
    other_root = tmp_path / "o"
    other = holder(other_root, "some.other.program")
    try:
        out = request_stop(other_root, "operator")
        assert out == {"requested": True, "driver_signalled": None, "lock_holder": other.pid}
        assert other.poll() is None  # not ours: never signalled
    finally:
        other.kill()
        other.wait()
    assert request_stop(tmp_path / "free", "x")["lock_holder"] is None


def test_a_lost_terminal_does_not_end_the_supervision(tmp_path):
    sup = Scripted(tmp_path, [FINISH])
    detached = []
    sup.detach_output = lambda: detached.append(True)
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        sup.install()
        signal.getsignal(signal.SIGHUP)(signal.SIGHUP, None)
    finally:
        for s, h in saved.items():
            signal.signal(s, h)
    assert detached == [True] and not sup.stop_requested
    assert events(tmp_path) == ["hangup"]
    assert sup.run()["outcome"] == "finished"


def test_status_shows_the_supervision_and_plans_in_progress(tmp_path):
    """2026-11-16: status did not show a replan planning for 40 minutes or a live supervisor."""
    import os
    import time as _time

    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.supervise import record

    root = tmp_path / "run"
    (root / "runtime").mkdir(parents=True)
    record(root, "start", attempt=2, pid=os.getpid(), seconds=3600, code="/x/pipeline-wt-pin47")
    replan = root / "plans" / "obj" / "replan-3" / "round-1-plan"
    replan.mkdir(parents=True)
    (replan / "events.jsonl").write_text('{"type": "assistant"}\n{"type": "tool"}\n'
                                         '{"type": "tool"}\n')
    done = root / "plans" / "obj" / "replan-2"
    (done / "round-1-plan").mkdir(parents=True)
    (done / "outcome.json").write_text("{}")
    (root / "plans" / "stopped-obj-before-x" / "round-1-plan").mkdir(parents=True)
    premises = root / "plans" / "obj" / "replan-4" / "round-1-premises" / "01-item-test_x"
    premises.mkdir(parents=True)
    lines = driver.activity(root, now=_time.time())
    assert lines[0].startswith(f"supervision: driver pid {os.getpid()} running (start 2, "
                               "code pipeline-wt-pin47, stops dispatching at about")
    assert "planning in progress: obj/replan-3 round-1-plan: 2 tool calls" in lines[1]
    assert lines[2] == ("planning in progress: obj/replan-4 round-1-premises: 1 premise "
                        "adjudication(s); latest: not started")
    assert len(lines) == 3  # finished and set-aside plans are not in progress
    record(root, "start", attempt=3, pid=2**22 + 12345, seconds=10, code="/x/pin48")
    assert "not running" in driver.activity(root)[0]
    assert driver.activity(tmp_path / "empty") == []


def test_driver_topology_is_the_engineering_pool():
    """D149: `driver topology` prints the pool engineering runs use (27B 2 x 48K slots, Ornith
    32K slots), valid for the pool runtime."""
    from pipeline_agents import pool_runtime as pr
    from pipeline_agents.engineering.driver import engineering_topology

    topology = {s["name"]: s for s in engineering_topology()}
    assert topology["manager"]["ctx_per_slot"] == 49152
    assert topology["ornith"]["ctx_per_slot"] == 32768
    for spec in engineering_topology():
        pr.ServerSpec(**spec).validate()


def test_a_pin_is_a_checked_worktree_with_the_shared_runs_and_written_pin_files(tmp_path):
    """D162: deploying code to supervised runs is one step."""
    import subprocess as sp

    from pipeline_agents.engineering.supervise import make_pin

    main = tmp_path / "main"
    main.mkdir()
    sp.run(["git", "init", "-q", str(main)], check=True)
    (main / "a.txt").write_text("a")
    (main / "runs").mkdir()
    (main / "runtimes").mkdir()
    sp.run(["git", "-C", str(main), "add", "a.txt"], check=True)
    sp.run(["git", "-C", str(main), "-c", "user.name=t", "-c", "user.email=t@t", "commit",
            "-qm", "a"], check=True)  # fmt: skip
    (tmp_path / "pipeline-wt-pin7").mkdir()  # an older pin: the next one is 8
    root = main / "runs" / "r"
    out = make_pin(main, "HEAD", [root], parent=tmp_path)
    assert out["worktree"] == str(tmp_path / "pipeline-wt-pin8")
    assert (tmp_path / "pipeline-wt-pin8" / "runs").resolve() == (main / "runs").resolve()
    assert (tmp_path / "pipeline-wt-pin8" / "runtimes").resolve() == (main / "runtimes").resolve()
    assert (root / "runtime" / "code-pin").read_text().strip() == out["worktree"]
    head = sp.run(["git", "-C", out["worktree"], "rev-parse", "HEAD"], capture_output=True,
                  text=True).stdout.strip()  # fmt: skip
    assert head == out["commit"]


def test_a_driver_stopped_by_the_pool_ending_is_restarted_on_the_next_pool(tmp_path):
    """D166: a pool lives at most 12 h; a longer run continues on the next one."""
    from pipeline_agents.engineering.supervise import POOL_EXIT

    polls = {"n": 0}

    def deadline():
        polls["n"] += 1
        return 1000.0 if polls["n"] < 6 else 2000.0  # a new pool after a few polls

    sup = Scripted(tmp_path / "w", [f"import sys; sys.exit({POOL_EXIT})", FINISH],
                   pool_ready=lambda: True, pool_deadline=deadline)  # fmt: skip
    assert sup.run() == {"outcome": "finished", "starts": 2, "restarts": 0}
    assert "pool_rotation_wait" in events(tmp_path / "w")
    assert "pool_rotated" in events(tmp_path / "w") and "crash" not in events(tmp_path / "w")
    never = Scripted(tmp_path / "n", [f"import sys; sys.exit({POOL_EXIT})"],
                     pool_ready=lambda: True, pool_deadline=lambda: 1000.0, pool_wait=0.2)
    assert never.run()["outcome"] == "pool_unavailable"


def test_the_restart_bound_holds_within_a_window_not_over_the_whole_supervision(tmp_path,
                                                                                  monkeypatch):
    # D169: a multi-day supervision is not ended by unrelated crashes far apart; crashes close
    # together still hit the bound (the crash-loop bound is off here: these crashes are quick)
    monkeypatch.setattr(supervise, "LOOP_SECONDS", 0)
    spread = Scripted(tmp_path / "spread", [CRASH] * 3 + [FINISH], max_restarts=1,
                      restart_window=0.05)
    assert spread.run() == {"outcome": "finished", "starts": 4, "restarts": 3}
    close = Scripted(tmp_path / "close", [CRASH] * 3 + [FINISH], max_restarts=1)
    assert close.run() == {"outcome": "restart_limit", "starts": 2, "restarts": 1}
    gave_up = next(r for r in records(tmp_path / "close") if r["event"] == "gave_up")
    assert "within 12 h" in gave_up["reason"]


def test_a_driver_stopped_for_a_pool_drain_resumes_when_the_drain_ends(tmp_path):
    """D214: exit 77 waits while the pool drains (or is down for the window), then continues;
    an abandoned drain (the same pool) resumes the driver without waiting for a new pool."""
    from pipeline_agents.engineering.supervise import DRAIN_EXIT

    polls = {"n": 0}

    def draining():
        polls["n"] += 1
        return polls["n"] < 5

    sup = Scripted(tmp_path / "w", [f"import sys; sys.exit({DRAIN_EXIT})", FINISH],
                   pool_ready=lambda: True, pool_deadline=lambda: 1000.0)  # fmt: skip
    sup.draining = draining
    assert sup.run() == {"outcome": "finished", "starts": 2, "restarts": 0}
    seen = events(tmp_path / "w")
    assert "pool_drain_wait" in seen and "pool_drain_resumed" in seen and "crash" not in seen
