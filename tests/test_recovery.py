"""D93: interruption causes, budget grants and auditable reopening of blocked tasks."""

import json
import os
import signal
import subprocess
import sys
import textwrap

import pytest

from pipeline_agents.contracts import TaskSpec
from pipeline_agents.scheduler import STOP_MARKER, consume_stop_marker, write_stop_marker
from pipeline_agents.storage import MAX_GRANT, MAX_INTERRUPTIONS, MAX_OPERATOR_STOPS, Store


def spec(key="one", paths=("pkg",), deps=(), attempts=3):
    return TaskSpec(key, "Implement one thing", paths, key, "acceptance", deps,
                    max_attempts=attempts)


def interrupt(store, task, times, cause=None):
    for _ in range(times):
        assert store.claim(task, "worker") is not None
        store.recover(restart=True, cause=cause)


def events(store, task, kind):
    return [json.loads(r["data"]) for r in store.db.execute(
        "SELECT data FROM events WHERE task_id=? AND kind=? ORDER BY seq",
        (store.task(task)["id"], kind))]


def test_unknown_restarts_still_block_at_the_infrastructure_bound(tmp_path):
    s = Store(tmp_path / "state.db")
    t = s.create(spec())
    interrupt(s, t, MAX_INTERRUPTIONS)
    assert s.claim(t, "worker") is None
    assert s.task(t)["state"] == "blocked"
    (exhausted,) = events(s, t, "attempt_budget_exhausted")
    assert exhausted["limit"] == "interruptions" and exhausted["operator_stops"] == 0
    assert {e["cause"] for e in events(s, t, "worker_recovered")} == {"restart"}


def test_operator_stops_have_their_own_bound_and_are_never_charged(tmp_path):
    s = Store(tmp_path / "state.db")
    t = s.create(spec())
    interrupt(s, t, MAX_INTERRUPTIONS, cause="operator_stop")
    budget = s.budget(s.task(t))
    assert budget["infrastructure_interruptions"] == 0 and budget["charged_attempts"] == 0
    assert budget["exhausted"] is None
    interrupt(s, t, MAX_OPERATOR_STOPS - MAX_INTERRUPTIONS, cause="operator_stop")
    assert s.claim(t, "worker") is None  # an automated restarter cannot loop a task forever
    assert events(s, t, "attempt_budget_exhausted")[-1]["limit"] == "operator_stops"


def test_mixed_causes_count_only_unknown_ones_against_the_infrastructure_bound(tmp_path):
    s = Store(tmp_path / "state.db")
    t = s.create(spec())
    interrupt(s, t, 2, cause="operator_stop")
    interrupt(s, t, MAX_INTERRUPTIONS - 1)
    assert s.budget(s.task(t))["exhausted"] is None
    interrupt(s, t, 1)
    assert s.budget(s.task(t))["exhausted"] == "interruptions"


def test_reopen_grants_budget_without_resetting_any_counter(tmp_path):
    s = Store(tmp_path / "state.db")
    t = s.create(spec())
    interrupt(s, t, MAX_INTERRUPTIONS)
    assert s.claim(t, "worker") is None
    before = dict(s.task(t))
    with pytest.raises(ValueError):
        s.reopen(t, "   ", interruptions=1)  # a reason is required
    with pytest.raises(ValueError):
        s.reopen(t, "operator restarts", interruptions=0)  # would still be exhausted
    with pytest.raises(ValueError):
        s.reopen(t, "operator restarts", interruptions=MAX_GRANT + 1)
    out = s.reopen(t, "the three restarts were the operator's (session log)", interruptions=1)
    assert out["tasks"] == ["one"] and out["blocked_by"] == "attempt_budget_exhausted"
    after = s.task(t)
    assert after["state"] == "ready" and after["generation"] == before["generation"] + 1
    assert (after["attempts"], after["interruptions"], after["feedback"]) == (
        before["attempts"], before["interruptions"], before["feedback"])
    (record,) = events(s, t, "reopened")
    assert record["grant"] == {"attempts": 0, "interruptions": 1}
    assert record["budget_before"]["infrastructure_interruptions"] == MAX_INTERRUPTIONS
    assert s.claim(t, "worker") is not None  # claimable with the grant
    s.recover(restart=True)  # one more unknown interruption exhausts the grant
    assert s.claim(t, "worker") is None


def test_reopen_after_charged_exhaustion_and_its_limits(tmp_path):
    s = Store(tmp_path / "state.db")
    t = s.create(spec(attempts=1))
    gen = s.claim(t, "worker")
    s.reject(t, ["wrong"], gen)
    assert s.task(t)["state"] == "blocked"
    s.reopen(t, "the planned test was wrong (amended)", attempts=1)
    gen = s.claim(t, "worker")
    assert gen is not None
    s.reject(t, ["still wrong"], gen)
    assert s.task(t)["state"] == "blocked"  # the grant was used, not a reset
    s.reopen(t, "second reason", attempts=1)
    gen = s.claim(t, "worker")
    s.reject(t, ["again"], gen)
    with pytest.raises(PermissionError):
        s.reopen(t, "third time", attempts=1)  # MAX_REOPENS


def test_only_budget_and_dependency_blocks_can_be_reopened(tmp_path):
    s = Store(tmp_path / "state.db")
    t = s.create(spec())
    s.cancel(t, "operator decision")
    with pytest.raises(PermissionError):
        s.reopen(t, "undo the cancel", attempts=1)
    u = s.create(spec("two", ("other",)))
    with pytest.raises(PermissionError):
        s.reopen(u, "not blocked", attempts=1)


def test_reopening_a_prerequisite_reopens_its_dependency_blocked_dependents(tmp_path):
    s = Store(tmp_path / "state.db")
    a = s.create(spec("a", ("pkg/a",)))
    b = s.create(spec("b", ("pkg/b",), ("a",)))
    interrupt(s, a, MAX_INTERRUPTIONS)
    assert s.claim(a, "worker") is None
    assert s.claim(b, "worker") is None and s.task(b)["state"] == "blocked"
    with pytest.raises(PermissionError):
        s.reopen(b, "dependent first", attempts=1)  # its prerequisite is still blocked
    out = s.reopen(a, "operator restarts", interruptions=1)
    assert out["tasks"] == ["a", "b"]
    assert s.task(b)["state"] == "ready"
    assert s.claim(b, "worker") is None  # still waits for a to integrate
    assert s.task(b)["state"] == "ready"


def test_stop_marker_is_consumed_once(tmp_path):
    assert consume_stop_marker(tmp_path) is None
    write_stop_marker(tmp_path, 15)
    assert (tmp_path / STOP_MARKER).exists()
    assert consume_stop_marker(tmp_path) == "operator_stop"
    assert consume_stop_marker(tmp_path) is None
    (tmp_path / STOP_MARKER).write_text("{broken")
    assert consume_stop_marker(tmp_path) is None and not (tmp_path / STOP_MARKER).exists()


def test_sigterm_to_the_driver_leaves_a_marker_and_still_terminates(tmp_path):
    code = textwrap.dedent(f"""
        import time
        from pathlib import Path
        from pipeline_agents.engineering.driver import install_stop_marker
        install_stop_marker(Path({str(tmp_path)!r}))
        print("ready", flush=True)
        time.sleep(30)
    """)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, env=env)
    assert p.stdout.readline().strip() == b"ready"
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=10) == -signal.SIGTERM  # dies by the signal, as before
    marker = json.loads((tmp_path / "runtime" / STOP_MARKER).read_text())
    assert marker["pid"] == p.pid and marker["signal"] == signal.SIGTERM


def test_driver_reopen_returns_the_objective_item_and_sync_self_heals(tmp_path):
    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.objectives import Objectives

    root = tmp_path / "run"
    (root / "runtime").mkdir(parents=True)
    store = Store(root / "runtime" / "state.db")
    t = store.create(spec("item-a", ("pkg/a",)))
    interrupt(store, t, MAX_INTERRUPTIONS)
    assert store.claim(t, "worker") is None
    obj = Objectives(root / "objectives.db")
    obj.create("goal", "Goal")
    obj.add_item("goal", "item-a", "A", "feature", {"objective": "x", "scope": ["pkg/a"],
                                                     "checks": "c"})
    obj._set("item-a", "blocked", {"attempts": 3}, task_key="item-a")
    obj.close()
    store.close()
    out = driver.reopen(root, "item-a", "operator restarts", interruptions=1)
    assert out["items"] == ["item-a"]
    obj = Objectives(root / "objectives.db")
    assert obj.item("item-a")["state"] == "submitted"
    assert any("reopened" in d["text"] for d in obj.db.execute("SELECT text FROM decisions"))
    # a reopening interrupted between the two stores is completed by the next sync
    obj._set("item-a", "blocked")
    store = Store(root / "runtime" / "state.db")
    obj.sync("goal", store)
    assert obj.item("item-a")["state"] == "submitted"
    store.close()
    obj.close()


# ---------------------------------------------------------------- D96: item size
def test_items_too_large_for_one_session_must_be_split_or_justified():
    from pipeline_agents.engineering.planner import item_problems, normalize_item, size_reasons

    files = {"tinydb/database.py": "", "tinydb/table.py": "", "tinydb/__init__.py": "",
             "tests/test_x.py": ""}
    base = {"key": "transactions", "title": "Transactions", "kind": "feature",
            "objective": "Add atomic multi-table transactions to TinyDB with deferred events.",
            "scope": ["tinydb/transactions.py", "tinydb/database.py", "tinydb/__init__.py",
                      "tests/test_tx.py"],
            "provides": [f"tinydb/transactions.py::Transaction.m{i}(self)" for i in range(5)],
            "tests": "def test_x():\n    assert False\n", "tier": "manager"}
    big = normalize_item(base)
    assert size_reasons(big, files) == ["it provides 5 symbols (at most 4 per session)"]
    assert any("too large for one implementation session" in p
               for p in item_problems(big, files))
    justified = normalize_item({**base, "indivisible": "The commit and rollback paths share "
                                "one snapshot; splitting them leaves an untestable half."})
    assert not any("too large" in p for p in item_problems(justified, files))
    wide = normalize_item({**base, "provides": [], "scope": [
        "tinydb/transactions.py", "tinydb/database.py", "tinydb/table.py"]})
    assert size_reasons(wide, files) == [
        "it creates tinydb/transactions.py and also changes tinydb/database.py, tinydb/table.py"]
    small = normalize_item({**base, "provides": base["provides"][:4],
                            "scope": ["tinydb/transactions.py", "tinydb/__init__.py"]})
    assert size_reasons(small, files) == []  # an __init__ export is not a second module


# ---------------------------------------------------------------- D97: replan inheritance
def test_a_replan_item_inherits_the_blocked_items_work(tmp_path):
    from test_engineering_session import Scripted

    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.engineering.objectives import Objectives
    from pipeline_agents.engineering.planner import Goal, adopt_plan, normalize_item
    from pipeline_agents.engineering.toolloop import Limits
    from pipeline_agents.repository import create_repository, git, worktree

    root = tmp_path / "run"
    (root / "runtime").mkdir(parents=True)
    (root / "inference").mkdir()
    repo = create_repository(tmp_path / "src", {"pkg/__init__.py": "", "pkg/a.py": "A = 1\n",
                                                "pkg/b.py": "B = 1\n"})
    (root / "repo.git").symlink_to(repo)
    base = git(repo, "rev-parse", "refs/heads/main")
    wt = tmp_path / "wt"
    worktree(repo, wt, base)
    (wt / "pkg" / "a.py").write_text("A = 2  # the blocked item's work\n")
    (wt / "pkg" / "b.py").write_text("B = 2  # the blocked item's work\n")
    git(wt, "add", "-A")
    git(wt, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "candidate")
    cand = git(wt, "rev-parse", "HEAD")
    store = Store(root / "runtime" / "state.db")
    t = store.create(spec("old-item", ("pkg",), attempts=1))
    gen = store.claim(t, "worker")
    store.submit(t, gen, base, cand)
    store.reject(t, ["bug: a listener failure leaves the db half-closed"])
    store.close()
    obj = Objectives(root / "objectives.db")
    obj.create("goal", "Goal")
    obj.add_item("goal", "old-item", "Old", "feature", {"objective": "x", "scope": ["pkg"],
                                                         "checks": "c"})
    obj._set("old-item", "blocked", {}, task_key="old-item")
    preds = driver.predecessors(root, obj, "goal")
    assert preds == [{"item": "old-item", "task": "old-item", "candidate": cand, "base": base,
                      "paths": ["pkg/a.py", "pkg/b.py"],
                      "reason": "bug: a listener failure leaves the db half-closed",
                      "review_rejected": False}]  # D117: no review event in this fixture
    goal = Goal("goal", "Goal", "the goal", "def test_g():\n    assert True\n")
    item = normalize_item({"key": "new-a", "title": "A again", "kind": "feature",
                           "objective": "Change A and fix the failure path of the old item.",
                           "scope": ["pkg/a.py"], "tests": "def test_a():\n    assert 0\n"})
    other = normalize_item({**item, "key": "new-c", "scope": ["pkg/c.py"]})
    adopt_plan(obj, goal, {"approved": True, "items": [item, other], "round": 1}, base,
               ("",), predecessors=preds)  # fmt: skip
    record = json.loads(obj.item("new-a")["spec"])["record"]
    assert record["inherits"][0]["candidate"] == cand
    assert "inherits" not in json.loads(obj.item("new-c")["spec"])["record"]
    # work that blocked an earlier item goes to the manager tier (D112 session)
    assert json.loads(obj.item("new-a")["spec"])["tier"] == "manager"
    assert json.loads(obj.item("new-c")["spec"])["tier"] == item["tier"]
    obj.close()

    client = Scripted([[("submit", {"summary": "kept the inherited change"})]])
    adapter = EngineerAdapter(root / "inference", client, "engineer/m/implementer", None,
                              limits=Limits(max_steps=3, final_tool="submit"))
    context, _, _ = engineering_context(repo, {"id": "task-new"},
                                        {"objective": "x", "paths": ["pkg/a.py"],
                                         "checks": ""}, record, base, "manager", "implement",
                                        ())  # fmt: skip
    candidate = adapter.implement(context)
    assert candidate.files == {"pkg/a.py": "A = 2  # the blocked item's work\n"}
    prompt = client.prompts[0][1]["content"]
    assert "WORK INHERITED FROM A BLOCKED ITEM" in prompt and "half-closed" in prompt
    assert "pkg/b.py" not in candidate.files  # outside this item's scope

    # main changed pkg/a.py since the predecessor's base: shown as a diff, not applied
    wt2 = tmp_path / "wt2"
    worktree(repo, wt2, base)
    (wt2 / "pkg" / "a.py").write_text("A = 3  # a prerequisite integrated since\n")
    git(wt2, "add", "-A")
    git(wt2, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "main moved")
    moved = git(wt2, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/heads/main", moved)
    client = Scripted([[("view", {"target": "pkg/a.py"})], [("diff", {})]])
    adapter = EngineerAdapter(root / "inference", client, "engineer/m/implementer", None,
                              limits=Limits(max_steps=2))
    context, _, _ = engineering_context(repo, {"id": "task-new2"},
                                        {"objective": "x", "paths": ["pkg/a.py"],
                                         "checks": ""}, record, moved, "manager", "implement",
                                        ())  # fmt: skip
    with pytest.raises(RuntimeError, match="changed files: none"):
        adapter.implement(context)
    prompt = client.prompts[0][1]["content"]
    assert "NOT applied (main changed these files since" in prompt and "A = 2" in prompt


# ---------------------------------------------------------------- D98: verification and probes
def test_objective_probe_findings_need_an_approving_reviews_acceptance(tmp_path, monkeypatch):
    from pipeline_agents.engineering import faultprobe, planner
    from pipeline_agents.engineering.faultprobe import ProbeFinding, ProbeReport

    sessions = tmp_path / "inference"
    review = sessions / "review-abc-1"
    review.mkdir(parents=True)
    (review / "task.md").write_text(
        "FAULT PROBES TO ANSWER\n"
        "[P1] PARTIAL in pkg/t.py::T.close (line 12: `self._emit('close')`), raising "
        "RuntimeError there, test t: detail\n"
        "[P2] SWALLOWED in pkg/t.py::T.flush (line 30: `self._write(x)`), raising OSError "
        "there, test t: detail\n")
    (review / "result.json").write_text(json.dumps({"review": {"approved": True,
        "probe_answers": [{"id": "P1", "assessment": "acceptable", "reason": "r"},
                          {"id": "P2", "assessment": "acceptable", "reason": "r"}]}}))
    rejected = sessions / "failure-review-abc-2"
    rejected.mkdir()
    (rejected / "task.md").write_text((review / "task.md").read_text())
    (rejected / "result.json").write_text(json.dumps({"review": {"approved": False,
        "probe_answers": [{"id": "P2", "assessment": "defect", "reason": "fail open"}]}}))
    answers = planner.reviewed_probe_answers(sessions)
    assert answers == {("partial", "pkg/t.py::T.close", "self._emit('close')"): "acceptable",
                       ("swallowed", "pkg/t.py::T.flush", "self._write(x)"): "defect"}

    def finding(kind, target, text, line):
        return ProbeFinding("P1", kind, target, line, text, "", "t", "d")

    report = ProbeReport(True, findings=[finding("partial", "pkg/t.py::T.close",
                                                 "self._emit('close')", 40)])
    monkeypatch.setattr(faultprobe, "probe_change", lambda *a, **k: report)

    class Tests:
        def evaluate(self, *a, **k):
            from pipeline_agents.engineering.testrun import Evaluation, Regression, TestReport
            return Evaluation(TestReport(True, {"t": "pass"}, reported=True), Regression(),
                              {"checks/x": "pass"}, [])

        def probe(self, *a, **k):
            return report

    from pipeline_agents.engineering.objectives import Objectives

    obj = Objectives(tmp_path / "o.db")
    obj.create("g", "G")
    obj.set_acceptance("g", "def test_x():\n    assert True\n", "base")
    obj.add_item("g", "a", "A", "feature", {"objective": "x", "scope": ["pkg/t.py"],
                                            "checks": "c"})
    obj._set("a", "integrated")
    monkeypatch.setattr(planner, "new_cycles", lambda a, b: [])
    import pipeline_agents.repository as repository
    monkeypatch.setattr(repository, "git", lambda *a: "head")
    import pipeline_agents.engineering.impact as impact
    monkeypatch.setattr(impact, "new_diagnostics", lambda a, b: [])
    monkeypatch.setattr(impact, "new_stubs", lambda a, b, c: [])
    files = lambda c: {"pkg/t.py": "x = 1\n" if c == "base" else "x = 2\n"}  # noqa: E731
    run = lambda: planner.verify_objective(obj, "g", Tests(), tmp_path, lambda c: None, ("",),  # noqa: E731
                                           files, sessions=sessions)
    ok = run()
    assert ok["verified"] and ok["unreviewed_probe_findings"] == []  # moved line, same text
    report.findings = [finding("swallowed", "pkg/t.py::T.flush", "self._write(x)", 30),
                       finding("partial", "pkg/t.py::T.open", "self._emit('open')", 3)]
    bad = run()
    assert not bad["verified"] and len(bad["unreviewed_probe_findings"]) == 2
    obj.close()


# ---------------------------------------------------------------- D99: stalled drafts
def test_two_sessions_that_leave_the_draft_unchanged_are_a_stall():
    from pipeline_agents.scheduler import stalled_drafts

    def fail(draft, tests="FAILED (3 passed, 1 failed)"):
        return ("Implementation failure: Engineering session ended without a submission "
                f"[timeout] after 40 tool calls; changed files: ['a.py']; last test run: "
                f"{tests}; draft {draft}. (session x)")

    assert stalled_drafts([fail("abc123def456"), fail("abc123def456")])
    assert not stalled_drafts([fail("abc123def456"), fail("0123456789ab")])  # progress
    assert not stalled_drafts([fail("abc123def456")])
    assert not stalled_drafts(["bug at x: review", fail("abc123def456")])
    assert stalled_drafts([fail("none"), fail("none")])  # two sessions that changed nothing


# ---------------------------------------------------------------- D122: progress grants
def _no_submission(passed, of, fp="abc"):
    return ("Implementation failure: Engineering session ended without a submission [timeout: "
            f"session time limit] after 27 tool calls; changed files: ['a.py']; last test run: "
            f"FAILED; draft tests: {passed} of {of} pass; draft {fp}. (session s)")


def test_progress_is_read_from_the_drafts_scores():
    from pipeline_agents.scheduler import draft_scores, progressing

    history = [_no_submission(4, 14), _no_submission(9, 14),
               "Planned test amended by the platform: test_x", _no_submission(12, 14)]
    assert draft_scores(history) == [(4, 14), (9, 14), (12, 14)]
    assert progressing(history) == [(9, 14), (12, 14)]
    assert progressing(history[:1]) is None  # one session says nothing about progress
    assert progressing(history + [_no_submission(12, 14)]) is None  # no gain: stalled
    assert progressing(history + [_no_submission(3, 14)]) is None  # regressed
    assert progressing([_no_submission(9, 14), _no_submission(14, 14)]) is None  # done
    reviewed = [_no_submission(4, 14), "bug at a.py: wrong", _no_submission(9, 14)]
    assert progressing(reviewed) is None  # a review outcome ends the run of sessions
    unscored = _no_submission(4, 14).replace("; draft tests: 4 of 14 pass", "")
    assert progressing([unscored, _no_submission(9, 14)]) is None


def test_a_progress_grant_is_bounded_and_adds_one_attempt(tmp_path):
    from pipeline_agents.storage import MAX_PROGRESS_GRANTS

    store = Store(tmp_path / "s.db")
    t = store.create(spec("core", attempts=1))
    task = store.task(t)
    assert store.budget(task)["max_attempts"] == 1
    for _ in range(MAX_PROGRESS_GRANTS):
        assert store.grant_progress(t, [(4, 14), (9, 14)])
    assert not store.grant_progress(t, [(9, 14), (12, 14)])
    budget = store.budget(store.task(t))
    assert budget["max_attempts"] == 1 + MAX_PROGRESS_GRANTS and budget["reopens"] == 0
    grants = events(store, t, "progress_granted")
    assert grants[0] == {"grant": {"attempts": 1}, "scores": [[4, 14], [9, 14]],
                         "from_state": "ready"}
    # a deterministic block (not the attempt bound) is never reopened by a progress grant
    d = store.create(spec("det", attempts=3))
    assert store.block(d, store.task(d)["generation"], "context over budget")
    assert not store.grant_progress(d, [(1, 3), (2, 3)])
    assert store.task(d)["state"] == "blocked"
    store.close()


def test_an_inherited_item_is_told_how_much_of_its_tests_the_applied_work_passes(tmp_path):
    """2026-11-16 (TinyDB replan 3): the inherited work passed every planned test of the item
    and its implementer was not told; continuations are (D115)."""
    from test_engineering_session import Scripted

    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.engineering.testrun import TestReport
    from pipeline_agents.engineering.toolloop import Limits
    from pipeline_agents.repository import create_repository, git, worktree

    repo = create_repository(tmp_path / "src", {"pkg/__init__.py": "", "pkg/a.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")
    wt = tmp_path / "wt"
    worktree(repo, wt, base)
    (wt / "pkg" / "a.py").write_text("A = 2\n")
    git(wt, "add", "-A")
    git(wt, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "candidate")
    cand = git(wt, "rev-parse", "HEAD")
    record = {"inherits": [{"item": "old", "candidate": cand, "base": base,
                            "paths": ["pkg/a.py"], "reason": "timed out"}]}
    seen = []

    class Tests:
        work = str(tmp_path / "work")

        def run(self, commit, overlay, files, checks=None, probe=None):
            seen.append(dict(overlay))
            ok = overlay.get("pkg/a.py") == "A = 2\n"
            return TestReport(ok, {"checks/test_acceptance.py::test_a": "pass" if ok else "fail",
                                   "checks/test_acceptance.py::test_b": "pass" if ok else "fail"},
                              reported=True)

    for tests, expected in ((Tests(), "ON THE APPLIED WORK 2 of 2 of this task's acceptance "
                                      "tests pass now"), (None, None)):
        client = Scripted([[("view", {"target": "pkg/a.py"})]])
        adapter = EngineerAdapter(tmp_path / f"inf-{bool(tests)}", client, "engineer/m/impl",
                                  tests, limits=Limits(max_steps=1))
        context, _, _ = engineering_context(repo, {"id": "task-x"},
                                            {"objective": "x", "paths": ["pkg/a.py"],
                                             "checks": "def test_a():\n    pass\n"}, record,
                                            base, "manager", "implement", ())  # fmt: skip
        with pytest.raises(RuntimeError):
            adapter.implement(context)
        prompt = client.prompts[0][1]["content"]
        assert "WORK INHERITED FROM A BLOCKED ITEM" in prompt
        if expected:
            assert expected in prompt and "submit unless you find a defect" in prompt
            assert {"pkg/a.py": "A = 2\n"} in seen
        else:
            assert "ON THE APPLIED WORK" not in prompt


def test_an_acceptable_answer_in_a_rejecting_review_is_not_a_defect(tmp_path):
    """D265 (live 11-24, cachetools-purge-expired): two reviews rejected the change for other
    reasons but judged the purge_expired probe findings `acceptable`; a later review approved and
    accepted the same findings. The rejecting reviews' acceptable answers counted as `defect`,
    which no approval overrides, so verification failed on findings every review accepted."""
    from pipeline_agents.engineering import planner

    sessions = tmp_path / "inference"
    task = ("FAULT PROBES TO ANSWER\n"
            "[P1] PARTIAL in src/c/_expired.py::purge_expired (line 99: `link.unlink()`), "
            "raising RuntimeError there, test t: detail\n")
    for name, approved in (("review-a-1", False), ("review-b-2", True)):
        d = sessions / name
        d.mkdir(parents=True)
        (d / "task.md").write_text(task)
        (d / "result.json").write_text(json.dumps({"review": {"approved": approved,
            "probe_answers": [{"id": "P1", "assessment": "acceptable", "reason": "r"}]}}))
    sig = ("partial", "src/c/_expired.py::purge_expired", "link.unlink()")
    assert planner.reviewed_probe_answers(sessions) == {sig: "acceptable"}
    (sessions / "review-b-2" / "result.json").unlink()  # only the rejecting review answered
    assert planner.reviewed_probe_answers(sessions) == {}  # no decision, not a defect
