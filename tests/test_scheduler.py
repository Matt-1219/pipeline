# ruff: noqa: E501
"""Hierarchical scheduler (ADR-020): routing, escalation, disagreement, cancellation,
stale leases, crash recovery and path-disjoint rebase. Fixtures only; no models.

Acceptance checks really execute (a local unittest subprocess on trusted fixture code),
so wrong worker output genuinely fails its gate."""

import json
import os
import re
import subprocess
import sys
import threading
import time

import pytest

from pipeline_agents.contracts import (
    Candidate,
    CheckResult,
    ContextRequested,
    Finding,
    Review,
    TaskSpec,
)
from pipeline_agents.evidence import audit, export_run
from pipeline_agents.integration import Integrator
from pipeline_agents.repository import commit_candidate, create_repository, git, worktree
from pipeline_agents.scheduler import ASSIGNMENT_FIELDS, MANAGERS, WORKERS, Scheduler, metrics
from pipeline_agents.storage import Store

ASSIGN = {k: f"fixture {k}" for k in ASSIGNMENT_FIELDS} | {
    "context": {"files": [], "interfaces": [], "examples": []}
}


class LocalChecks:
    """Runs the acceptance module against the workspace (trusted fixture code only)."""

    def check(self, workspace, checks):
        env = dict(os.environ, PYTHONPATH=str(workspace), PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(checks), "-p", "test_*.py"],
            capture_output=True, text=True, env=env, timeout=60, cwd=checks,
        )  # fmt: skip
        return CheckResult(r.returncode == 0, r.stdout + r.stderr, 0.0, {"inference": "fixture"})


def checks_for(module, func, value):
    return (
        f"import unittest\nfrom {module} import {func}\n"
        f"class T(unittest.TestCase):\n def test(self): self.assertEqual({func}(), {value!r})\n"
    )


class Fleet:
    """Fixture adapters keyed by agent. ``answers[(agent, path)]`` overrides the output."""

    def __init__(self, answers=None, reject_by=None, on_review=None, over_budget=(),
                 on_implement=None, last_drafts=None):  # fmt: skip
        self.answers, self.reject_by = answers or {}, reject_by or set()
        self.last_drafts = last_drafts or {}  # agent -> files a failed session leaves (D66)
        self.over_budget = set(over_budget)
        self.on_implement = on_implement
        self.contexts = []
        self.on_review = on_review
        self.calls, self.lock = [], threading.Lock()

    def __call__(self, agent, model, role):
        fleet = self

        class Adapter:
            identity = f"fixture/{agent}"

            def implement(self, context):
                path = context.paths[0]
                with fleet.lock:
                    fleet.calls.append((agent, "implement", path))
                    fleet.contexts.append((agent, context))
                if agent in fleet.over_budget:
                    raise ValueError("Context exceeds the Phase B bounded prompt budget")
                self.last_draft = fleet.last_drafts.get(agent)
                if self.last_draft is not None:
                    raise RuntimeError("SDK conversation failed. [no_submit] after 8 tool calls")
                if fleet.on_implement:
                    fleet.on_implement(agent, context)
                module = path[:-3]
                specified = re.search(r"returning '([^']*)'", context.objective).group(1)
                value = fleet.answers.get((agent, path), specified)
                body = f"def {module}():\n    return {value!r}\n"
                return Candidate({path: body}, "fixture discovery", f"{agent} implement")

            def review(self, context, candidate):
                with fleet.lock:
                    fleet.calls.append((agent, "review", context.paths[0]))
                if fleet.on_review:
                    fleet.on_review(context)
                if agent in fleet.reject_by:
                    return Review(False, (Finding("bug", "x", "fixture rejection"),))
                return Review(True)

        return Adapter()


def setup(tmp_path, fleet, **kw):
    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    sched = Scheduler(tmp_path / "runtime", repo, fleet, LocalChecks, poll=0.02,
                      health=lambda: (True, "fixture"), **kw)  # fmt: skip
    return repo, sched


def spec(name, value=None, deps=(), attempts=4, checks=None):
    value = value or name
    return TaskSpec(name, f"implement {name}() returning {value!r}", (f"{name}.py",),
                    f"{name}.{name}", checks or checks_for(name, name, value), deps, attempts)  # fmt: skip


def events(store, kind):
    return list(store.db.execute("SELECT * FROM events WHERE kind=?", (kind,)))


def units(store):
    rows = store.db.execute(
        "SELECT t.key, a.kind, a.agent FROM assignments a JOIN tasks t ON t.id=a.task_id"
    )
    return {(r["key"], r["kind"]): r["agent"] for r in rows}  # fmt: skip


def test_routing_workers_implement_bounded_managers_complex_cross_review(tmp_path):
    repo, s = setup(tmp_path, Fleet())
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    s.submit(spec("beta"), "complex", "manager-engineering")
    s.submit(spec("gamma", deps=("alpha", "beta")), "critical", "manager-research")
    summary = s.run(max_seconds=120)
    assert summary["states"] == {"integrated": 3} and summary["escalations"] == 0
    u = units(s.store)
    assert u[("alpha", "implement")] in WORKERS
    # A 27B manager gates worker work: the owner, or the idle one if the owner is busy
    # (fallback, ADR-020), so which manager depends on timing (flaked 1 in 7 when strict).
    assert u[("alpha", "review")] in MANAGERS
    assert u[("beta", "implement")] == "manager-engineering"
    assert u[("beta", "review")] == "manager-research"  # cross-manager review
    assert u[("gamma", "implement")] == "manager-research"
    assert u[("gamma", "review")] == "manager-engineering"
    assert audit(export_run(tmp_path))["invariants_hold"]
    # Delegation is recorded in durable mailboxes and fully acknowledged.
    assert {r["state"] for r in s.store.db.execute("SELECT state FROM messages")} == {"acked"}


def test_bounded_task_requires_complete_assignment(tmp_path):
    _, s = setup(tmp_path, Fleet())
    with pytest.raises(ValueError, match="bounded worker assignment"):
        s.submit(spec("alpha"), "bounded", "manager-research", {"purpose": "x"})
    tid = s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    assert s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN) == tid  # idempotent
    assert "BOUNDED ASSIGNMENT" in json.loads(s.store.task(tid)["spec"])["objective"]


def test_failed_worker_escalates_to_manager_who_corrects_it(tmp_path):
    # Every worker answers wrongly; the manager answers correctly.
    _, s = setup(tmp_path, Fleet(answers={(w, "alpha.py"): "wrong" for w in WORKERS}))
    s.submit(spec("alpha"), "bounded", "manager-engineering", ASSIGN)
    summary = s.run(max_seconds=120)
    assert summary["states"] == {"integrated": 1}
    assert summary["escalations"] == 1 and summary["worker_failures"] == 1
    t = s.store.task("alpha")
    assert t["attempts"] == 2
    assert (
        s.store.db.execute("SELECT owner FROM tasks").fetchone()
        and units(s.store)[("alpha", "implement")] == "manager-engineering"
    )
    feedback = json.loads(t["feedback"])
    assert any("ESCALATED from worker-1" in f and "'wrong'" in f for f in feedback)
    assert events(s.store, "escalated")
    u = units(s.store)
    assert u[("alpha", "review")] == "manager-research"  # manager work is cross-reviewed
    assert audit(export_run(tmp_path))["invariants_hold"]


def test_over_budget_worker_escalates_once_and_manager_over_budget_blocks(tmp_path):
    # hier-demo-1: an identical pre-inference refusal consumed 3 attempts in 6 s. Now a
    # worker escalates to its manager (no worker retry); a manager failure blocks.
    _, s = setup(tmp_path, Fleet(over_budget=WORKERS))
    s.submit(spec("alpha"), "bounded", "manager-engineering", ASSIGN)
    s.submit(spec("beta"), "complex", "manager-research")
    s.agents.ensure_roster()
    summary = s.run(max_seconds=60)
    assert s.store.task("alpha")["state"] == "integrated"
    assert summary["escalations"] == 1
    assert [r["agent"] for r in s.store.db.execute(
        "SELECT agent FROM assignments a JOIN tasks t ON t.id=a.task_id "
        "WHERE t.key='alpha' AND kind='implement' ORDER BY started")] == [
        "worker-1", "manager-engineering"]  # fmt: skip
    _, s2 = setup(tmp_path / "m", Fleet(over_budget=MANAGERS))
    s2.submit(spec("gamma"), "complex", "manager-research")
    s2.run(max_seconds=60)
    t = s2.store.task("gamma")
    assert t["state"] == "blocked" and t["attempts"] == 1
    (e,) = events(s2.store, "blocked_nonretryable")
    assert "prompt budget" in json.loads(e["data"])["reason"]
    assert audit(export_run(tmp_path / "m"))["invariants_hold"]


def test_worker_disagreement_escalates_instead_of_voting(tmp_path):
    _, s = setup(tmp_path, Fleet(answers={("worker-2", "beta.py"): "different"}))
    # alpha and beta are independent implementations of the same quantity "q".
    s.submit(spec("alpha", "q"), "bounded", "manager-research", ASSIGN)
    weak = "import unittest\nfrom beta import beta\nclass T(unittest.TestCase):\n def test(self): self.assertIsInstance(beta(), str)\n"
    s.submit(spec("beta", "q", checks=weak), "bounded", "manager-research", ASSIGN)
    differential = (
        "import unittest\nfrom alpha import alpha\nfrom beta import beta\n"
        "class D(unittest.TestCase):\n def test_agree(self): self.assertEqual(alpha(), beta())\n"
    )
    s.submit(spec("gamma", "q", deps=("alpha", "beta")), "bounded", "manager-research", ASSIGN,
             cross_check={"label": "alpha vs beta", "differential": differential})  # fmt: skip
    summary = s.run(max_seconds=120)
    assert summary["disagreements"] == 1 and summary["cross_checks_agreed"] == 0
    gamma = s.store.task("gamma")
    route = s.route(gamma["id"])
    assert route["tier"] == "manager" and route["escalations"] == 1
    assert units(s.store)[("gamma", "implement")] == "manager-research"
    assert gamma["state"] == "integrated"
    assert any("DISAGREE" in f for f in json.loads(gamma["feedback"]))


def test_cross_check_agreement_keeps_worker_tier(tmp_path):
    _, s = setup(tmp_path, Fleet())
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    differential = "import unittest\nfrom alpha import alpha\nclass D(unittest.TestCase):\n def test(self): self.assertEqual(alpha(), 'alpha')\n"
    s.submit(spec("gamma", deps=("alpha",)), "bounded", "manager-research", ASSIGN,
             cross_check={"label": "x", "differential": differential})  # fmt: skip
    summary = s.run(max_seconds=120)
    assert summary["cross_checks_agreed"] == 1 and summary["escalations"] == 0
    assert units(s.store)[("gamma", "implement")] in WORKERS


def test_cancel_ready_task_blocks_dependants(tmp_path):
    _, s = setup(tmp_path, Fleet())
    s.submit(spec("alpha"), "complex", "manager-research")
    s.submit(spec("beta", deps=("alpha",)), "complex", "manager-research")
    assert s.cancel("alpha", "operator") is True
    summary = s.run(max_seconds=60)
    assert summary["states"] == {"blocked": 2} and summary["cancelled"] == 1
    assert events(s.store, "dependency_blocked")
    assert s.cancel("alpha", "again") is False  # already cancelled: no-op


def test_cancel_during_review_refuses_late_acceptance(tmp_path):
    def cancel_mid_review(context):
        st = Store(tmp_path / "runtime" / "state.db")
        st.cancel(context.task_id, "operator cancelled during review")
        st.close()

    _, s = setup(tmp_path, Fleet(on_review=cancel_mid_review))
    s.submit(spec("alpha"), "complex", "manager-research")
    s.run(max_seconds=60)
    assert s.store.task("alpha")["state"] == "blocked"
    assert events(s.store, "stale_review_ignored")
    assert not events(s.store, "accepted") and not events(s.store, "integrated")


def test_cancel_integrated_work_is_refused(tmp_path):
    _, s = setup(tmp_path, Fleet())
    s.submit(spec("alpha"), "complex", "manager-research")
    s.run(max_seconds=60)
    with pytest.raises(PermissionError, match="Integrated"):
        s.cancel("alpha", "too late")


def test_stale_lease_is_recovered_and_old_holder_fenced(tmp_path):
    _, s = setup(tmp_path, Fleet())
    tid = s.submit(spec("alpha"), "complex", "manager-research")
    gen = s.store.claim(tid, "ghost-holder", now=time.time() - 1000, ttl=1)  # long expired
    s.store.recover()
    with pytest.raises(PermissionError):
        s.store.fence(tid, gen)  # the old holder cannot submit
    summary = s.run(max_seconds=60)
    assert summary["states"] == {"integrated": 1}
    t = s.store.task(tid)
    assert t["interruptions"] == 1
    assert units(s.store)[("alpha", "implement")] == "manager-research"


def test_crash_with_live_leases_recovers_without_duplicates(tmp_path):
    repo, s = setup(tmp_path, Fleet())
    ids = [s.submit(spec(n), "bounded", "manager-research", ASSIGN) for n in ("a1", "a2", "a3")]
    for i, tid in enumerate(ids):  # three live leases held by a scheduler that then died
        s.store.claim(tid, WORKERS[i])
    s.close()
    s2 = Scheduler(tmp_path / "runtime", repo, Fleet(), LocalChecks, poll=0.02,
                   health=lambda: (True, "fixture"))  # fmt: skip
    summary = s2.run(max_seconds=120)
    assert summary["states"] == {"integrated": 3} and summary["recoveries"] == 3
    assert all(t["interruptions"] == 1 and t["attempts"] == 2 for t in s2.store.tasks())
    assert summary["worker_failures"] == 0  # interruptions are never charged as failures
    assert audit(export_run(tmp_path))["invariants_hold"]
    assert len(git(repo, "for-each-ref", "refs/pipeline/integrated").splitlines()) == 3


def test_health_gate_holds_dispatch(tmp_path):
    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    s = Scheduler(tmp_path / "runtime", repo, Fleet(), LocalChecks, poll=0.02,
                  health=lambda: (False, "MemAvailable 10.0 GiB"))  # fmt: skip
    s.submit(spec("alpha"), "complex", "manager-research")
    summary = s.run(max_seconds=2)
    assert summary["reason"] == "deadline" and summary["states"] == {"ready": 1}
    assert len(events(s.store, "dispatch_held")) == 1


def test_parallel_disjoint_candidates_rebase_instead_of_rework(tmp_path):
    fleet = Fleet()
    _, s = setup(tmp_path, fleet, worker_slots=8)
    for i in range(8):
        s.submit(spec(f"m{i}"), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=180)
    assert summary["states"] == {"integrated": 8}
    assert summary["rebases"] >= 1 and summary["rejections"] == 0
    assert all(t["attempts"] == 1 for t in s.store.tasks())  # no conflict rework
    report = audit(export_run(tmp_path))
    assert report["invariants_hold"]
    implementers = {a for a, kind, _ in fleet.calls if kind == "implement"}
    assert len(implementers) >= 2 and implementers <= set(WORKERS)
    assert {a for a, kind, _ in fleet.calls if kind == "review"} <= set(MANAGERS)
    assert metrics(s.store)["assignments"]["rebase_check/deterministic"]["n"] >= 1


def test_integrator_refuses_tampered_rebase(tmp_path):
    """A rebase record whose bytes differ from the reviewed commit carries no review."""
    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    store = Store(tmp_path / "state.db")
    tid = store.create(spec("alpha"))
    gen = store.claim(tid, "worker-1")
    base = git(repo, "rev-parse", "main")
    worktree(repo, tmp_path / "w1", base)
    good = Candidate({"alpha.py": "def alpha():\n    return 'alpha'\n"}, "d", "s")
    reviewed = commit_candidate(tmp_path / "w1", good, ("alpha.py",))
    worktree(repo, tmp_path / "w2", base)
    evil = Candidate({"alpha.py": "def alpha():\n    return 'evil'\n"}, "d", "s")
    tampered = commit_candidate(tmp_path / "w2", evil, ("alpha.py",))
    approval = json.dumps({"approved": True, "findings": []})
    with store.transaction():
        store.db.execute("UPDATE tasks SET state='accepted', base_commit=?, candidate_commit=? WHERE id=?",
                         (base, tampered, tid))  # fmt: skip
        store.db.execute("INSERT INTO reviews VALUES('r1',?,?,?,?,?)",
                         (tid, gen, "manager-research", reviewed, approval))  # fmt: skip
        tree = git(repo, "rev-parse", tampered + "^{tree}")
        store.db.execute(
            "INSERT INTO checks VALUES('c1',?,?,?)", (tid, tree, json.dumps({"passed": True}))
        )
        store.db.execute("INSERT INTO rebases VALUES(?,?,?,?,?,?,?)",
                         (tid, gen, reviewed, tampered, base, base, time.time()))  # fmt: skip
    with pytest.raises(PermissionError, match="Independent approval missing"):
        Integrator(store, repo).integrate(tid)


def test_reconciliation_retired_when_independent_implementations_agree(tmp_path):
    _, s = setup(tmp_path, Fleet())
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    differential = "import unittest\nfrom alpha import alpha\nclass D(unittest.TestCase):\n def test(self): self.assertEqual(alpha(), 'alpha')\n"
    s.submit(spec("recon", deps=("alpha",)), "critical", "manager-research",
             cross_check={"label": "x", "differential": differential, "on_agree": "cancel"})  # fmt: skip
    summary = s.run(max_seconds=60)
    assert summary["cross_checks_agreed"] == 1 and summary["states"] == {
        "integrated": 1,
        "blocked": 1,
    }
    assert ("recon", "implement") not in units(s.store)  # never dispatched to a model


def test_manager_memory_is_curated_from_durable_records(tmp_path):
    _, s = setup(tmp_path, Fleet(answers={(w, "alpha.py"): "wrong" for w in WORKERS}))
    s.submit(spec("alpha"), "bounded", "manager-engineering", ASSIGN)
    s.run(max_seconds=120)
    memory = s.agents.memory_snapshot("manager-engineering")
    assert memory["integrated_tasks"] == ["alpha"]
    assert memory["escalations"][0]["task"] == "alpha" and memory["escalations"][0]["event_seq"]
    assert "Independent acceptance checks failed" in memory["failed_attempts"][0]["detail"]
    assert s.agents.memory_snapshot("manager-research")["integrated_tasks"] == []


def test_worker_review_falls_back_to_idle_manager(tmp_path):
    gate = threading.Event()

    class Slow(Fleet):
        def __call__(self, agent, model, role):
            inner = super().__call__(agent, model, role)
            if agent == "manager-research" and role == "implementer":
                original = inner.implement

                def implement(context):
                    gate.wait(20)
                    return original(context)

                inner.implement = implement
            return inner

    fleet = Slow()
    _, s = setup(tmp_path, fleet)
    s.submit(spec("busy"), "complex", "manager-research")  # keeps manager-research busy
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    threading.Timer(3, gate.set).start()
    summary = s.run(max_seconds=120)
    assert summary["states"] == {"integrated": 2}
    assert units(s.store)[("alpha", "review")] == "manager-engineering"


def setup_files(tmp_path, fleet, files):
    repo = create_repository(tmp_path / "project", {"README.md": "fixture", **files})
    return repo, Scheduler(tmp_path / "runtime", repo, fleet, LocalChecks, poll=0.02,
                           health=lambda: (True, "fixture"))  # fmt: skip


HELPER = {"helper/__init__.py": "", "helper/units.py": "def to_bps(x):\n    return x * 1e4\n"}


def test_worker_context_request_is_granted_once_by_its_manager(tmp_path):
    # The worker lacks helper/units.py, asks its manager, and gets exactly that file.
    def needs_helper(agent, context):
        if agent in WORKERS and "helper/units.py" not in context.files:
            raise ContextRequested(["helper/units.py"], "need the unit convention")

    fleet = Fleet(on_implement=needs_helper)
    _, s = setup_files(tmp_path, fleet, HELPER)
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    s.run(max_seconds=60)
    assert s.store.task("alpha")["state"] == "integrated"
    (req,) = s.store.db.execute("SELECT * FROM context_requests")
    assert req["decision"] == "granted" and req["decided_by"] == "manager-research"
    workers = [a for a, _ in fleet.contexts]
    assert workers[0] in WORKERS and workers[-1] in WORKERS  # no escalation needed
    assert "helper/units.py" in fleet.contexts[-1][1].files
    assert "helper/units.py" not in fleet.contexts[0][1].files
    assert audit(export_run(tmp_path))["context"]["requests"]["granted"] == 1


def test_repeated_context_request_escalates_instead_of_growing_worker_context(tmp_path):
    def always_more(agent, context):
        if agent in WORKERS:
            raise ContextRequested(["helper/units.py"], "still missing something")

    fleet = Fleet(on_implement=always_more)
    _, s = setup_files(tmp_path, fleet, HELPER)
    s.submit(spec("alpha", attempts=5), "bounded", "manager-engineering", ASSIGN)
    summary = s.run(max_seconds=60)
    assert s.store.task("alpha")["state"] == "integrated" and summary["escalations"] == 1
    decisions = [r["decision"] for r in s.store.db.execute(
        "SELECT decision FROM context_requests ORDER BY created")]  # fmt: skip
    assert decisions == ["granted", "declined", "escalated"]  # D64: one decline, then escalate
    assert fleet.contexts[-1][0] == "manager-engineering"
    assert fleet.contexts[-1][1].access == "manager"


def test_failed_worker_session_hands_its_last_draft_to_the_manager(tmp_path):
    """D66, cycle 27 T2 (2026-11-11): Ornith's session ended at its tool-call cap with a
    draft that failed one ic_decay case; the escalation told the 27B "The worker produced no
    candidate" and it started over. The last draft is now part of the hand-off."""
    draft = {"alpha.py": "def alpha():\n    return 'almost'  # worker draft\n"}
    fleet = Fleet(last_drafts={w: draft for w in WORKERS})
    _, s = setup_files(tmp_path, fleet, HELPER)
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=60)
    assert s.store.task("alpha")["state"] == "integrated" and summary["escalations"] == 1
    manager, context = fleet.contexts[-1]
    assert manager in MANAGERS
    handoff = context.feedback[-1]
    assert "The worker did not submit. Its last run_checks draft" in handoff
    assert "return 'almost'  # worker draft" in handoff and "no candidate" not in handoff
    (event,) = events(s.store, "worker_draft_handed_off")
    assert json.loads(event["data"])["paths"] == ["alpha.py"]
    assert len(list((tmp_path / "runtime").glob("draft-*.json"))) == 1


HELPER_STYLE = {**HELPER, "tests/test_units.py": "import unittest\n", "helper/rates.py":
                "def annualize(r, periods):\n    return r * periods\n"}


def test_second_context_request_is_declined_once_and_the_worker_implements(tmp_path):
    """D64, cycle 26 T3 (2026-11-11): after one grant (numkit/annualized.py,
    tests/test_costs.py) Ornith asked for another convention example
    (tests/test_annualized.py); the grant limit escalated the task to the 27B (673 s
    implementation, 1,448 s review). Now the first request past the limit is declined
    once, uncharged, with the requested files' signatures, and the worker continues."""
    calls = []

    def asks_twice(agent, context):
        if agent not in WORKERS:
            return
        calls.append(context)
        if len(calls) == 1:
            raise ContextRequested(["helper/units.py"], "need the unit convention")
        if len(calls) == 2:
            raise ContextRequested(["tests/test_units.py", "helper/rates.py"],
                                   "need the house test style")  # fmt: skip

    fleet = Fleet(on_implement=asks_twice)
    _, s = setup_files(tmp_path, fleet, HELPER_STYLE)
    s.submit(spec("alpha", attempts=3), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=60)
    task = s.store.task("alpha")
    assert task["state"] == "integrated" and summary["escalations"] == 0
    rows = list(s.store.db.execute("SELECT * FROM context_requests ORDER BY created"))
    assert [r["decision"] for r in rows] == ["granted", "declined"]
    assert all(a in WORKERS for a, _ in fleet.contexts)  # never left the worker tier
    detail = json.loads(rows[1]["detail"])
    assert detail["granted_before"] == ["helper/units.py"] and detail["signatures"] == 1
    note = calls[2].feedback[-1]
    assert note.startswith("CONTEXT REQUEST DECLINED") and "helper/units.py" in note
    assert "helper/rates.py:def annualize(r, periods)" in note
    assert "tests/test_units.py" not in calls[2].files  # declined: no file was added
    # Uncharged: three attempts ran within max_attempts=3, one of them declined.
    assert task["attempts"] == 3 and s.store.charged_attempts(task) == 2
    assert audit(export_run(tmp_path))["context"]["requests"]["declined"] == 1


def test_declined_attempt_leaves_the_manager_its_attempts(tmp_path):
    """The decline is uncharged: a worker that fails after it still escalates to a 27B
    with the same attempts it would have had without the extra request."""
    calls = []

    def asks_then_fails(agent, context):
        if agent not in WORKERS:
            return
        calls.append(agent)
        if len(calls) == 1:
            raise ContextRequested(["helper/units.py"], "need the unit convention")
        if len(calls) == 2:
            raise ContextRequested(["helper/rates.py"], "need more")

    answers = {(w, "alpha.py"): "wrong" for w in WORKERS}
    fleet = Fleet(answers=answers, on_implement=asks_then_fails)
    _, s = setup_files(tmp_path, fleet, HELPER_STYLE)
    s.submit(spec("alpha", attempts=4), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=60)
    task = s.store.task("alpha")
    assert task["state"] == "integrated" and summary["escalations"] == 1
    assert fleet.contexts[-1][0] in MANAGERS
    assert s.store.charged_attempts(task) == task["attempts"] - 1


@pytest.mark.parametrize("size,outcome", [(18_300, "integrated"), (30_000, "blocked")])
def test_oversized_worker_package_escalates_before_any_worker_attempt(tmp_path, size, outcome):
    # 18.3 KB fits the manager budget only; 30 KB fits neither (task must be split).
    fleet = Fleet()
    _, s = setup_files(tmp_path, fleet, {"alpha.py": "X = 1\n#" + "a" * size + "\n"})
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    s.run(max_seconds=60)
    t = s.store.task("alpha")
    assert t["state"] == outcome
    assert not [a for a, _ in fleet.contexts if a in WORKERS]  # never sent to a worker
    (e,) = events(s.store, "context_escalated")
    assert json.loads(e["data"])["charged"] is False
    if outcome == "blocked":
        (b,) = events(s.store, "blocked_nonretryable")
        assert "manager budget" in json.loads(b["data"])["reason"] and t["attempts"] == 1


def test_packages_are_recorded_for_every_unit_within_budget(tmp_path):
    fleet = Fleet()
    _, s = setup_files(tmp_path, fleet, HELPER)
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    s.submit(spec("beta", deps=("alpha",)), "complex", "manager-engineering")
    s.run(max_seconds=60)
    roles = [r["role"] for r in s.store.db.execute(
        "SELECT role FROM context_packages ORDER BY created")]  # fmt: skip
    assert roles.count("worker") == 1 and roles.count("manager") == 1
    assert roles.count("reviewer") == 2
    ctx = audit(export_run(tmp_path))["context"]
    assert not ctx["violations"] and ctx["legacy_full_packages"] == 0
    beta = [c for a, c in fleet.contexts if c.paths == ("beta.py",)][0]
    assert "alpha.py" in beta.files  # dependency task output is included
    assert "helper/units.py" not in beta.files  # unrelated module is not


def test_model_server_outage_is_an_uncharged_bounded_interruption(tmp_path):
    """Section 7: an unreachable model server is infrastructure, not evidence about the
    task or model. It must not consume charged attempts, and it stays bounded."""
    from pipeline_agents.contracts import InfrastructureFailure

    outages = {"alpha": 1, "beta": 99}

    def outage(agent, context):
        key = context.paths[0][:-3]
        if outages.get(key, 0) > 0:
            outages[key] -= 1
            raise InfrastructureFailure("model server unreachable")

    repo, s = setup(tmp_path, Fleet(on_implement=outage))
    s.submit(spec("alpha", attempts=1), "complex", "manager-research")  # 1 charged attempt
    s.submit(spec("beta", attempts=1), "complex", "manager-engineering")
    s.run(max_seconds=120)
    alpha, beta = s.store.task("alpha"), s.store.task("beta")
    assert alpha["state"] == "integrated" and alpha["interruptions"] == 1
    assert beta["state"] == "blocked"  # a permanent outage stops at MAX_INTERRUPTIONS
    assert beta["attempts"] - beta["interruptions"] == 0  # never charged
    assert len(events(s.store, "infrastructure_interrupted")) == 1 + 3


def test_health_gate_holds_dispatch_while_the_pool_is_down(tmp_path):
    calls = {"n": 0}

    def health():
        calls["n"] += 1
        return (calls["n"] > 5, "pool not ready" if calls["n"] <= 5 else "ok")

    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    s = Scheduler(tmp_path / "runtime", repo, Fleet(), LocalChecks, poll=0.02, health=health)
    s.submit(spec("alpha"), "complex", "manager-research")
    s.run(max_seconds=60)
    assert s.store.task("alpha")["state"] == "integrated"
    assert events(s.store, "dispatch_held")  # held, not failed, while the pool was down
    assert s.store.task("alpha")["attempts"] == 1


def test_adapter_separates_connection_failures_from_timeouts():
    from pipeline_agents.adapters.openhands import INFRASTRUCTURE

    assert INFRASTRUCTURE.search("litellm.APIConnectionError: OpenAIException - Connection refused")
    assert INFRASTRUCTURE.search("httpx.RemoteProtocolError: Server disconnected")
    assert not INFRASTRUCTURE.search("litellm.Timeout: APITimeoutError - Request timed out.")
    assert not INFRASTRUCTURE.search("RuntimeError: Conversation did not submit a finish response")


def test_decode_budget_bounds_concurrent_decoders_across_tiers(tmp_path):
    import threading as _t

    load, peak, lock = {"now": 0}, {"max": 0}, _t.Lock()
    cost = {"manager": 2, "worker": 1}

    def busy(agent, context):
        unit = cost["manager" if agent in MANAGERS else "worker"]
        with lock:
            load["now"] += unit
            peak["max"] = max(peak["max"], load["now"])
        time.sleep(0.3)
        with lock:
            load["now"] -= unit

    repo, s = setup(tmp_path, Fleet(on_implement=busy), worker_slots=8, decode_budget=3)
    for name in ("a1", "a2", "a3", "a4", "a5"):
        s.submit(spec(name), "bounded", "manager-research", ASSIGN)
    s.submit(spec("m1"), "complex", "manager-research")
    s.submit(spec("m2"), "complex", "manager-engineering")
    summary = s.run(max_seconds=120)
    assert summary["states"] == {"integrated": 7}
    assert peak["max"] <= 3  # implementations alone never exceeded the budget


def test_decode_budget_smaller_than_a_manager_still_progresses(tmp_path):
    repo, s = setup(tmp_path, Fleet(), decode_budget=1)  # manager cost 2 > budget
    s.submit(spec("m1"), "complex", "manager-research")
    s.submit(spec("m2"), "complex", "manager-engineering")
    assert s.run(max_seconds=60)["states"] == {"integrated": 2}


def test_failing_candidate_is_rejected_by_checks_before_any_model_review(tmp_path):
    """2026-11-04: deterministic checks run first; a 27B review (~16 min on the pool) is
    only spent on candidates that passed them."""
    fleet = Fleet(answers={("worker-1", "alpha.py"): "wrong", ("worker-2", "alpha.py"): "wrong",
                           ("worker-3", "alpha.py"): "wrong", ("worker-4", "alpha.py"): "wrong"})
    repo, s = setup(tmp_path, fleet)
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    s.run(max_seconds=120)
    assert s.store.task("alpha")["state"] == "integrated"  # the escalated manager fixed it
    reviews = [c for c in fleet.calls if c[1] == "review"]
    assert len(reviews) == 1  # only the passing (manager) candidate was model-reviewed
    assert events(s.store, "checked")[0]["data"] and "rejected" in {
        r["kind"] for r in s.store.db.execute("SELECT kind FROM events")}


def test_no_candidate_streak_counts_only_trailing_manager_failures():
    from pipeline_agents.scheduler import no_candidate_streak

    t = "Implementation failure: Bounded SDK conversation timed out. [session_timeout] ..."
    x = "Implementation failure: SDK conversation failed. [context_window] ..."
    assert no_candidate_streak([x, "ESCALATED from worker-1 ...", t, x]) == 2
    assert no_candidate_streak([t, "Independent acceptance checks failed:\n..."]) == 0
    assert no_candidate_streak([t, "bug at a.py:f: off by one", t]) == 1


def _always_times_out(agent, context):
    raise TimeoutError("Bounded SDK conversation timed out. [session_timeout] after 4 tool calls")


@pytest.mark.parametrize("complexity,expected_attempts", [("complex", 2), ("bounded", 3)])
def test_two_manager_attempts_without_a_candidate_block_the_task(tmp_path, complexity,
                                                                 expected_attempts):
    """D34: after two consecutive no-candidate manager attempts no Nov 4-7 task was ever
    integrated (0 of 10 further attempts). A worker failure before the escalation does not
    count toward the streak."""
    fleet = Fleet(on_implement=_always_times_out)
    _, s = setup(tmp_path, fleet)
    s.submit(spec("alpha", attempts=4), complexity, "manager-research",
             ASSIGN if complexity == "bounded" else None)
    s.run(max_seconds=60)
    t = s.store.task("alpha")
    assert t["state"] == "blocked" and t["attempts"] == expected_attempts
    (b,) = events(s.store, "blocked_nonretryable")
    reason = json.loads(b["data"])["reason"]
    assert reason.startswith("2 consecutive manager attempts produced no candidate")
    assert "[session_timeout]" in reason



def test_disagreement_runs_the_reconciliation_which_repairs_an_integrated_module(tmp_path):
    """The hier_demo reconciliation shape on a real disagreement (never exercised on the real
    stack: all 14 Nov 4-7 cross-checks agreed). The primary integrates a wrong value under a
    weak check, its twin is right, the differential disagrees, and the critical manager-tier
    reconciliation rewrites the already-integrated module against the full checks."""
    weak = "import unittest\nfrom alpha import alpha\nclass T(unittest.TestCase):\n def test(self): self.assertIsInstance(alpha(), str)\n"
    _, s = setup(tmp_path, Fleet(answers={(w, "alpha.py"): "wrong" for w in WORKERS}))
    s.submit(spec("alpha", "q", checks=weak), "bounded", "manager-research", ASSIGN)
    s.submit(spec("alpha_independent", "q"), "bounded", "manager-research", ASSIGN)
    differential = ("import unittest\nfrom alpha import alpha\nfrom alpha_independent import alpha_independent\n"
                    "class D(unittest.TestCase):\n def test(self): self.assertEqual(alpha(), alpha_independent())\n")
    recon = TaskSpec("alpha-reconcile", "reconcile: implement alpha() returning 'q'", ("alpha.py",),
                     "alpha.alpha__reconciled", checks_for("alpha", "alpha", "q"),
                     ("alpha", "alpha_independent"), 4)
    s.submit(recon, "critical", "manager-research",
             cross_check={"label": "alpha vs twin", "differential": differential, "on_agree": "cancel"})  # fmt: skip
    summary = s.run(max_seconds=120)
    assert summary["disagreements"] == 1 and summary["cross_checks_agreed"] == 0
    assert s.store.task("alpha-reconcile")["state"] == "integrated"
    assert units(s.store)[("alpha-reconcile", "implement")] in MANAGERS
    main = git(s.repo, "show", "refs/heads/main:alpha.py")
    assert "'q'" in main and "wrong" not in main


def test_context_request_in_the_packages_interface_notation_is_granted(tmp_path):
    """Nov 4-7 cycle 1: the worker asked for "numkit/multipletest_independent.py:def
    holm_adjust(pvalues)", copying the package's `path:signature` interface notation; the
    request matched no file ("nothing grantable") and the task escalated to the 27B."""
    def needs_helper(agent, context):
        if agent in WORKERS and "helper/units.py" not in context.files:
            raise ContextRequested(["helper/units.py:def to_bps(x)", "helper/units.py"],
                                   "need the unit convention")  # fmt: skip

    fleet = Fleet(on_implement=needs_helper)
    _, s = setup_files(tmp_path, fleet, HELPER)
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    s.run(max_seconds=60)
    assert s.store.task("alpha")["state"] == "integrated"
    (req,) = s.store.db.execute("SELECT * FROM context_requests")
    assert req["decision"] == "granted"
    assert json.loads(req["detail"])["granted"] == ["helper/units.py"]
    assert all(a in WORKERS for a, _ in fleet.contexts)  # never escalated


def test_integration_completes_when_main_outgrows_the_phase_b_snapshot(tmp_path):
    """D53, found live 2026-11-10 (cycle 22): the numkit library reached 151,189 bytes and
    the integrator's post-transaction re-index (`snapshot`, Phase B limit 150,000 bytes)
    raised after main had moved: the receipt stayed `prepared`, the task `integrating`, and
    every later invocation failed in `Demo.main_files`. The limit bounds model context only
    where a whole snapshot reaches a prompt; orchestration has its own explicit bound."""
    repo, s = setup_files(tmp_path, Fleet(), {"docs/notes.md": "x" * 160_000})
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=120)
    assert summary["states"] == {"integrated": 1}
    assert audit(export_run(tmp_path))["invariants_hold"]


def test_the_phase_b_context_budget_still_bounds_whole_snapshot_prompts(tmp_path):
    """D53: only orchestration reads past 150,000 bytes; `snapshot`'s default (the legacy
    coordinator's whole-repository prompt context) is unchanged."""
    from pipeline_agents.repository import ORCHESTRATION_BYTES, main_tree, snapshot

    repo = create_repository(tmp_path / "big", {"docs/notes.md": "x" * 160_000, "a.py": "A = 1\n"})
    head = git(repo, "rev-parse", "refs/heads/main").strip()
    with pytest.raises(ValueError, match="Phase B context budget"):
        snapshot(repo, head)
    assert set(main_tree(repo)) == {"docs/notes.md", "a.py"} and ORCHESTRATION_BYTES > 150_000


def _drain_run(tmp_path, drain):
    def busy(agent, context):
        time.sleep(0.15 if context.paths[0].startswith("d1") else 0.5)

    repo, s = setup(tmp_path, Fleet(on_implement=busy), worker_slots=4, decode_budget=4,
                    decode_cost={"manager": 4, "worker": 1}, drain=drain)  # fmt: skip
    for i in range(1, 9):
        s.submit(spec(f"d{i}"), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=120)
    rows = list(s.store.db.execute(
        "SELECT kind, started, ended FROM assignments WHERE agent!='scheduler'"))
    return s, summary, rows


def test_without_drain_a_tight_budget_starves_reviews_until_workers_run_out(tmp_path):
    s, summary, rows = _drain_run(tmp_path, drain=False)
    assert summary["states"] == {"integrated": 8}
    first_review = min(r["started"] for r in rows if r["kind"] == "review")
    last_implement = max(r["started"] for r in rows if r["kind"] == "implement")
    assert first_review > last_implement  # every review waited for the worker queue


def test_drain_starts_a_waiting_review_before_new_worker_units(tmp_path):
    s, summary, rows = _drain_run(tmp_path, drain=True)
    assert summary["states"] == {"integrated": 8}
    reviews = [r for r in rows if r["kind"] == "review"]
    implements = [r for r in rows if r["kind"] == "implement"]
    assert min(r["started"] for r in reviews) < max(r["started"] for r in implements)
    for r in reviews:  # budget 4 = one 27B unit alone: no worker decodes beside a review
        assert not any(i["started"] < r["ended"] and r["started"] < i["ended"]
                       for i in implements)  # fmt: skip
    assert events(s.store, "drain_started") and events(s.store, "drain_ended")


def test_gate_units_check_before_the_review_unit_and_keep_escalation(tmp_path):
    fleet = Fleet(answers={(w, "alpha.py"): "wrong" for w in WORKERS})
    repo, s = setup(tmp_path, fleet, gate_units=True)
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    s.submit(spec("beta"), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=120)
    assert summary["states"] == {"integrated": 2}
    gates = [json.loads(e["data"]) for e in events(s.store, "gate_unit")]
    assert sorted(g["result"] for g in gates).count("rejected") >= 1  # alpha's worker drafts
    assert "passed" in {g["result"] for g in gates}
    reviews = [c for c in fleet.calls if c[1] == "review"]
    assert len(reviews) == 2  # only candidates that passed the gate were model-reviewed
    kinds = {r["kind"] for r in s.store.db.execute("SELECT kind FROM assignments")}
    assert "check" not in kinds and "review" in kinds
    assert s.store.task("alpha")["state"] == "integrated"  # escalated to the manager


def test_gate_units_cost_no_decode_budget(tmp_path):
    def slow_checks():
        class Slow(LocalChecks):
            def check(self, workspace, checks):
                time.sleep(0.4)
                return super().check(workspace, checks)
        return Slow()

    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    s = Scheduler(tmp_path / "runtime", repo, Fleet(), slow_checks, poll=0.02,
                  health=lambda: (True, "fixture"), decode_budget=4,
                  decode_cost={"manager": 4, "worker": 1}, drain=True,
                  gate_units=True)  # fmt: skip
    for i in range(1, 5):
        s.submit(spec(f"g{i}"), "bounded", "manager-research", ASSIGN)
    assert s.run(max_seconds=120)["states"] == {"integrated": 4}
    rows = list(s.store.db.execute("SELECT kind, started, ended FROM assignments"))
    reviews = [r for r in rows if r["kind"] == "review"]
    implements = [r for r in rows if r["kind"] == "implement"]
    for r in reviews:  # a 27B review never decodes beside a worker under budget 4
        assert not any(i["started"] < r["ended"] and r["started"] < i["ended"]
                       for i in implements)  # fmt: skip


def test_drain_does_not_idle_workers_behind_a_running_manager_unit(tmp_path):
    def busy(agent, context):
        time.sleep(0.6 if agent in MANAGERS else 0.1)

    repo, s = setup(tmp_path, Fleet(on_implement=busy), worker_slots=4, decode_budget=6,
                    decode_cost={"manager": 4, "worker": 1}, drain=True)  # fmt: skip
    s.submit(spec("m1"), "complex", "manager-research")
    for i in range(1, 6):
        s.submit(spec(f"w{i}"), "bounded", "manager-research", ASSIGN)
    assert s.run(max_seconds=120)["states"] == {"integrated": 6}
    rows = list(s.store.db.execute(
        "SELECT t.key, a.kind, a.started, a.ended FROM assignments a JOIN tasks t "
        "ON t.id=a.task_id WHERE a.agent!='scheduler'"))
    m1 = next(r for r in rows if r["key"] == "m1" and r["kind"] == "implement")
    during = [r for r in rows if r["kind"] == "implement" and r["key"] != "m1"
              and m1["started"] < r["started"] < m1["ended"]]
    assert len(during) >= 3  # workers kept starting while the 27B implemented


def test_a_review_starved_by_a_long_27b_implementation_is_admitted_after_its_wait_limit(tmp_path):
    """D110: with one 27B unit per budget, a worker's review waited behind a long manager
    implementation (live: 76 minutes); after the wait limit it runs beside it."""
    def busy(agent, context):
        time.sleep(1.5 if context.paths[0].startswith("long") else 0.05)

    def run(limit, name):
        repo, s = setup(tmp_path / name, Fleet(on_implement=busy), worker_slots=4,
                        decode_budget=6, decode_cost={"manager": 4, "worker": 1}, drain=True)
        s.review_wait_limit = limit
        s.submit(spec("long"), "complex", "manager-research", ASSIGN)
        time.sleep(0.01)
        s.submit(spec("quick"), "bounded", "manager-engineering", ASSIGN)
        s.run(max_seconds=120)
        rows = {(r["key"], r["kind"]): (r["started"], r["ended"]) for r in s.store.db.execute(
            "SELECT t.key, a.kind, a.started, a.ended FROM assignments a JOIN tasks t "
            "ON t.id=a.task_id WHERE a.kind IN ('implement','review') ORDER BY a.started")}
        return s, rows

    s, rows = run(0.2, "limited")
    assert s.store.task("quick")["state"] == "integrated"
    assert rows[("quick", "review")][0] < rows[("long", "implement")][1]  # ran beside it
    assert events(s.store, "review_admitted_over_budget")
    s, rows = run(None, "never")
    assert rows[("quick", "review")][0] >= rows[("long", "implement")][1]  # waited, as before
    assert not events(s.store, "review_admitted_over_budget")


def test_an_attempt_check_blocks_a_task_whose_next_attempt_cannot_succeed(tmp_path):
    """D112: the check runs once per task generation before a claim; problems block the task
    with the reason (no attempt is spent), an empty answer lets it run."""
    seen = []

    def check(task):
        seen.append(task["key"])
        return ["its tests use x, which a later item provides"] if task["key"] == "bad" else []

    repo, s = setup(tmp_path, Fleet(), attempt_check=check)
    s.submit(spec("bad"), "bounded", "manager-research", ASSIGN)
    s.submit(spec("good"), "bounded", "manager-research", ASSIGN)
    s.run(max_seconds=120)
    assert s.store.task("bad")["state"] == "blocked" and s.store.task("bad")["attempts"] == 0
    assert s.store.task("good")["state"] == "integrated"
    reason = json.loads(events(s.store, "blocked_nonretryable")[0]["data"])["reason"]
    assert "later item provides" in reason
    assert seen.count("bad") == 1  # once per generation, not every poll


def _scored_sessions(scores):
    """An implementer whose sessions end without a submission with these draft scores, then
    submit (D122 fixture)."""
    seen = []

    def implement(agent, context):
        seen.append(agent)
        if len(seen) <= len(scores):
            n = scores[len(seen) - 1]
            raise RuntimeError(
                "Engineering session ended without a submission [timeout: session time "
                f"limit] after 27 tool calls; changed files: ['alpha.py']; last test run: "
                f"FAILED; draft tests: {n} of 14 pass; draft fp{n}. (session s{len(seen)})")

    return implement


def test_an_attempt_bound_reached_while_the_draft_advances_grants_one_more(tmp_path):
    """D122: 4 -> 9 -> 12 of 14 at session limits is progress, not a stall: two bounded
    grants carry the task to its submission."""
    fleet = Fleet(on_implement=_scored_sessions([4, 9, 12]))
    _, s = setup(tmp_path, fleet)
    s.submit(spec("alpha", attempts=2), "complex", "manager-research")
    s.run(max_seconds=60)
    t = s.store.task("alpha")
    assert t["state"] == "integrated" and t["attempts"] == 4
    grants = [json.loads(e["data"]) for e in events(s.store, "progress_granted")]
    assert [g["scores"] for g in grants] == [[[4, 14], [9, 14]], [[9, 14], [12, 14]]]


def test_a_regressing_draft_gets_no_grant(tmp_path):
    fleet = Fleet(on_implement=_scored_sessions([9, 3, 12]))
    _, s = setup(tmp_path, fleet)
    s.submit(spec("alpha", attempts=2), "complex", "manager-research")
    s.run(max_seconds=60)
    t = s.store.task("alpha")
    assert t["state"] == "blocked" and t["attempts"] == 2
    assert events(s.store, "progress_granted") == []


def test_a_task_main_already_satisfies_after_a_conflict_is_settled_without_an_attempt(tmp_path):
    """D126: after an integration conflict the task's tests run on main first."""
    fleet = Fleet()
    calls = []

    def satisfied(task):
        calls.append(task["key"])
        return {"head": "abc123", "evidence": "1 passed on main"}

    _, s = setup(tmp_path, fleet, satisfied_check=satisfied)
    s.submit(spec("alpha"), "complex", "manager-research")
    t = s.store.task("alpha")
    s.store.add_feedback(t["id"], ["Integration conflict: main changed shared paths: x"])
    s.run(max_seconds=30)
    t = s.store.task("alpha")
    assert t["state"] == "integrated" and t["candidate_commit"] is None
    assert calls == ["alpha"] and not any(c[1] == "implement" for c in fleet.calls)
    (ev,) = events(s.store, "satisfied_on_main")
    assert json.loads(ev["data"])["head"] == "abc123"


def test_without_a_conflict_or_when_main_fails_the_tests_the_task_is_implemented(tmp_path):
    fleet = Fleet()
    _, s = setup(tmp_path / "a", fleet, satisfied_check=lambda task: None)
    s.submit(spec("alpha"), "complex", "manager-research")
    t = s.store.task("alpha")
    s.store.add_feedback(t["id"], ["Integration conflict: main changed shared paths: x"])
    s.run(max_seconds=30)
    assert s.store.task("alpha")["state"] == "integrated"
    assert any(c[1] == "implement" for c in fleet.calls)
    asked = []
    fleet2 = Fleet()
    _, s2 = setup(tmp_path / "b", fleet2, satisfied_check=lambda task: asked.append(1))
    s2.submit(spec("beta"), "complex", "manager-research")  # no conflict: never asked
    s2.run(max_seconds=30)
    assert asked == [] and s2.store.task("beta")["state"] == "integrated"


def test_settling_is_fenced_by_the_generation(tmp_path):
    store = Store(tmp_path / "s.db")
    t = store.create(spec("alpha"))
    gen = store.task(t)["generation"]
    assert not store.settle_satisfied(t, gen + 1, "h", "e")
    assert store.settle_satisfied(t, gen, "h", "e")
    assert not store.settle_satisfied(t, gen, "h", "e")  # no longer ready


def test_a_prerequisite_found_at_dispatch_orders_the_task_without_charging_it(tmp_path):
    """D155: an open sibling the task's tests need becomes a dependency edge; the task waits
    (uncharged) until it is integrated, the edge is recorded once, and a cycle is refused."""
    added = []

    def check(task):
        return [("a", "b's tests import A from pkg, which a adds")] if task["key"] == "b" else [
            ("b", "a cycle the store must refuse")]  # fmt: skip

    repo, s = setup(tmp_path, Fleet(), prerequisite_check=check,
                    prerequisite_added=lambda task, edges: added.append((task["key"], edges)))
    s.submit(spec("b"), "bounded", "manager-research", ASSIGN)
    s.submit(spec("a"), "bounded", "manager-research", ASSIGN)
    s.run(max_seconds=120)
    assert s.store.task("a")["state"] == "integrated" and s.store.task("b")["state"] == "integrated"
    edges = [json.loads(e["data"]) for e in events(s.store, "dependency_added")]
    assert [e["prerequisite"] for e in edges] == ["a"]
    assert added == [("b", [("a", "b's tests import A from pkg, which a adds")])]
    seq = {(r["kind"], r["key"]): r["seq"] for r in s.store.db.execute(
        "SELECT e.seq, e.kind, t.key FROM events e JOIN tasks t ON t.id=e.task_id "
        "WHERE e.kind IN ('claimed','integrated') ORDER BY e.seq DESC")}
    assert seq[("claimed", "b")] > seq[("integrated", "a")]
    assert s.store.task("b")["attempts"] == 1 and not events(s.store, "rejected")


def test_store_refuses_dependency_edges_to_finished_blocked_or_cyclic_tasks(tmp_path):
    store = Store(tmp_path / "state.db")
    for name in ("x", "y", "z"):
        store.create(spec(name))
    assert store.add_dependency("y", "x", "y needs x")
    assert not store.add_dependency("y", "x", "again")  # exists
    assert not store.add_dependency("x", "y", "cycle")  # x -> y -> x
    assert not store.add_dependency("x", "x", "self")
    assert not store.add_dependency("x", "nope", "unknown")
    store.db.execute("UPDATE tasks SET state='blocked' WHERE key='z'")
    assert not store.add_dependency("x", "z", "blocked prerequisite")


def test_a_pool_drain_stops_new_dispatch_and_lets_units_in_flight_finish(tmp_path):
    # D214: when the drain signal turns on, nothing new starts (not even a review), the units in
    # flight finish, and the pass ends with reason pool_drain
    started = threading.Event()
    gate = {"drain": False}

    def on_implement(agent, context):
        started.set()
        gate["drain"] = True  # the drain begins while this unit runs
        time.sleep(0.2)

    fleet = Fleet(on_implement=on_implement)
    repo, s = setup(tmp_path, fleet, drain_signal=lambda: gate["drain"], worker_slots=1)
    for name in ("alpha", "beta", "gamma"):
        s.submit(spec(name), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=120)
    assert summary["reason"] == "pool_drain"
    implements = [c for c in fleet.calls if c[1] == "implement"]
    assert len(implements) == 1 and not [c for c in fleet.calls if c[1] == "review"]
    assert events(s.store, "dispatch_stopped")
