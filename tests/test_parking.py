"""D163: park-and-continue. An objective whose automatic recovery is spent is parked (durably,
once, with its evidence) and the goal queue goes on; an operator resumes it with a bounded
grant. The planner and scheduler are fakes: control flow only, never model ability."""

import json
import os
import time

import apsw
import pytest

from pipeline_agents.engineering import driver
from pipeline_agents.engineering.objectives import Objectives
from pipeline_agents.engineering.parking import queue_view, render_queue, resume

_REAL_REPLAN_NEEDED = driver.replan_needed

OLD_SCHEMA = """
CREATE TABLE objectives(
 key TEXT PRIMARY KEY, title TEXT NOT NULL, description TEXT NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('active','done','abandoned')),
 created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE items(
 key TEXT PRIMARY KEY, objective TEXT NOT NULL REFERENCES objectives(key),
 title TEXT NOT NULL,
 kind TEXT NOT NULL CHECK(kind IN ('repair','feature','refactor','investigate')),
 spec TEXT NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('proposed','submitted','integrated','blocked',
  'abandoned')),
 task_key TEXT, result TEXT, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE decisions(
 id INTEGER PRIMARY KEY, objective TEXT NOT NULL REFERENCES objectives(key), item TEXT,
 text TEXT NOT NULL, rationale TEXT NOT NULL, created REAL NOT NULL);
"""


def test_an_objectives_database_from_before_parking_is_migrated_with_its_rows(tmp_path):
    path = tmp_path / "objectives.db"
    db = apsw.Connection(str(path))
    db.execute(OLD_SCHEMA)
    db.execute("INSERT INTO objectives VALUES('o','t','d','active',1,2)")
    db.execute("INSERT INTO items VALUES('i','o','t','feature','{}','blocked',NULL,NULL,1,2)")
    db.execute("INSERT INTO decisions(objective,item,text,rationale,created) "
               "VALUES('o',NULL,'x','y',3)")  # fmt: skip
    db.close()
    obj = Objectives(path)
    try:
        sql = obj.db.execute("SELECT sql FROM sqlite_master WHERE name='objectives'").fetchone()
        assert "'parked'" in sql["sql"]
        assert obj.objective("o")["updated"] == 2 and obj.item("i")["state"] == "blocked"
        obj.park("o", "spent", {"snapshot": "s"})
        assert obj.objective("o")["state"] == "parked"
        with pytest.raises(apsw.ConstraintError):  # foreign keys are on again
            obj.db.execute("INSERT INTO items VALUES('j','nope','t','feature','{}','proposed',"
                           "NULL,NULL,1,2)")  # fmt: skip
    finally:
        obj.close()
    Objectives(path).close()  # a second open does not migrate again


def test_park_is_idempotent_and_unpark_closes_the_parking(tmp_path):
    obj = Objectives(tmp_path / "objectives.db")
    try:
        obj.create("o", "t")
        first = obj.park("o", "spent", {"a": 1})
        again = obj.park("o", "spent again", {"a": 2})
        assert first["id"] == again["id"] and len(obj.parkings("o")) == 1
        texts = [r["text"] for r in obj.db.execute("SELECT text FROM decisions")]
        assert texts == ["objective parked (D163)"]
        obj.unpark("o", "operator", "a reason", decision=("granted", "why"))
        assert obj.objective("o")["state"] == "active" and obj.parking("o") is None
        assert obj.parkings("o")[0]["resumed_by"] == "operator"
        with pytest.raises(ValueError, match="not parked"):
            obj.unpark("o", "operator", "again")
        obj.create("done", "t")
        obj.db.execute("UPDATE objectives SET state='done' WHERE key='done'")
        with pytest.raises(ValueError, match="not active"):
            obj.park("done", "x", {})
    finally:
        obj.close()


def _root(tmp_path, *goals):
    root = tmp_path / "root"
    (root / "goals").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    for i, goal in enumerate(goals):
        goal = goal if isinstance(goal, dict) else {"key": goal}
        path = root / "goals" / f"{goal['key']}.json"
        path.write_text(json.dumps(goal))
        os.utime(path, (1000 + i, 1000 + i))
    return root


class FakeScheduler:
    def __init__(self):
        self.store = None

    def run(self, max_seconds, drain_seconds=0):
        return {"reason": "complete"}

    def close(self):
        pass


def _loop(monkeypatch, root, planned, replans):
    monkeypatch.setattr(driver, "scheduler", lambda *a, **k: FakeScheduler())
    monkeypatch.setattr(driver, "verify_finished", lambda root: {})
    monkeypatch.setattr(driver, "contract_precheck", lambda root: None)
    monkeypatch.setattr(driver, "plan_freshness", lambda root: None)
    monkeypatch.setattr(driver, "_pool", lambda: None)
    monkeypatch.setattr(driver, "replan_needed",
                        lambda obj, key: obj.objective(key)["state"] == "active")

    def replan(root, key, log=print):
        replans.append(key)
        return {"replanned": False, "limit": True, "reason": "replan limit 1 reached"}

    def plan(root, key, log=print):
        planned.append(key)
        obj = driver.objectives(root)
        obj.create(key, key)
        obj.db.execute("UPDATE objectives SET state='done' WHERE key=?", (key,))
        obj.close()
        return {"approved": True}

    monkeypatch.setattr(driver, "replan", replan)
    monkeypatch.setattr(driver, "plan_objective", plan)
    monkeypatch.setattr(driver, "PLAN_MIN_SECONDS", 0)


def test_a_spent_objective_is_parked_once_and_the_queue_goes_on(tmp_path, monkeypatch):
    root = _root(tmp_path, "stuck", {"key": "builds-on-stuck", "after": ["stuck"]}, "next")
    obj = driver.objectives(root)
    obj.create("stuck", "stuck")  # planned earlier, now stalled with its replans used
    obj.close()
    planned, replans = [], []
    _loop(monkeypatch, root, planned, replans)
    driver._run(root, 600, 4, 6, "worker", False)
    driver._run(root, 600, 4, 6, "worker", False)  # a restarted driver: nothing duplicated
    assert replans == ["stuck"] and planned == ["next"]
    obj = driver.objectives(root)
    try:
        assert obj.objective("stuck")["state"] == "parked" and len(obj.parkings("stuck")) == 1
        snapshot = json.loads(obj.parkings("stuck")[0]["evidence"])["snapshot"]
    finally:
        obj.close()
    record = json.loads((root / snapshot).read_text())
    assert record["why"] == "replan limit 1 reached" and "items" in record
    states = {r["key"]: r["state"] for r in queue_view(root)}
    assert states == {"stuck": "parked", "builds-on-stuck": "waiting", "next": "verified"}
    text = render_queue(root)
    assert "1 parked" in text and "builds-on-stuck [waiting]: after stuck" in text


def test_resume_is_a_bounded_recorded_grant_with_optional_instructions(tmp_path):
    root = _root(tmp_path)
    obj = driver.objectives(root)
    obj.create("o", "o")
    obj.park("o", "spent", {})
    obj.close()
    with pytest.raises(ValueError, match="reason"):
        resume(root, "o", "short")
    out = resume(root, "o", "The hang was a platform defect (D161); one more replan is fair.",
                 instructions="Cancelling the running call must resolve every joiner.")
    assert out == {"objective": "o", "state": "active", "grants": 1}
    obj = driver.objectives(root)
    try:
        assert driver.replan_grants(obj, "o") == 1
        assert obj.specifications("o") == [
            "specification (operator, on resuming): Cancelling the running call must "
            "resolve every joiner."]
        with pytest.raises(PermissionError, match="not parked"):
            resume(root, "o", "x" * 50)
        obj.park("o", "spent again", {})
        resume(root, "o", "Second grant after another platform defect was fixed today.")
        obj.park("o", "spent a third time", {})
        with pytest.raises(PermissionError, match="grants"):
            resume(root, "o", "A third grant would make recovery unbounded; refused.")
        assert obj.objective("o")["state"] == "parked"
    finally:
        obj.close()


def test_grant_replan_points_a_parked_objective_to_resume(tmp_path):
    root = _root(tmp_path)
    obj = driver.objectives(root)
    obj.create("o", "o")
    obj.park("o", "spent", {})
    obj.close()
    with pytest.raises(PermissionError, match="driver resume"):
        driver.grant_replan(root, "o", "A long enough reason for a grant of one more replan.")


def test_the_queue_view_names_every_state(tmp_path):
    root = _root(tmp_path, "queued", "failed-plan", "rejected", "running", "done-unverified",
                 "gone")  # fmt: skip
    (root / "plans" / "failed-plan").mkdir(parents=True)
    (root / "plans" / "failed-plan" / "queue-failed.json").write_text(
        json.dumps({"error": "ValueError: bad goal"}))
    (root / "plans" / "rejected").mkdir(parents=True)
    (root / "plans" / "rejected" / "outcome.json").write_text(
        json.dumps({"approved": False, "reason": "review rejected round 2"}))
    obj = driver.objectives(root)
    for key in ("running", "done-unverified", "gone"):
        obj.create(key, key)
    obj.set_acceptance("done-unverified", "def test_x():\n    pass\n", "base")
    obj.db.execute("UPDATE objectives SET state='done' WHERE key='done-unverified'")
    obj.db.execute("UPDATE objectives SET state='abandoned' WHERE key='gone'")
    obj.close()
    states = {r["key"]: (r["state"], r["detail"]) for r in queue_view(root)}
    assert states["queued"] == ("queued", "")
    assert states["failed-plan"] == ("failed", "ValueError: bad goal")
    assert states["rejected"] == ("failed", "review rejected round 2")
    assert states["running"][0] == "running"
    assert states["done-unverified"] == ("done", "verification pending")
    assert states["gone"][0] == "abandoned"
    (root / "engineering.json").write_text(json.dumps({"auto_plan": False}))
    assert {r["key"]: r["detail"] for r in queue_view(root)}["queued"] == "queue paused"


def test_failure_details_of_a_verification_never_reach_a_replan_planner():
    """D164 (policy): a failed verification reaches a replan as generic reasons only: no test
    name, failure class (a hang, an assertion) or message, even when the protected record
    holds them (a hidden test that timed out under the D161 limit)."""
    report = {"tests_passed": False, "all_integrated": True,
              "tests": "FAILED checks/test_goal.py::test_hidden_cancel_one_caller - Timeout: "
                       "the test did not finish within 60 s (it hangs or is too slow)"}
    reasons = driver.verification_reasons(report)
    text = " ".join(reasons)
    assert reasons == ["the goal's acceptance tests or the repository tests fail on main"]
    for word in ("Timeout", "hang", "cancel", "test_hidden", "60 s"):
        assert word not in text


def test_a_proposed_clarification_is_recorded_for_the_operator_and_changes_nothing(tmp_path):
    from pipeline_agents.engineering.parking import clarifications, propose_clarification

    goal = tmp_path / "goals" / "g.json"
    goal.parent.mkdir(parents=True)
    goal.write_text('{"key": "g", "description": "1. a"}')
    path = propose_clarification(tmp_path, "g", "1. any caller", "hidden-test outcome")
    record = json.loads(path.read_text())
    assert record["status"].startswith("proposed") and "operator decision" in record["apply"]
    assert goal.read_text() == '{"key": "g", "description": "1. a"}'
    assert clarifications(tmp_path, "g") == [path]


def test_an_operator_abandons_a_parked_objective_with_a_recorded_reason(tmp_path):
    """D199: the alternative a parking names besides a resume; nothing else is reset."""
    from pipeline_agents.engineering.parking import abandon

    root = _root(tmp_path)
    obj = driver.objectives(root)
    obj.create("o", "o")
    obj.create("live", "live")
    obj.park("o", "spent", {})
    obj.close()
    with pytest.raises(ValueError, match="reason"):
        abandon(root, "o", "short")
    with pytest.raises(ValueError, match="not parked"):
        abandon(root, "live", "An active objective is not abandoned by this command, ever.")
    out = abandon(root, "o", "Rewording would shape the requirements around hidden tests.",
                  by="operator agent")
    assert out == {"objective": "o", "state": "abandoned"}
    obj = driver.objectives(root)
    try:
        assert obj.objective("o")["state"] == "abandoned"
        assert obj.parking("o") is None
        assert obj.parkings("o")[0]["resume_reason"].startswith("abandoned: Rewording")
        assert obj.objective("live")["state"] == "active"
    finally:
        obj.close()


def test_an_operator_withdraws_a_goal_that_is_only_queued(tmp_path):
    """A17: a queued goal leaves the queue with a recorded reason; the goal record is kept; a
    planned goal or an objective is refused; a dependent sees the prerequisite as failed."""
    from pipeline_agents.engineering import evaldeps
    from pipeline_agents.engineering.parking import queue_view, withdraw

    root = _root(tmp_path, "a", "b", "planned")
    (root / "plans" / "planned").mkdir(parents=True)
    (root / "plans" / "planned" / "outcome.json").write_text('{"approved": true}')
    obj = driver.objectives(root)
    obj.create("b", "b")
    obj.close()
    why = "Recorded with one visible test by mistake; re-recorded under another key."
    with pytest.raises(ValueError, match="reason"):
        withdraw(root, "a", "short")
    with pytest.raises(ValueError, match="objective"):
        withdraw(root, "b", why)
    with pytest.raises(ValueError, match="planned"):
        withdraw(root, "planned", why)
    with pytest.raises(KeyError):
        withdraw(root, "nope", why)
    assert "a" in driver.queued_goals(root)
    assert withdraw(root, "a", why, by="operator (test)") == {"goal": "a", "state": "withdrawn"}
    assert "a" not in driver.queued_goals(root) and (root / "goals" / "a.json").exists()
    view = {v["key"]: v for v in queue_view(root)}
    assert view["a"]["state"] == "withdrawn" and view["a"]["detail"].startswith("Recorded")
    assert evaldeps.prerequisite_state(root, "a", {}, {}) == "failed"


def test_a_silent_planner_before_any_review_gets_one_more_attempt(tmp_path):
    """D242 (live 11-22): a planner that ended without a plan in a round no reviewer saw does
    not fail the goal; its attempt is kept and the goal is queued once more; a reviewed
    rejection stays final; a second silent ending is final."""
    root = _root(tmp_path, "g", "r")
    silent = {"approved": False, "rounds": [{"round": 1, "plan_status": "silent"}]}
    reviewed = {"approved": False, "rounds": [{"round": 1, "plan_status": "submitted"}]}
    assert driver.silent_before_review(silent) and not driver.silent_before_review(reviewed)
    for key, outcome in (("g", silent), ("r", reviewed)):
        (root / "plans" / key).mkdir(parents=True)
        (root / "plans" / key / "outcome.json").write_text(json.dumps(outcome))
    assert driver.retire_silent_plan(root, "g")
    assert "g" in driver.queued_goals(root) and "r" not in driver.queued_goals(root)
    assert (root / "plans-retired" / "g-silent-1" / "outcome.json").exists()
    (root / "plans" / "g").mkdir(parents=True, exist_ok=True)  # the planning lock made it
    (root / "plans" / "g" / "outcome.json").write_text(json.dumps(silent))
    assert not driver.retire_silent_plan(root, "g")  # the bound is spent: final
    assert "g" not in driver.queued_goals(root)


def test_resuming_an_objective_with_every_item_integrated_settles_it(tmp_path):
    """D247 (live 11-22): hash-chain-log-v2, resumed after a platform defect parked it with
    every item integrated, stayed active on an idle driver; it is settled at once now, and an
    active objective with only settled items is work for an idle driver."""
    from pipeline_agents.engineering.parking import resume

    root = _root(tmp_path)
    obj = driver.objectives(root)
    obj.create("o", "o")
    obj.add_item("o", "a", "a", "feature", {"objective": "a", "scope": ["pkg/a.py"],
                                            "checks": "def test_a():\n    pass\n"})
    obj._set("a", "integrated", {})
    obj.park("o", "spent", {})
    obj.close()
    out = resume(root, "o", "Parked by a platform defect in the contract check, now fixed.")
    assert out["state"] == "done"
    obj = driver.objectives(root)
    obj.db.execute("UPDATE objectives SET state='active' WHERE key='o'")
    obj.close()
    assert driver.has_ready_work(root)


def test_an_objective_resumed_after_a_failed_verification_is_verified_again(tmp_path):
    """D256 (live 11-23): chainlog-contract-append was parked after a verification that failed
    on a checker defect (A45), resumed by grant and settled as done; verify_finished re-verified
    a done objective only when its items changed after the last verification, so it stayed
    'done, verification pending' with nothing left to do. A resume after the last verification
    makes it pending again, even at the same main."""
    obj = Objectives(tmp_path / "objectives.db")
    try:
        obj.create("o", "t")
        obj.add_item("o", "i", "t", "feature", {"objective": "x", "scope": ["a.py"],
                                                "checks": ["true"]})
        obj.db.execute("UPDATE items SET state='integrated', updated=1 WHERE key='i'")
        obj.set_acceptance("o", "def test_x():\n    pass\n", "base")
        obj.db.execute("UPDATE objectives SET state='done' WHERE key='o'")
        assert driver.pending_verification(obj, "head") == ["o"]  # never verified
        obj.record_verification("o", "head", {"verified": False})
        assert driver.pending_verification(obj, "head") == []
        obj.db.execute("UPDATE objectives SET state='active' WHERE key='o'")
        obj.park("o", "spent", {})
        obj.unpark("o", "operator", "a checker defect, fixed", decision=("granted", "why"))
        assert obj.close_if_settled("o")
        assert driver.pending_verification(obj, "head") == ["o"]
        obj.record_verification("o", "head", {"verified": True})
        assert driver.pending_verification(obj, "head") == []  # once, not on every pass
    finally:
        obj.close()


def test_an_idle_driver_has_work_when_a_finished_objective_awaits_verification(tmp_path):
    """D266 (live 11-24): cachetools-purge-expired was resumed after D265 and settled as done; the
    driver was idle and has_ready_work saw no ready item, so the objective waited for verification
    with nobody running verify_finished (the earlier tinydb resume was verified only because that
    driver happened to be in a pass)."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "engineering.json").write_text("{}")
    obj = Objectives(root / "objectives.db")
    try:
        obj.create("o", "t")
        obj.add_item("o", "i", "t", "feature", {"objective": "x", "scope": ["a.py"],
                                                "checks": ["true"]})
        obj.db.execute("UPDATE items SET state='integrated', updated=1 WHERE key='i'")
        obj.set_acceptance("o", "def test_x():\n    pass\n", "base")
        obj.db.execute("UPDATE objectives SET state='done' WHERE key='o'")
    finally:
        obj.close()
    assert driver.has_ready_work(root)  # never verified
    obj = Objectives(root / "objectives.db")
    try:
        obj.record_verification("o", "", {"verified": True})
    finally:
        obj.close()
    assert not driver.has_ready_work(root)  # verified: nothing to do


def _held(obj, key="o"):
    """An objective returned to active by a failed verification (D152) with every item
    integrated before it (live 11-25: numkit-standardize-e6)."""
    obj.create(key, "t")
    obj.add_item(key, "i", "t", "feature", {"objective": "x", "scope": ["a.py"],
                                            "checks": ["true"]})
    obj.db.execute("UPDATE items SET state='integrated', updated=1 WHERE key='i'")
    obj.set_acceptance(key, "def test_x():\n    pass\n", "base")
    obj.record_verification(key, "head", {"verified": False})


def test_a_failed_verification_holds_a_settled_objective_open_until_something_changes(tmp_path):
    """D269 (live 11-25): numkit-standardize-e6 failed its verification and was made active
    again (D152); its replan ended without a plan (stuck, retried once by D102) and the next
    dispatch closed it as done because every item was integrated: the failure reached nobody
    (no second replan, no parking, no goal review) and the queue showed 'verification
    pending' for good. Settled items alone no longer close it; a changed item or a resume
    does (D256 unchanged)."""
    obj = Objectives(tmp_path / "objectives.db")
    try:
        _held(obj)
        assert obj.held_by_failed_verification("o")
        assert not obj.close_if_settled("o")
        assert obj.objective("o")["state"] == "active"
        assert driver.replan_needed(obj, "o")
        obj.db.execute("UPDATE items SET updated=? WHERE key='i'", (time.time() + 5,))
        assert not obj.held_by_failed_verification("o") and obj.close_if_settled("o")
        obj.create("p", "t")
        obj.add_item("p", "j", "t", "feature", {"objective": "x", "scope": ["a.py"],
                                                "checks": ["true"]})
        obj.db.execute("UPDATE items SET state='integrated', updated=1 WHERE key='j'")
        obj.set_acceptance("p", "def test_x():\n    pass\n", "base")
        obj.record_verification("p", "head", {"verified": True})
        assert not obj.held_by_failed_verification("p") and obj.close_if_settled("p")
    finally:
        obj.close()


def test_a_stuck_replan_of_a_failed_verification_is_retried_then_parked_not_closed(
        tmp_path, monkeypatch):
    """D269: the live sequence end to end in the driver loop: replan 1 ends stuck (no plan, no
    limit), the objective stays active through the pass, replan 2 reports the limit and the
    objective is parked with its evidence (D163), never 'done'."""
    root = _root(tmp_path)
    obj = driver.objectives(root)
    _held(obj)
    obj.close()
    planned, replans = [], []
    _loop(monkeypatch, root, planned, replans)
    monkeypatch.setattr(driver, "replan_needed", _REAL_REPLAN_NEEDED)
    monkeypatch.setattr(Objectives, "sync",
                        lambda self, key, store, repo=None: self.close_if_settled(key) and [])
    monkeypatch.setattr(driver, "goal_review", lambda root, key: {"verdict": "skipped"})

    def replan(root, key, log=print):
        replans.append(key)
        if len(replans) == 1:
            return {"replanned": False, "reason": "the planner ended without a plan (stuck)"}
        return {"replanned": False, "limit": True, "reason": "replan limit 1 reached"}

    monkeypatch.setattr(driver, "replan", replan)
    driver._run(root, 600, 4, 6, "worker", False)
    obj = driver.objectives(root)
    try:
        assert replans == ["o", "o"]
        assert obj.objective("o")["state"] == "parked" and len(obj.parkings("o")) == 1
    finally:
        obj.close()


def test_an_idle_driver_has_work_for_a_held_objective_only_when_a_replan_may_start(tmp_path):
    """D269: a held objective is never closed by a pass, so it is work for an idle driver only
    when a replan may start; otherwise the driver would run empty passes until the deadline."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "engineering.json").write_text("{}")
    obj = Objectives(root / "objectives.db")
    try:
        _held(obj)
    finally:
        obj.close()
    assert driver.has_ready_work(root)
    assert not driver.has_ready_work(root, replans=False)
