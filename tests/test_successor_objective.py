"""D118: a successor objective continues a blocked one with its work."""

import json

import pytest

from pipeline_agents.contracts import TaskSpec
from pipeline_agents.storage import Store


def _run_root(tmp_path):
    """A run root with objective ``old`` whose item ``old-item`` is blocked, leaving a draft."""
    from pipeline_agents.engineering.objectives import Objectives
    from pipeline_agents.repository import create_repository, git

    root = tmp_path / "run"
    (root / "runtime").mkdir(parents=True)
    (root / "inference").mkdir()
    (root / "goals").mkdir()
    repo = create_repository(tmp_path / "src", {"pkg/__init__.py": "", "pkg/a.py": "A = 1\n"})
    (root / "repo.git").symlink_to(repo)
    (root / "engineering.json").write_text(json.dumps({"profile": {}}))
    base = git(repo, "rev-parse", "refs/heads/main")
    store = Store(root / "runtime" / "state.db")
    task = store.create(TaskSpec("old-item", "Implement", ("pkg",), "old-item", "acceptance",
                                 (), max_attempts=1))
    store.close()
    (root / "inference" / f"draft-{task}.json").write_text(json.dumps(
        {"base": base, "files": {"pkg/a.py": "A = 2  # inherited\n"}}))
    obj = Objectives(root / "objectives.db")
    obj.create("old", "Old goal")
    obj.add_item("old", "old-item", "Old", "feature", {"objective": "x", "scope": ["pkg"],
                                                       "checks": "c"})
    obj._set("old-item", "blocked", {"reason": "attempts exhausted"}, task_key="old-item")
    obj.decide("old", "specification: one write", "operator evidence")
    obj.close()
    return root, base


def test_goal_records_the_objective_it_continues():
    from pipeline_agents.engineering.planner import Goal

    goal = Goal.from_dict({"key": "new", "title": "T", "description": "d",
                           "continues": "old"})
    assert goal.continues == "old"
    assert Goal.from_dict({"key": "k", "title": "T", "description": "d"}).continues == ""


def test_supersede_closes_the_continued_objective_once(tmp_path):
    from pipeline_agents.engineering.objectives import Objectives

    obj = Objectives(tmp_path / "o.db")
    obj.create("old", "Old")
    obj.supersede("old", "new", "plan of new approved")
    assert obj.objective("old")["state"] == "abandoned"
    obj.supersede("old", "new", "again")  # idempotent for the same successor
    texts = [r["text"] for r in obj.db.execute("SELECT text FROM decisions")]
    assert texts == ["continued by new"]
    with pytest.raises(ValueError):
        obj.supersede("old", "other", "a second successor")
    obj.create("done", "Done")
    obj.db.execute("UPDATE objectives SET state='done' WHERE key='done'")
    with pytest.raises(ValueError):
        obj.supersede("done", "new", "x")
    obj.close()


def test_successor_inputs_carry_the_continued_objectives_work(tmp_path, monkeypatch):
    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.planner import Goal

    root, base = _run_root(tmp_path)
    monkeypatch.setattr(driver, "rank_predecessors",
                        lambda root, preds, head, goal, cfg=None: preds)
    monkeypatch.setattr(driver, "inherited_view",
                        lambda root, preds, head, goal, cfg=None: "VIEW of " + preds[0]["item"])
    plain = driver.successor_inputs(root, Goal("x", "X", "d"), base)
    assert plain == {"brief": "", "reserved": (), "oracle": None, "predecessors": (),
                     "inherited": "", "specifications": (), "files": {}}
    goal = Goal("new", "New", "d", "def test_g():\n    assert True\n", continues="old")
    got = driver.successor_inputs(root, goal, base)
    assert [p["item"] for p in got["predecessors"]] == ["old-item"]
    assert got["reserved"] == ["old-item"]
    assert "CONTINUES old" in got["brief"] and "specification: one write" in got["brief"]
    assert got["oracle"]["files"] == {"pkg/a.py": "A = 2  # inherited\n"}
    assert got["inherited"] == "VIEW of old-item"
    assert got["files"] == {"pkg/a.py": "A = 2  # inherited\n"}  # D144: what merges use
    assert got["specifications"] == ["specification: one write"]  # D135: inherited
    from pipeline_agents.engineering.objectives import Objectives

    obj = Objectives(root / "objectives.db")
    obj.db.execute("UPDATE objectives SET state='done' WHERE key='old'")
    obj.close()
    with pytest.raises(ValueError):
        driver.successor_inputs(root, goal, base)


def test_planning_a_successor_inherits_and_supersedes(tmp_path, monkeypatch):
    from pipeline_agents.engineering import driver, planner
    from pipeline_agents.engineering.objectives import Objectives
    from pipeline_agents.engineering.planner import normalize_item

    root, base = _run_root(tmp_path)
    (root / "goals" / "new.json").write_text(json.dumps(
        {"key": "new", "title": "New", "description": "continue",
         "acceptance": "def test_g():\n    assert True\n", "continues": "old"}))
    monkeypatch.setattr(driver, "rank_predecessors",
                        lambda root, preds, head, goal, cfg=None: preds)
    monkeypatch.setattr(driver, "_pool", lambda: {"ports": {"manager": 1}, "key": "k"})
    monkeypatch.setattr(driver, "inherited_view",
                        lambda root, preds, head, goal, cfg=None: "VIEW")
    seen = {}
    item = normalize_item({"key": "finish-a", "title": "Finish A", "kind": "feature",
                           "objective": "Finish the inherited change of A.",
                           "scope": ["pkg/a.py"], "tests": "def test_a():\n    assert 0\n"})

    def fake_plan_goal(goal, workspace, planner_, reviewer, log, tests=None, **kw):
        seen.update(kw)
        return {"approved": True, "items": [item], "round": 1, "summary": "finish it"}

    monkeypatch.setattr(planner, "plan_goal", fake_plan_goal)
    outcome = driver.plan_objective(root, "new", log=lambda *a: None)
    assert outcome["adopted"] == ["finish-a"]
    assert "CONTINUES old" in seen["brief"] and seen["reserved"] == ["old-item"]
    assert seen["inherited"] == "VIEW"
    assert seen["oracle"]["files"] == {"pkg/a.py": "A = 2  # inherited\n"}
    obj = Objectives(root / "objectives.db")
    record = json.loads(obj.item("finish-a")["spec"])["record"]
    assert record["inherits"][0]["item"] == "old-item"
    assert obj.objective("old")["state"] == "abandoned"
    assert obj.objective("new")["state"] == "active"
    [why] = [r["rationale"] for r in obj.db.execute(
        "SELECT rationale FROM decisions WHERE objective='old' AND text='continued by new'")]
    assert "old-item" in why
    # the continued objective no longer asks for a replan
    assert not driver.replan_needed(obj, "old")
    obj.close()


def test_inherited_view_shows_the_best_work_and_what_it_fails(tmp_path, monkeypatch):
    """D119: the planner and plan review see the inherited work, not only its score."""
    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.planner import Goal
    from pipeline_agents.engineering.testrun import TestReport

    root, base = _run_root(tmp_path)

    class Fake:
        def run(self, commit, overlay, files, checks=None, probe=None):
            assert overlay == {"pkg/a.py": "A = 2  # inherited\n"}
            return TestReport(False, {"checks/test_goal.py::test_ok": "pass",
                                      "checks/test_goal.py::test_more": "fail"}, reported=True)

    monkeypatch.setattr(driver, "service", lambda root, cfg=None: Fake())
    goal = Goal("new", "New", "d", "def test_ok():\n    pass\n", continues="old")
    preds = [{"item": "old-item", "draft": next((root / "inference").glob("draft-*")).name,
              "base": base, "paths": ["pkg/a.py"], "reason": "attempts\n exhausted",
              "goal_tests": "1 of 2 operator tests pass"}]
    view = driver.inherited_view(root, preds, base, goal)
    assert view.startswith("From item old-item (1 of 2 operator tests pass); it was blocked: "
                           "attempts exhausted")
    assert "Visible operator tests it passes: 1 of 2; it fails: test_more" in view
    assert "-A = 1\n+A = 2  # inherited" in view and "--- a/pkg/a.py" in view
    assert driver.inherited_view(root, [], base, goal) == ""
    short = driver.inherited_view(root, preds, base, goal, limit=10)
    assert short.endswith("...[diff truncated]...")


def test_planner_and_plan_review_render_the_inherited_work(tmp_path):
    from pipeline_agents.engineering.planner import (
        INHERITED_HEADING,
        Goal,
        PlanReviewSession,
        PlanSession,
    )
    from pipeline_agents.engineering.workspace import Workspace

    files = {"pkg/__init__.py": "", "pkg/a.py": "A = 1\n"}
    goal = Goal("g", "G", "do it", "def test_g():\n    pass\n")

    def ws():
        return Workspace(files, scope=())

    plan = PlanSession(ws(), None, tmp_path / "p", goal, inherited="+A = 2 inherited")
    assert INHERITED_HEADING + "+A = 2 inherited" in plan.task_message()
    assert INHERITED_HEADING not in PlanSession(ws(), None, tmp_path / "p2", goal).task_message()
    review = PlanReviewSession(ws(), None, tmp_path / "r", goal,
                               {"summary": "s", "items": []}, inherited="+A = 2 inherited")
    assert INHERITED_HEADING + "+A = 2 inherited" in review.request()


def test_a_mutation_run_that_collected_no_test_is_not_a_zero_break():
    """2026-11-15: a profile without "-o addopts=" made pytest exit 4 on every validation run,
    and every candidate read as "breaks 0 tests"."""
    from types import SimpleNamespace

    from pipeline_agents.engineering.taskgen import validate
    from pipeline_agents.engineering.testrun import TestReport

    class Service:
        def evaluate(self, commit, overlay, targets):
            report = TestReport(False, {}, reported=True,
                                output="error: unrecognized arguments: --cov-append")
            return SimpleNamespace(report=report, regression=SimpleNamespace(broken=[]))

    mutation = SimpleNamespace(path="a.py", source="x = 1\n")
    broken, detail = validate(Service(), "c", mutation, ["tests/test_a.py"])
    assert broken is None and detail.startswith("no test ran:") and "--cov-append" in detail


def test_check_plan_reports_how_much_of_an_item_the_inherited_work_passes(tmp_path):
    """D123: the planner and the plan review see how many of an item's planned tests the work
    it inherits already passes (the remaining work), from the inherited files in its scope."""
    from pipeline_agents.engineering.planner import Goal, PlanSession
    from pipeline_agents.engineering.testrun import TestReport
    from pipeline_agents.engineering.workspace import Workspace

    runs = []

    class Tests:
        def run(self, commit, overlay, files, checks=None, probe=None):
            runs.append(dict(overlay))
            if not overlay:  # the base: everything fails, as it must
                return TestReport(False, {"checks/t.py::test_a": "fail",
                                          "checks/t.py::test_b": "fail"}, reported=True)
            return TestReport(False, {"checks/t.py::test_a": "pass",
                                      "checks/t.py::test_b": "fail"}, reported=True)

    files = {"pkg/__init__.py": "", "pkg/a.py": "A = 1\n"}
    session = PlanSession(Workspace(files, scope=()), None, tmp_path / "p",
                          Goal("g", "G", "d"), Tests(), commit="c",
                          oracle={"files": {"pkg/a.py": "A = 2\n", "pkg/b.py": "B = 2\n"},
                                  "checks": "def test_g():\n    pass\n"})
    session._on_inherited = PlanSession._on_inherited.__get__(session)
    item = {"key": "it", "scope": ["pkg/a.py"], "tests": "def test_a():\n    pass\n"}
    got = session._on_inherited(item, item["tests"])
    assert got == {"passed": 1, "of": 2, "failing": ["test_b"]}
    assert runs[-1] == {"pkg/a.py": "A = 2\n"}  # only the inherited files in the item's scope
    assert session._on_inherited({**item, "scope": ["pkg/c.py"]}, item["tests"]) is None
    # an item that depends on another also runs with its prerequisite's inherited files
    session.state["items"]["core"] = {"key": "core", "scope": ["pkg/b.py"], "depends_on": []}
    session._on_inherited({**item, "depends_on": ["core"]}, item["tests"])
    assert runs[-1] == {"pkg/a.py": "A = 2\n", "pkg/b.py": "B = 2\n"}
    session.oracle = None
    assert session._on_inherited(item, item["tests"]) is None


def test_checks_pass_on_honours_the_required_repository_tests():
    """D126: a generated repair's acceptance file is a declaration that always passes; the
    repository tests it requires must pass too."""
    from pipeline_agents.engineering.driver import checks_pass_on
    from pipeline_agents.engineering.testrun import TestReport

    checks = ("# pipeline-require-pass: tests/test_ops.py::test_inc[json]\n\n"
              "def test_declared():\n    assert True\n")
    seen = {}

    class Tests:
        def __init__(self, required):
            self.required = required

        def run(self, commit, overlay, files, checks=None, probe=None):
            seen["files"] = files
            return TestReport(False, {"checks/test_acceptance.py::test_declared": "pass",
                                      "tests/test_ops.py::test_inc[json]": self.required},
                              reported=True)

    assert checks_pass_on(Tests("pass"), "c", checks)[0]
    assert seen["files"] == ["tests/test_ops.py"]
    assert not checks_pass_on(Tests("fail"), "c", checks)[0]


def test_a_long_goal_text_does_not_push_the_decisions_out_of_the_brief(tmp_path):
    """D133: the goal text is shortened first; decisions and item states stay whole."""
    from pipeline_agents.engineering.objectives import Objectives

    obj = Objectives(tmp_path / "o.db")
    obj.create("g", "Goal", "requirement. " * 400)  # about 5,200 characters
    obj.add_item("g", "it", "Item", "feature", {"objective": "x", "scope": ["a.py"],
                                                "checks": "c"})
    obj.decide("g", "specification: ids are recomputed after a commit", "operator evidence")
    brief = obj.brief("g")
    assert len(brief) <= 4000 + 20
    assert "specification: ids are recomputed after a commit" in brief
    assert "- [proposed] it (feature): Item" in brief
    assert "goal text shortened" in brief
    short = Objectives(tmp_path / "s.db")
    short.create("s", "Short", "do it")
    short.decide("s", "a decision", "why")
    assert "goal text shortened" not in short.brief("s") and "a decision" in short.brief("s")
    obj.close()
    short.close()


def test_operator_specifications_reach_the_items_implementer(tmp_path):
    """D134: specification decisions of an objective are in every dispatched item's record
    and in its implementer's prompt."""
    from test_engineering_session import Scripted

    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.engineering.objectives import Objectives
    from pipeline_agents.engineering.toolloop import Limits
    from pipeline_agents.repository import create_repository, git

    obj = Objectives(tmp_path / "o.db")
    obj.create("g", "Goal", "do it")
    obj.add_item("g", "it", "Item", "feature", {"objective": "restore ids on commit",
                                                "scope": ["pkg/"], "checks": "c"})
    obj.decide("g", "plan approved in round 1 (1 items)", "planner")
    obj.decide("g", "specification: ids are recomputed after a commit", "operator evidence")
    assert obj.specifications("g") == ["specification: ids are recomputed after a commit"]
    records = []

    class Sched:
        def submit_engineering(self, task, tier, manager, record, checks_provenance):
            records.append(record)

    obj.dispatch("g", Sched())
    assert records[0]["specifications"] == ["specification: ids are recomputed after a commit"]
    obj.close()

    repo = create_repository(tmp_path / "p", {"pkg/a.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")
    client = Scripted([[("create_file", {"path": "pkg/b.py", "content": "B = 1\n"})],
                       [("submit", {"summary": "x"})]])
    adapter = EngineerAdapter(tmp_path / "inf", client, "engineer/m/implementer", None,
                              limits=Limits(max_steps=4, final_tool="submit"))
    context, _, _ = engineering_context(repo, {"id": "task-1"},
                                        {"objective": "restore ids on commit", "paths": ["pkg/"],
                                         "checks": ""}, records[0], base, "manager", "implement",
                                        ())  # fmt: skip
    try:
        adapter.implement(context)
    except (RuntimeError, ValueError):
        pass
    prompt = client.prompts[0][1]["content"]
    assert "OPERATOR SPECIFICATIONS" in prompt and "ids are recomputed after a commit" in prompt



def test_the_plan_review_sees_the_operator_specifications(tmp_path):
    """D135: the plan review is shown the objective's specifications."""
    from pipeline_agents.engineering.planner import Goal, PlanReviewSession
    from pipeline_agents.engineering.workspace import Workspace

    review = PlanReviewSession(Workspace({"pkg/a.py": "A = 1\n"}, scope=()), None,
                               tmp_path / "r", Goal("g", "G", "d"),
                               {"summary": "s", "items": []},
                               specifications=("specification: ids are recomputed",))
    text = review.request()
    assert "OPERATOR SPECIFICATIONS" in text and "ids are recomputed" in text


def test_the_gate_rejects_a_change_that_breaks_operator_tests_passing_on_main(tmp_path):
    """D136: goal tests that pass on the base and fail (twice) with the change reject it;
    visible ones are named, hidden ones only counted; a flaky failure is not a regression."""
    from types import SimpleNamespace

    from pipeline_agents.engineering.adapter import EngineeringGate
    from pipeline_agents.engineering.testrun import TestReport
    from pipeline_agents.repository import create_repository, git, worktree

    goal = ("def test_visible():\n    pass\n\n\n# ==== PLATFORM HOLDOUT: hidden from "
            "implementers and reviewers ====\n\n\ndef test_hidden():\n    pass\n\n\n"
            "def test_flaky():\n    pass\n")
    repo = create_repository(tmp_path / "p", {"a.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")
    work = tmp_path / "w"
    worktree(repo, work, base)
    (work / "a.py").write_text("A = 2\n")
    git(work, "add", "-A")
    git(work, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    commit = git(work, "rev-parse", "HEAD")
    runs = {"after": 0}

    class Tests:
        work = tmp_path / "t"

        def evaluate(self, commit, overlay, targets, checks, base=None):
            report = SimpleNamespace(counts={"pass": 1, "fail": 0, "error": 0, "skip": 0})
            return SimpleNamespace(passed=True, render=lambda n: "PASSED", report=report,
                                   required_missing=[], as_record=lambda: {},
                                   regression=SimpleNamespace(broken=[], fixed=[]))

        def run(self, c, overlay, files, checks=None, probe=None):
            ids = ("checks/test_goal.py::test_visible", "checks/test_goal.py::test_hidden",
                   "checks/test_goal.py::test_flaky")
            if c == base:
                return TestReport(False, {i: "pass" for i in ids}, reported=True)
            runs["after"] += 1
            flaky = "fail" if runs["after"] == 1 else "pass"
            return TestReport(False, {ids[0]: "fail", ids[1]: "error", ids[2]: flaky},
                              reported=True)

    checks = tmp_path / "checks" / "task-1"
    checks.mkdir(parents=True)
    (checks / "test_acceptance.py").write_text("def test_x():\n    pass\n")
    gate = EngineeringGate(Tests(), probes=False, goal_checks=lambda d: goal)
    result = gate.check(work, checks)
    assert not result.passed
    assert "breaks 2 of the objective's operator tests" in result.output
    assert "test_visible" in result.output and "1 hidden test(s)" in result.output
    assert "test_hidden" not in result.output
    # the flaky test passes on its next runs: only the confirmed two remain
    assert gate.goal_regressions(base, commit, goal) == ["test_hidden", "test_visible"]
    unrelated = EngineeringGate(Tests(), probes=False, goal_checks=lambda d: None)
    assert unrelated.check(work, checks).passed


def test_a_replan_brief_says_where_main_stands_on_the_operator_tests(tmp_path, monkeypatch):
    """D140: counts and visible failures by name; D145: the holdout is not run, not counted."""
    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.planner import Goal
    from pipeline_agents.engineering.testrun import TestReport

    goal = Goal("g", "G", "d", "def test_a():\n    pass\n\n\ndef test_b():\n    pass\n\n\n"
                "# ==== PLATFORM HOLDOUT: hidden from implementers and reviewers ====\n\n\n"
                "def test_secret():\n    pass\n")
    seen = []

    class Tests:
        def run(self, commit, overlay, files, checks=None, probe=None):
            seen.append(checks["test_goal.py"])
            return TestReport(False, {"checks/test_goal.py::test_a": "pass",
                                      "checks/test_goal.py::test_b": "fail"},
                              reported=True)

    monkeypatch.setattr(driver, "service", lambda root, cfg=None: Tests())
    text = driver.operator_progress(tmp_path, "abcdef123456789", goal)
    assert text.startswith("VISIBLE OPERATOR TESTS ON MAIN (abcdef123456): 1 of 2 pass")
    assert "failing: test_b" in text and "hidden" not in text
    assert "test_secret" not in seen[0] and "test_secret" not in text
    assert driver.operator_progress(tmp_path, "c", Goal("g", "G", "d")) == ""


def test_operator_reasons_may_not_cite_counts_that_include_the_holdout(tmp_path):
    """D145: a grant reason reaches planners' briefs; '21/30' over a suite with hidden tests
    is refused, a count of the visible tests is accepted."""
    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.objectives import Objectives

    checks = ("def test_a():\n    pass\n\n\ndef test_b():\n    pass\n\n\n"
              "# ==== PLATFORM HOLDOUT: hidden from implementers and reviewers ====\n\n\n"
              "def test_secret():\n    pass\n")
    obj = Objectives(tmp_path / "objectives.db")
    obj.create("g", "G", "d")
    obj.set_acceptance("g", checks, "base", "operator")
    obj.close()
    assert "includes hidden ones" in driver.holdout_count_problem(tmp_path, "main 2/3 pass")
    assert driver.holdout_count_problem(tmp_path, "2 of 3 operator tests") != ""
    assert driver.holdout_count_problem(tmp_path, "main passes 1 of 2 visible tests") == ""
    long = "a platform defect lost the replan; main passes 2/3 of the operator tests now"
    with pytest.raises(ValueError, match="hidden"):
        driver.grant_replan(tmp_path, "g", long)
    assert driver.holdout_count_problem(tmp_path / "none", "2/3") == ""


def test_a_failed_verification_returns_the_objective_to_work(tmp_path, monkeypatch):
    """D152: a done objective whose verification fails is active again, with reasons a
    planner may see (no test names), and replan_needed fires; a verified one stays done."""
    import subprocess

    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.objectives import Objectives
    from pipeline_agents.repository import create_repository

    repo = create_repository(tmp_path / "src", {"a.py": "A = 1\n"})
    root = tmp_path / "run"
    subprocess.run(["git", "clone", "-q", "--bare", str(repo), str(root / "repo.git")],
                   check=True)
    obj = Objectives(root / "objectives.db")
    obj.create("g", "G", "d")
    obj.set_acceptance("g", "def test_a():\n    pass\n", "base", "operator")
    obj.add_item("g", "it", "It", "feature", {"objective": "x", "scope": ["a.py"],
                                               "checks": "c"})
    obj._set("it", "integrated")
    obj.db.execute("UPDATE objectives SET state='done' WHERE key='g'")
    obj.close()
    report = {"verified": False, "tests_passed": False, "all_integrated": True,
              "contracts": ["pkg/__init__.py::T: T is not defined in pkg/__init__.py"],
              "diagnostics": [], "new_cycles": [],
              "unreviewed_probe_findings": [
                  "[P2] PARTIAL in a.py::T.__exit__ (line 3: `self._commit()`), raising "
                  "RuntimeError there, test checks/test_objective.py::test_secret_name: ..."]}

    def fake_verify(root_, key):
        o = Objectives(root_ / "objectives.db")
        head = subprocess.run(["git", "--git-dir", str(root_ / "repo.git"), "rev-parse",
                               "refs/heads/main"], capture_output=True, text=True).stdout.strip()
        o.record_verification(key, head, report)
        o.close()
        return report

    monkeypatch.setattr(driver, "verify", fake_verify)
    assert driver.verify_finished(root) == {"g": False}
    obj = Objectives(root / "objectives.db")
    assert obj.objective("g")["state"] == "active" and driver.replan_needed(obj, "g")
    why = obj.db.execute("SELECT text, rationale FROM decisions WHERE text LIKE "
                         "'%(D152)%'").fetchone()
    assert "contract: pkg/__init__.py::T" in why["rationale"]
    assert "acceptance tests or the repository tests fail" in why["rationale"]
    assert "unaccepted failure-path finding: [P2] PARTIAL in a.py::T.__exit__" in why["rationale"]
    assert "test_secret_name" not in why["rationale"]
    obj.close()
    assert driver.verify_finished(root) == {}  # active now: nothing done to verify
    # verified: stays done, and is not verified again at the same main
    report.update(verified=True, tests_passed=True, contracts=[],
                  unreviewed_probe_findings=[])
    obj = Objectives(root / "objectives.db")
    obj.db.execute("UPDATE objectives SET state='done' WHERE key='g'")
    obj.db.execute("DELETE FROM verifications")
    obj.close()
    assert driver.verify_finished(root) == {"g": True}
    assert driver.verify_finished(root) == {}
    # main moves for other work: a finished, verified objective is not judged again
    work = tmp_path / "w"
    subprocess.run(["git", "clone", "-q", str(root / "repo.git"), str(work)], check=True)
    (work / "b.py").write_text("B = 1\n")
    for cmd in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm",
                                "other"], ["push", "-q", "origin", "HEAD:main"]):
        subprocess.run(["git", "-C", str(work), *cmd], check=True)
    assert driver.verify_finished(root) == {}
    obj = Objectives(root / "objectives.db")
    assert obj.objective("g")["state"] == "done" and not driver.replan_needed(obj, "g")
    obj.close()
