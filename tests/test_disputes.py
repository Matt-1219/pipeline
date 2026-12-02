"""D94: disputes of planned tests. The models are scripted fixtures; the test service is a
fake whose outcomes are set per call. These tests show the machinery, never model ability."""

import json

import pytest
from test_engineering_session import Scripted

from pipeline_agents.context_pack import HIDDEN_MARKER, splice_visible, visible_checks
from pipeline_agents.contracts import ChecksAmended, InfrastructureFailure, TaskSpec
from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
from pipeline_agents.engineering.disputes import (
    AMENDED_PREFIX,
    DISPUTE_PREFIX,
    check_source,
    check_units,
    disputable_tests,
    replace_test,
    validate_amendment,
)
from pipeline_agents.engineering.testrun import Evaluation, Regression, TestReport
from pipeline_agents.engineering.toolloop import Limits
from pipeline_agents.repository import create_repository, git
from pipeline_agents.storage import MAX_AMENDMENTS, Store

VISIBLE = '''import pytest


def test_a():
    assert 1 + 1 == 2


@pytest.mark.parametrize("x", [1])
def test_b(x):
    from pkg.b import B
    assert B.writes == 3


class TestC:
    def test_c(self):
        assert True


def test_pipeline_contract_0():
    _pipeline_contract("pkg.b", "B", None)
'''
HOLDOUT = "def test_h():\n    assert 2 == 2\n"
CHECKS = VISIBLE + "\n\n" + HIDDEN_MARKER + "\n" + HOLDOUT
GOOD = "def test_b(x):\n    from pkg.b import B\n    assert B.count == 3\n"
B_ID = "checks/test_acceptance.py::test_b[1]"


class FakeTests:
    """evaluate: the implementer's runs (test_b fails); run: the adjudicator's own runs and
    the platform's execution of an amendment (base: fail unless ``base_pass``)."""

    work = "."

    def __init__(self, base_pass=False):
        self.base_pass, self.runs = base_pass, []

    def evaluate(self, commit, overlay=None, targets=None, checks=None, base=None):
        acceptance = {"checks/test_acceptance.py::test_a": "pass", B_ID: "fail"}
        report = TestReport(False, {**acceptance, "tests/test_x.py::t": "pass"},
                            output="FAILED test_b: AttributeError: B has no attribute "
                                   "'writes'", reported=True)  # fmt: skip
        return Evaluation(report, Regression(), acceptance, [])

    def run(self, commit, overlay=None, files=None, checks=None, probe=None):
        self.runs.append((bool(overlay), dict(checks or {})))
        source = next(iter((checks or {}).values()), "")
        ok = self.base_pass if not overlay else ("count" in source)
        outcome = "pass" if ok else "fail"
        return TestReport(ok, {B_ID: outcome}, output="", reported=True)


class Padded(Scripted):
    """A scripted model that keeps looking at its diff once its turns are used."""

    def chat(self, messages, tools, max_tokens, timeout):
        if self.calls >= len(self.turns):
            self.turns.append([("diff", {})])
        return super().chat(messages, tools, max_tokens, timeout)


def implementer_turns():
    return [
        [("create_file", {"path": "pkg/b.py", "content": "class B:\n    count = 3\n"})],
        [("run_tests", {})],
        [("dispute_test", {"test": "test_b", "reason": "The task says B counts writes in "
                           "B.count; the test reads B.writes, which the task never defines.",
                           "evidence": "task line 1"})],
    ]  # fmt: skip


def run_adapter(tmp_path, implementer, adjudicator, tests, feedback=(), provenance="planned",
                checks=None):
    repo = tmp_path / "p" / "repo.git"
    if not repo.exists():
        create_repository(tmp_path / "p", {"pkg/__init__.py": "", "pkg/a.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")
    adapter = EngineerAdapter(tmp_path / "inf", implementer, "engineer/m/implementer", tests,
                              limits=Limits(max_steps=10, final_tool="submit"),
                              adjudicator=(lambda: adjudicator) if adjudicator else None)
    context, _, _ = engineering_context(
        repo, {"id": "task-1"},
        {"objective": "Add pkg/b.py with class B whose count attribute counts writes.",
         "paths": ["pkg/"], "checks": checks or CHECKS},
        {"provenance": provenance}, base, "manager", "implement", feedback)  # fmt: skip
    try:
        return adapter.implement(context), context
    except (RuntimeError, ChecksAmended) as exc:
        return exc, context


# ---------------------------------------------------------------- pure functions
def test_units_and_disputable_tests_exclude_contract_and_holdout():
    assert set(check_units(VISIBLE)) == {"test_a", "test_b", "TestC.test_c",
                                        "test_pipeline_contract_0"}
    assert disputable_tests(CHECKS) == ("test_a", "test_b", "TestC.test_c")
    assert "test_h" not in disputable_tests(CHECKS)
    assert check_source(CHECKS, "test_b").startswith("@pytest.mark.parametrize")


def test_replace_keeps_everything_else_byte_identical():
    amended = replace_test(CHECKS, "test_b", GOOD)
    assert amended.endswith(HIDDEN_MARKER + "\n" + HOLDOUT)
    assert "B.count" in check_source(amended, "test_b") and "parametrize" not in amended
    assert validate_amendment(CHECKS, amended, "test_b") == []
    method = replace_test(CHECKS, "TestC.test_c", "def test_c(self):\n    assert 1\n")
    assert "    def test_c(self):\n        assert 1\n" in method
    assert validate_amendment(CHECKS, method, "TestC.test_c") == []


@pytest.mark.parametrize("bad, message", [
    ("def test_x(x):\n    assert True\n", "exactly one function named 'test_b'"),
    ("import os\ndef test_b(x):\n    assert True\n", "exactly one function"),
    ("def test_b(x):\n    pass\n", "asserts nothing"),
    ("def test_b(x:\n", "does not parse"),
])  # fmt: skip
def test_replacement_shape_is_enforced(bad, message):
    with pytest.raises(ValueError, match=message):
        replace_test(CHECKS, "test_b", bad)


def test_validation_detects_changes_outside_the_disputed_test():
    amended = replace_test(CHECKS, "test_b", GOOD)
    assert validate_amendment(CHECKS, CHECKS, "test_b") == [
        "the replacement is identical to the original test"]
    tampered = amended.replace("assert 1 + 1 == 2", "assert True")
    assert "text outside the disputed test changed" in validate_amendment(CHECKS, tampered,
                                                                          "test_b")
    hidden = amended.replace("assert 2 == 2", "assert True")
    assert "the hidden part of the checks changed" in validate_amendment(CHECKS, hidden,
                                                                         "test_b")


def test_splice_keeps_the_hidden_part():
    amended_visible = replace_test(visible_checks(CHECKS), "test_b", GOOD)
    full = splice_visible(CHECKS, amended_visible)
    assert full.split(HIDDEN_MARKER)[1] == CHECKS.split(HIDDEN_MARKER)[1]
    assert visible_checks(full).rstrip() == amended_visible.rstrip()


# ---------------------------------------------------------------- adapter flow
def test_an_amended_test_is_returned_validated_and_recorded(tmp_path):
    adjudicator = Scripted([
        [("run_tests", {"test_source": GOOD, "on": "base"})],
        [("decide", {"verdict": "amend", "rationale": "The task defines count, not writes.",
                     "replacement": GOOD})]])  # fmt: skip
    tests = FakeTests()
    out, context = run_adapter(tmp_path, Scripted(implementer_turns()), adjudicator, tests)
    assert isinstance(out, ChecksAmended)
    assert out.feedback.startswith(AMENDED_PREFIX) and "B.count" in out.feedback
    assert out.record["original"].endswith("assert B.writes == 3")
    assert "B.count" in out.record["replacement"]
    assert out.record["dispute"]["outcome"] == "fail" and "writes" in out.record["dispute"][
        "output"]
    assert out.record["adjudication"]["base_outcome"] == "fail"
    assert out.record["adjudication"]["change_outcome"] == "pass"
    # the adjudicator saw the claim, the executed outcome and the change, in a fresh context
    request = adjudicator.prompts[0][1]["content"]
    assert "interested party" in request and "B.writes" in request and "+class B" in request
    assert HIDDEN_MARKER not in request and "test_h" not in request
    # the draft is kept for the next attempt; the pending dispute is settled
    assert json.loads((tmp_path / "inf/draft-task-1.json").read_text())["files"]
    assert not (tmp_path / "inf/dispute-task-1.json").exists()


def test_an_upheld_test_stands_and_the_attempt_fails_with_the_reasoning(tmp_path):
    adjudicator = Scripted([[("decide", {"verdict": "uphold", "rationale": "Writes are "
                                         "counted in writes per the task's second step."})]])
    out, _ = run_adapter(tmp_path, Scripted(implementer_turns()), adjudicator, FakeTests())
    assert isinstance(out, RuntimeError)
    assert str(out).startswith(DISPUTE_PREFIX + " of test_b not accepted: an independent")
    assert "second step" in str(out)


def test_an_amendment_that_passes_on_the_base_is_refused(tmp_path):
    adjudicator = Scripted([[("decide", {"verdict": "amend", "rationale": "weaker",
                                         "replacement": GOOD})]])
    out, _ = run_adapter(tmp_path, Scripted(implementer_turns()), adjudicator,
                         FakeTests(base_pass=True))
    assert isinstance(out, RuntimeError) and "passes on the base tree" in str(out)


def test_no_dispute_tool_without_planned_provenance_or_adjudicator(tmp_path):
    out, _ = run_adapter(tmp_path, Padded(implementer_turns()), None, FakeTests())
    assert isinstance(out, RuntimeError) and DISPUTE_PREFIX not in str(out)
    out, _ = run_adapter(tmp_path / "op", Padded(implementer_turns()), Scripted([]),
                         FakeTests(), provenance="operator")
    assert isinstance(out, RuntimeError) and DISPUTE_PREFIX not in str(out)


def test_disputes_are_bounded_per_task(tmp_path):
    feedback = (f"Implementation failure: {DISPUTE_PREFIX} of test_b not accepted: x",
                f"{AMENDED_PREFIX}: test_a was amended")
    out, _ = run_adapter(tmp_path, Padded(implementer_turns()), Scripted([]), FakeTests(),
                         feedback)
    assert isinstance(out, RuntimeError) and "Test dispute" not in str(out)


def test_the_dispute_tool_refuses_premature_or_baseless_disputes(tmp_path):
    turns = [
        [("dispute_test", {"test": "test_b", "reason": "x" * 50})],  # no change yet
        [("create_file", {"path": "pkg/b.py", "content": "class B:\n    count = 3\n"})],
        [("dispute_test", {"test": "test_b", "reason": "x" * 50})],  # tests not run
        [("run_tests", {})],
        [("dispute_test", {"test": "test_h", "reason": "x" * 50})],  # holdout: unknown
        [("dispute_test", {"test": "test_pipeline_contract_0", "reason": "x" * 50})],
        [("dispute_test", {"test": "test_a", "reason": "x" * 50})],  # passes
        [("dispute_test", {"test": "test_b", "reason": "too short"})],
    ]
    turns.insert(0, [("view", {"target": "pkg/a.py"})])
    out, _ = run_adapter(tmp_path, Padded(turns), Scripted([]), FakeTests())
    assert isinstance(out, RuntimeError)  # ran out of calls; nothing was adjudicated
    events = [json.loads(x) for x in next((tmp_path / "inf").glob("implement-*"))
              .joinpath("events.jsonl").read_text().splitlines()]  # fmt: skip
    texts = [e["text"] for e in events if e["type"] == "tool" and e["name"] == "dispute_test"]
    assert "Make your change first" in texts[0]
    assert "Run run_tests" in texts[1]
    assert "cannot be disputed" in texts[2] and "cannot be disputed" in texts[3]
    assert "passes on your change" in texts[4]
    assert "Explain why" in texts[5]


def test_an_interrupted_adjudication_resumes_without_a_new_implementer_session(tmp_path):
    implementer = Scripted(implementer_turns())
    adjudicator = Scripted([[("view", {"target": "pkg/b.py"})],
                            InfrastructureFailure("model server unreachable")])
    out, _ = run_adapter(tmp_path, implementer, adjudicator, FakeTests())
    assert isinstance(out, InfrastructureFailure)  # the coordinator records an interruption
    assert (tmp_path / "inf/dispute-task-1.json").exists()
    fresh = Scripted([])  # the implementer must not be called again
    resumed = Scripted([[("decide", {"verdict": "uphold", "rationale": "stands"})]])
    out, _ = run_adapter(tmp_path, fresh, resumed, FakeTests())
    assert fresh.calls == 0 and isinstance(out, RuntimeError) and "stands" in str(out)
    assert resumed.calls == 1  # the transcript's first call was not repeated


# ---------------------------------------------------------------- store
def test_store_amendment_is_uncharged_recorded_and_bounded(tmp_path):
    s = Store(tmp_path / "state.db")
    t = s.create(TaskSpec("one", "x", ("pkg",), "one", CHECKS, max_attempts=1))
    for i in range(MAX_AMENDMENTS):
        gen = s.claim(t, "worker")
        assert gen is not None
        new = CHECKS.replace("B.writes", f"B.count{i}")
        s.amend_checks(t, gen, new, {"test": "test_b", "original": "o", "replacement": "r"},
                       f"{AMENDED_PREFIX}: {i}")  # fmt: skip
        task = s.task(t)
        assert task["state"] == "ready" and json.loads(task["spec"])["checks"] == new
        assert s.charged_attempts(task) == 0
    gen = s.claim(t, "worker")
    with pytest.raises(PermissionError, match="amendments"):
        s.amend_checks(t, gen, CHECKS, {"test": "test_b"}, "x")
    with pytest.raises(PermissionError, match="Stale"):
        s.amend_checks(t, gen - 1, CHECKS, {"test": "test_b"}, "x")
    rows = [json.loads(r["data"]) for r in s.db.execute(
        "SELECT data FROM events WHERE kind='checks_amended'")]
    assert len(rows) == MAX_AMENDMENTS and rows[0]["original"] == "o"
    assert rows[0]["checks_before_sha256"] != rows[0]["checks_after_sha256"]
    assert json.loads(s.task(t)["feedback"])[-1] == f"{AMENDED_PREFIX}: 1"


# ---------------------------------------------------------------- D100: platform disputes
def _ended_sessions(tmp_path, base, failing=(B_ID,), n=2):
    import time as _time

    for i in range(n):
        d = tmp_path / "inf" / f"implement-task-1-old{i}"
        (d / "evaluations").mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"status": "timeout"}))
        (d / "checkpoint.json").write_text(json.dumps({"workspace": {"base_commit": base}}))
        acceptance = {"checks/test_acceptance.py::test_a": "pass",
                      **{t: "fail" for t in failing}}
        (d / "evaluations" / "01.json").write_text(json.dumps({
            "acceptance": acceptance, "report": {"output": "test_b: AttributeError writes"}}))
        (d / "events.jsonl").write_text("{}\n")
        _time.sleep(0.01)


def test_the_platform_disputes_tests_that_failed_two_sessions_running(tmp_path):
    repo = create_repository(tmp_path / "p", {"pkg/__init__.py": "", "pkg/a.py": "A = 1\n"})
    _ended_sessions(tmp_path, git(repo, "rev-parse", "refs/heads/main"))
    implementer = Scripted([])  # must not be called: the amendment comes first
    adjudicator = Scripted([[("decide", {"verdict": "amend", "rationale": "count, not writes",
                                         "replacement": GOOD})]])
    out, _ = run_adapter(tmp_path, implementer, adjudicator, FakeTests())
    assert isinstance(out, ChecksAmended) and implementer.calls == 0
    assert out.feedback.startswith(AMENDED_PREFIX) and out.record["platform"]
    assert "B.count" in check_source(out.checks, "test_b")
    assert "Raised by the platform" in adjudicator.prompts[0][1]["content"]
    assert json.loads((tmp_path / "inf/auto-disputes-task-1.json").read_text()) == {
        "test_b": "amend"}


def test_an_upheld_platform_dispute_is_a_note_and_is_not_repeated(tmp_path):
    repo = create_repository(tmp_path / "p", {"pkg/__init__.py": "", "pkg/a.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")
    _ended_sessions(tmp_path, base)
    adjudicator = Scripted([[("decide", {"verdict": "uphold", "rationale": "writes is "
                                         "specified in step 2"})]])
    implementer = Padded([[("view", {"target": "pkg/a.py"})]])
    out, _ = run_adapter(tmp_path, implementer, adjudicator, FakeTests())
    assert isinstance(out, RuntimeError) and adjudicator.calls == 1
    assert "checked by the platform" in implementer.prompts[0][1]["content"]
    again = Scripted([])  # already adjudicated: no second adjudication
    out, _ = run_adapter(tmp_path, Padded([[("view", {"target": "pkg/a.py"})]]), again,
                         FakeTests())
    assert again.calls == 0


def test_no_platform_dispute_without_two_ended_sessions_on_this_base(tmp_path):
    create_repository(tmp_path / "p", {"pkg/__init__.py": "", "pkg/a.py": "A = 1\n"})
    _ended_sessions(tmp_path, "0" * 40)  # another base
    adjudicator = Scripted([])
    out, _ = run_adapter(tmp_path, Padded([[("view", {"target": "pkg/a.py"})]]), adjudicator,
                         FakeTests())
    assert adjudicator.calls == 0


def test_a_test_file_that_fails_to_collect_errors_every_test_in_it():
    """D129: a planned test file importing the module the change creates fails to collect on
    the base; that is "error" (fails on the base, as an amendment must), not "missing"."""
    from pipeline_agents.engineering.disputes import _outcome
    from pipeline_agents.engineering.testrun import TestReport

    collection = TestReport(False, {"checks/test_acceptance.py": "error"}, reported=True)
    assert _outcome(collection, "test_x") == "error"
    ran = TestReport(False, {"checks/test_acceptance.py::test_x": "pass"}, reported=True)
    assert _outcome(ran, "test_x") == "pass" and _outcome(ran, "test_y") == "missing"
    assert _outcome(TestReport(False, {}, reported=False), "test_x") == "missing"


def test_a_refused_automatic_amendment_is_checked_again_with_the_current_validator(tmp_path):
    """D130: the recorded replacement of an amendment the validator refused is validated
    again (no model); it is returned when it now passes, and nothing else changes."""
    import json as _json
    from types import SimpleNamespace

    from pipeline_agents.engineering.adapter import EngineerAdapter
    from pipeline_agents.engineering.testrun import TestReport
    from pipeline_agents.engineering.workspace import Workspace

    checks = ("from pkg.feature import f\n\n\ndef test_a():\n    assert f() == 1\n\n\n"
              "def test_b():\n    assert f() == 3\n")
    replacement = "def test_b():\n    assert f() == 2\n"

    class Tests:
        work = tmp_path / "t"

        def run(self, commit, overlay, files, checks=None, probe=None):
            if not overlay:  # the base: the new module is missing, the file fails to collect
                return TestReport(False, {"checks/test_acceptance.py": "error"}, reported=True)
            return TestReport(False, {"checks/test_acceptance.py::test_a": "pass",
                                      "checks/test_acceptance.py::test_b": "pass"},
                              reported=True)

    folder = tmp_path / "inf" / "adjudicate-task0001-auto-02"
    folder.mkdir(parents=True)
    (folder / "adjudication.json").write_text(_json.dumps({
        "verdict": "amend_refused", "rationale": "f returns 2 by the task's own text",
        "replacement": replacement, "problems": ["the amended test did not run on the base tree"],
        "dispute": {"test": "test_b", "reason": "r", "evidence": "", "outcome": "fail",
                    "output": ""}}))
    adapter = EngineerAdapter(tmp_path / "inf", None, "engineer/m/implementer", Tests())
    ws = Workspace({"pkg/__init__.py": "", "pkg/feature.py": "def f():\n    return 2\n"},
                   scope=("pkg/",))
    ws.base = {"pkg/__init__.py": ""}  # the change created pkg/feature.py
    ctx = SimpleNamespace(task_id="task0001-xyz", base_commit="c")
    dispute, result = adapter._revalidate(ctx, ws, checks, "test_b")
    assert result.verdict == "amend" and result.base_outcome == "error"
    assert "assert f() == 2" in result.checks and "assert f() == 1" in result.checks
    assert dispute.test == "test_b"
    assert adapter._revalidate(ctx, ws, checks, "test_a") is None  # no record for it


def test_an_amendment_passing_on_the_item_base_counts_where_the_objective_was_planned():
    """D141: a prerequisite may have delivered the behaviour; it must fail at planned_at."""
    from pipeline_agents.engineering.disputes import objective_base_outcome
    from pipeline_agents.engineering.testrun import TestReport

    class Tests:
        def __init__(self, outcome):
            self.outcome = outcome

        def run(self, commit, overlay, files, checks=None, probe=None):
            return TestReport(False, {"checks/test_acceptance.py::test_x": self.outcome},
                              reported=True)

    checks = "def test_x():\n    assert True\n"
    out = objective_base_outcome(Tests("fail"), "pass", "item", "planned", checks, "test_x")
    assert out.startswith("pass on the item's base") and "fail where the objective" in out
    assert objective_base_outcome(Tests("pass"), "pass", "item", "planned", checks,
                                  "test_x") == "pass"  # passes there too: still refused
    assert objective_base_outcome(Tests("fail"), "pass", "item", None, checks, "test_x") == "pass"
    assert objective_base_outcome(Tests("fail"), "fail", "item", "planned", checks,
                                  "test_x") == "fail"


# ---------------------------------------------------------------- D156: shared helpers
HELPED = '''import pytest


def make(n):
    from pkg.b import B
    return B.writes + n


def test_one():
    assert make(0) == 3


def test_two():
    assert make(1) == 4


def test_free():
    assert True
'''
HELPER_FIX = "def make(n):\n    from pkg.b import B\n    return B.count + n\n"


def test_helpers_a_test_uses_and_the_tests_using_a_helper():
    from pipeline_agents.engineering.disputes import helper_units, helpers_used, tests_using

    assert set(helper_units(HELPED)) == {"make"}
    assert helpers_used(HELPED, "test_one") == ["make"] and helpers_used(HELPED, "test_free") == []
    assert tests_using(HELPED, "make") == ["test_one", "test_two"]
    nested = HELPED.replace("def test_one():\n    assert make(0) == 3",
                            "def build():\n    return make(0)\n\n\ndef test_one():\n"
                            "    assert build() == 3")  # fmt: skip
    assert helpers_used(nested, "test_one") == ["build", "make"]


def test_a_helper_can_be_replaced_and_only_it_may_change():
    amended = replace_test(HELPED, "make", HELPER_FIX)  # a helper needs no assertion
    assert "B.count" in amended and "B.writes" not in amended
    assert validate_amendment(HELPED, amended, "make") == []
    both = amended.replace("assert make(1) == 4", "assert make(1) == 5")
    assert "text outside the disputed test changed" in validate_amendment(HELPED, both, "make")
    assert validate_amendment(HELPED, HELPED, "make") == [
        "the replacement is identical to the original helper"]


def test_a_helper_amendment_is_refused_when_a_test_using_it_passes_on_the_base():
    from pipeline_agents.engineering.disputes import amendment_outcomes

    class Base:
        def run(self, commit, overlay=None, files=None, checks=None, probe=None):
            outcomes = {"checks/test_acceptance.py::test_one": "fail",
                        "checks/test_acceptance.py::test_two": "pass" if not overlay else "pass"}
            return TestReport(False, outcomes, reported=True)

    amended = replace_test(HELPED, "make", HELPER_FIX)
    base, _ = amendment_outcomes(Base(), "c", {}, amended, "test_one", "make")
    assert base.startswith("pass") and "test_two" in base
    assert amendment_outcomes(Base(), "c", {}, amended, "test_one", "test_one")[0] == "fail"


def test_an_adjudicator_amends_the_helper_a_disputed_test_uses(tmp_path):
    checks = HELPED.replace("def test_two():\n    assert make(1) == 4\n\n\n", "").replace(
        "def test_one():", "def test_b():") + "\n\n" + HIDDEN_MARKER + "\n" + HOLDOUT
    adjudicator = Scripted([
        [("decide", {"verdict": "amend", "rationale": "make reads writes; the task says count",
                     "replacement": HELPER_FIX, "replaces": "test_free"})],
        [("decide", {"verdict": "amend", "rationale": "make reads writes; the task says count",
                     "replacement": HELPER_FIX, "replaces": "make"})]])  # fmt: skip
    out, _ = run_adapter(tmp_path, Scripted(implementer_turns()), adjudicator, FakeTests(),
                         checks=checks)  # fmt: skip
    assert isinstance(out, ChecksAmended), out
    assert out.feedback.startswith(AMENDED_PREFIX) and "a helper used by test_b" in out.feedback
    assert out.record["target"] == "make" and "B.count" in out.record["replacement"]
    assert out.record["adjudication"]["base_outcome"] == "fail"
    assert "replaces must be the disputed test or a helper it uses" in str(adjudicator.prompts[1])


# ---------------------------------------------------------------- D159: blocker reports
def test_a_blocker_report_ends_the_attempt_with_the_finding(tmp_path):
    reason = ("The task says the table's _storage is the TinyDB instance, but TinyDB.table() "
              "passes the real storage, so the guard can never see the read-only flag.")
    implementer = Scripted([
        [("report_blocker", {"reason": "too short", "evidence": "pkg/a.py:1"})],
        [("report_blocker", {"reason": reason, "evidence": "somewhere in the code"})],
        [("report_blocker", {"reason": reason, "evidence": "pkg/a.py:1 and pkg/a.py::A"})],
    ])  # fmt: skip
    out, _ = run_adapter(tmp_path, implementer, None, FakeTests())
    assert isinstance(out, RuntimeError)
    assert str(out).startswith("Implementation blocked: The task says the table's _storage")
    assert "Evidence: pkg/a.py:1" in str(out)
    replies = [m[-1]["content"] for m in implementer.prompts[1:]]
    assert "a few sentences" in replies[0] and "Cite the code" in replies[1]


def test_no_blocker_tool_without_planned_provenance(tmp_path):
    implementer = Padded([[("report_blocker", {"reason": "x" * 90, "evidence": "pkg/a.py"})]])
    out, _ = run_adapter(tmp_path, implementer, None, FakeTests(), provenance="operator")
    assert not str(out).startswith("Implementation blocked")


def test_blocker_reports_become_objective_decisions_once(tmp_path):
    from pipeline_agents.engineering.objectives import Objectives

    obj = Objectives(tmp_path / "objectives.db")
    obj.create("goal", "t")
    obj.add_item("goal", "guard", "Guard", "feature", {"objective": "o" * 80, "scope": ["a.py"],
                                                       "checks": "def test_x(): pass"})
    obj.db.execute("UPDATE items SET task_key='guard', state='submitted' WHERE key='guard'")
    store = Store(tmp_path / "state.db")
    store.create(TaskSpec("guard", "o", ("a.py",), "c", "def test_x():\n    pass\n", (), 3))
    feedback = ["Implementation failure: Implementation blocked: the plan is wrong about "
                "storage. Evidence: a.py:3 (session /x/implement-1)"]
    store.db.execute("UPDATE tasks SET feedback=? WHERE key='guard'", (json.dumps(feedback),))
    obj.sync("goal", store)
    obj.sync("goal", store)
    rows = list(obj.db.execute("SELECT item, text, rationale FROM decisions"))
    assert len(rows) == 1 and rows[0]["item"] == "guard"
    assert rows[0]["text"].startswith("finding: guard cannot be done as planned")
    assert rows[0]["rationale"] == "the plan is wrong about storage. Evidence: a.py:3"
    assert "finding: guard" in obj.brief("goal")


def test_d141_outcomes_still_count_as_failing_where_planned():
    from pipeline_agents.engineering.disputes import base_passes

    assert base_passes("pass") and base_passes("pass (test_two, which uses make)")
    assert not base_passes("pass on the item's base (a prerequisite delivered it); fail "
                           "where the objective was planned")
    assert not base_passes("fail") and not base_passes("error")


# ---------------------------------------------------------------- D160: uncompilable checks
UNCOMPILABLE = '''def test_a():
    from pkg.b import B
    assert B.count == 3


def test_b():
    assert await thing() == 1
'''


class CompileFake(FakeTests):
    """test_a fails on the base (the new feature), test_b passes there (a guard)."""

    def run(self, commit, overlay=None, files=None, checks=None, probe=None):
        self.runs.append((bool(overlay), dict(checks or {})))
        outcomes = {"checks/test_acceptance.py::test_a": "pass" if overlay else "fail",
                    "checks/test_acceptance.py::test_b": "pass"}
        return TestReport(bool(overlay), outcomes, output="", reported=True)


def test_an_amendment_that_makes_uncompilable_checks_compile_is_kept_as_a_guard(tmp_path):
    fixed = "def test_b():\n    import asyncio\n    assert asyncio.run(thing()) == 1\n"
    adjudicator = Scripted([[("decide", {"verdict": "amend", "rationale": "await outside an "
                                         "async function: the file never compiles",
                                         "replacement": fixed})]])  # fmt: skip
    out, _ = run_adapter(tmp_path, Scripted(implementer_turns()), adjudicator, CompileFake(),
                         checks=UNCOMPILABLE)  # fmt: skip
    assert isinstance(out, ChecksAmended), out
    assert out.record["adjudication"]["guard"] is True
    assert "asyncio.run(thing())" in out.record["replacement"]


def test_planned_tests_must_compile_not_only_parse():
    from pipeline_agents.engineering.planner import _parses

    assert _parses(UNCOMPILABLE, "x: the tests") == [
        "x: the tests do not compile: 'await' outside async function (line 7)"]
    assert _parses("def test_ok():\n    assert True\n", "x") == []


# ---------------------------------------------------------------- 2026-11-19: ask_manager
class Manager:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def chat(self, messages, tools, max_tokens, timeout):
        self.prompts.append(messages)
        return {"content": self.answer, "usage": {}}


def test_an_implementer_asks_its_manager_and_the_exchange_is_a_recorded_message(tmp_path,
                                                                               monkeypatch):
    import json as _json

    from pipeline_agents.strategy import store as strategy_store

    monkeypatch.setattr(strategy_store, "STRATEGY_DB", tmp_path / "strategy.db")
    manager = Manager(_json.dumps({"answer": "Count every write, including those of "
                                   "insert_multiple: one per document.", "escalate": False}))
    reason = ("The task says the table's _storage is the TinyDB instance, but TinyDB.table() "
              "passes the real storage, so the guard can never see the read-only flag.")
    implementer = Scripted([
        [("ask_manager", {"question": "Does insert_multiple count as one write or one per "
                                      "document?", "code": "pkg/a.py: A = 1"})],
        [("report_blocker", {"reason": reason, "evidence": "pkg/a.py:1"})],
    ])  # fmt: skip
    run_adapter(tmp_path, implementer, manager, FakeTests())
    reply = [m for m in implementer.prompts[1] if m.get("role") == "tool"][-1]["content"]
    assert reply.startswith("MANAGER: Count every write")
    assert "THE TASK" in manager.prompts[0][1]["content"]
    assert "Add pkg/b.py with class B" in manager.prompts[0][1]["content"]
    s = strategy_store.StrategyStore()
    m = s.rows("messages")[0]
    assert m["kind"] == "clarification" and m["from_role"] == "worker"
    assert m["status"] == "resolved" and m["root"] == "p"


def test_no_ask_manager_tool_without_a_manager(tmp_path):
    reason = ("The task says the table's _storage is the TinyDB instance, but TinyDB.table() "
              "passes the real storage, so the guard can never see the read-only flag.")
    implementer = Scripted([
        [("ask_manager", {"question": "Does insert_multiple count as one write or many?"})],
        [("report_blocker", {"reason": reason, "evidence": "pkg/a.py:1"})],
    ])  # fmt: skip
    run_adapter(tmp_path, implementer, None, FakeTests())
    reply = [m for m in implementer.prompts[1] if m.get("role") == "tool"][-1]["content"]
    assert "MANAGER:" not in reply and "ask_manager" in reply
