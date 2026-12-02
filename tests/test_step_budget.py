"""D57: submit-with-files is checked, exploration has its own allowance, repeats are named.

The sandbox here is a deterministic fixture (no container, no model): it passes a workspace
whose value.py returns 42 and fails it with unittest-shaped output otherwise."""

import json

import pytest

from pipeline_agents.contracts import CheckResult, Context
from pipeline_agents.worker_checks import (
    REPEAT_THRESHOLD,
    CandidateSession,
    DraftChecks,
    StepBudget,
    SubmissionFailedChecks,
    draft_ledger,
    failure_signature,
    salvageable_draft,
)

CHECKS = "import unittest\nfrom value import value\n"
GOOD = {"value.py": "def value():\n    return 42\n"}
BAD = {"value.py": "def value():\n    return 41\n"}
FAIL_OUT = ("test_value (test_acceptance.Tests.test_value) ... FAIL\n\n"
            "FAIL: test_value (test_acceptance.Tests.test_value)\n"
            "Traceback (most recent call last):\nAssertionError: 41 != 42\n")


class FixtureSandbox:
    def __init__(self):
        self.runs = 0

    def check(self, workspace, checks):
        self.runs += 1
        source = (workspace / "value.py").read_text() if (workspace / "value.py").exists() else ""
        if "return 42" in source:
            return CheckResult(True, "test_value (test_acceptance.Tests.test_value) ... ok\n", 0.1)
        return CheckResult(False, FAIL_OUT, 0.1)


def _checks(tmp_path):
    context = Context("id", "return 42", ("value.py",), "base", {}, {}, acceptance_checks=CHECKS)
    sandbox = FixtureSandbox()
    return DraftChecks(tmp_path, context, sandbox=sandbox), sandbox


def test_submission_with_files_is_checked_and_submitted_only_if_it_passes(tmp_path):
    checks, sandbox = _checks(tmp_path)
    with pytest.raises(SubmissionFailedChecks) as failed:
        checks.submit(BAD)
    assert not failed.value.result["passed"] and sandbox.runs == 1
    assert checks.verified is None  # nothing was submitted or verified
    files, result = checks.submit(GOOD)
    assert files == GOOD and result["passed"] and sandbox.runs == 2
    # the checked submission is an ordinary ledgered draft: salvage still sees it
    assert [e["passed"] for e in draft_ledger(tmp_path)] == [False, True]
    assert salvageable_draft(tmp_path) == GOOD


def test_empty_or_identical_submission_uses_the_verified_draft_without_rerunning(tmp_path):
    checks, sandbox = _checks(tmp_path)
    with pytest.raises(PermissionError, match="must pass"):
        checks.submit({})
    assert sandbox.runs == 0
    checks.run(GOOD)
    assert checks.submit({}) == (GOOD, None)
    assert checks.submit(dict(GOOD)) == (GOOD, None)
    assert sandbox.runs == 1


def test_out_of_scope_submission_is_rejected_unexecuted(tmp_path):
    checks, sandbox = _checks(tmp_path)
    with pytest.raises(PermissionError):
        checks.submit({"elsewhere.py": "x = 1\n"})
    assert sandbox.runs == 0


def test_exploration_allowance_extends_the_cap_once_per_probe_and_is_bounded():
    budget = StepBudget(base=6, allowance=3)
    assert [budget.record("probe") for _ in range(4)] == [1, 1, 1, 0]
    assert budget.cap == 9 and budget.explored == 3
    assert budget.record("draft") == 0 and budget.record("answer") == 0
    assert budget.cap == 9  # never more than base + allowance
    with pytest.raises(ValueError):
        budget.record("anything")


def test_footer_states_calls_left_and_time_used():
    now = [100.0]
    budget = StepBudget(base=6, allowance=2, time_limit=1500, clock=lambda: now[0])
    budget.record("probe")  # cap 7, 1 step
    now[0] = 160.0
    assert budget.footer() == ("[budget: 6 tool calls left, of which up to 1 may be run_checks "
                               "without files; 60 of 1500 s used]")
    for _ in range(5):
        budget.record("draft")
    assert "1 tool call left" in budget.footer()
    assert "send complete files now" in budget.footer()
    managers = StepBudget(base=14, allowance=0)
    assert managers.footer() == "[budget: 14 tool calls left]"


def test_session_accounts_drafts_probes_and_rejections(tmp_path):
    checks, _ = _checks(tmp_path)
    log = tmp_path / "budget.jsonl"
    session = CandidateSession(checks, StepBudget(base=6, allowance=3), log)
    text, extend = session.run_checks({}, "import unittest\n")
    assert extend == 1 and text.endswith("]") and "[budget: 6 tool calls left" in text
    text, extend, files = session.submit({})
    assert files is None and extend == 0 and text.startswith(CandidateSession.NOTHING_VERIFIED)
    text, _, files = session.submit({})
    assert files is None and "repeated rejected submission" in text
    text, extend, files = session.submit(BAD)
    assert files is None and text.startswith("Not submitted: the checks")
    assert json.loads(text.split("\n", 1)[1].rsplit("\n", 1)[0])["passed"] is False
    text, extend, files = session.submit(GOOD)
    assert files == GOOD and text.startswith("Candidate submitted.")
    kinds = [json.loads(x)["kind"] for x in log.read_text().splitlines()]
    assert kinds == ["probe", "rejected", "rejected", "draft", "submitted"]


def test_session_without_budget_keeps_plain_observations(tmp_path):
    checks, _ = _checks(tmp_path)
    text, extend = CandidateSession(checks).run_checks(GOOD)
    assert extend == 0 and json.loads(text)["passed"] is True


def test_repeated_identical_failure_is_named_once_the_threshold_is_reached(tmp_path):
    checks, _ = _checks(tmp_path)
    outputs = [checks.run({"value.py": f"def value():\n    return {41 - i}\n"})["output"]
               for i in range(REPEAT_THRESHOLD)]
    assert not any("REPEATED FAILURE" in o for o in outputs[:-1])
    assert outputs[-1].startswith("REPEATED FAILURE: your last 3 drafts")
    assert "AssertionError: 41 != 42" in outputs[-1]
    checks.run(GOOD)  # a pass resets the streak
    assert "REPEATED" not in checks.run(BAD)["output"]
    assert "REPEATED" not in checks.run({}, "import unittest\n")["output"]  # probes never count


def test_failure_signature_distinguishes_tests_and_errors():
    other = FAIL_OUT.replace("41 != 42", "40 != 42")
    assert failure_signature(FAIL_OUT) == failure_signature(FAIL_OUT)
    assert failure_signature(FAIL_OUT) != failure_signature(other)
    assert failure_signature("")[0] == frozenset()


def test_out_of_scope_errors_name_the_writable_paths(tmp_path):
    checks, _ = _checks(tmp_path)
    session = CandidateSession(checks, StepBudget())
    text, _, files = session.submit({"tests/test_guess.py": "x = 1\n"})
    assert files is None and "This task may write only: value.py" in text
    text, _ = session.run_checks({"tests/test_guess.py": "x = 1\n"})
    assert "This task may write only: value.py" in json.loads(text.rsplit("\n", 1)[0])["error"]


def test_timed_sessions_state_how_many_calls_fit_at_their_pace():
    now = [0.0]
    budget = StepBudget(base=14, allowance=0, time_limit=1500, clock=lambda: now[0])
    for _ in range(3):  # three retrieval turns of 200 s each, no draft yet
        now[0] += 200
        budget.record("probe")
    text = budget.footer()
    assert "11 tool calls left" in text and "about 4 more calls fit" in text
    assert "send complete files now" in text  # 600 s >= 40% of 1500 s without a draft
    budget.record("draft")
    assert "send complete files now" not in budget.footer()  # drafted, about 6 calls still fit
    now[0] = 1300
    assert "about 0 more calls fit" in budget.footer()
    assert "send complete files now" in budget.footer()


def test_d60_a_resent_test_keeps_the_module_sent_earlier(tmp_path):
    checks, sandbox = _checks(tmp_path)
    test = {"tests/test_value.py": "import unittest\n"}
    checks.context = Context("id", "return 42", ("value.py", "tests/test_value.py"), "base", {},
                             {}, acceptance_checks=CHECKS)  # fmt: skip
    first = checks.run({**BAD, **test})
    assert not first["passed"] and "files_checked" not in first
    second = checks.run(GOOD)  # only the fixed module: the test file is kept
    assert second["passed"]
    assert second["files_checked"] == {"sent_in_this_call": ["value.py"],
                                       "kept_from_earlier_calls": ["tests/test_value.py"]}
    assert checks.verified == {**GOOD, **test}  # what passed is what would be submitted
    assert salvageable_draft(tmp_path) == {**GOOD, **test}
    assert checks.submit({"tests/test_value.py": "import unittest\n"}) == ({**GOOD, **test}, None)
    assert sandbox.runs == 2  # identical merged files: no rerun
    ledger = draft_ledger(tmp_path)  # the live measurement of D60 reads these fields
    assert [(e["sent"], e["kept"]) for e in ledger[:2]] == [
        (["tests/test_value.py", "value.py"], []), (["value.py"], ["tests/test_value.py"])]


def test_d60_probes_run_against_the_working_set(tmp_path):
    checks, _ = _checks(tmp_path)
    assert not checks.run({}, "import unittest\n")["passed"]  # nothing sent yet: the base
    checks.run(GOOD)
    probe = checks.run({}, "import unittest\n")
    assert probe["passed"] and probe["files_checked"]["kept_from_earlier_calls"] == ["value.py"]


def test_d60_reviewers_keep_stateless_checks(tmp_path):
    from pipeline_agents.contracts import Candidate

    context = Context("id", "return 42", ("value.py",), "base", {}, {}, acceptance_checks=CHECKS)
    checks = DraftChecks(tmp_path, context, Candidate(dict(GOOD), "d", "s"),
                         sandbox=FixtureSandbox())  # fmt: skip
    assert checks.run({})["passed"] and checks.working == {}
    with pytest.raises(PermissionError):
        checks.run(BAD)


def test_d62_a_reviewer_resending_the_candidate_unchanged_runs_against_it(tmp_path):
    """54 of 66 refused reviewer calls (98 recorded reviews) resent the candidate's files
    unchanged; such a call now runs its counterexamples against the candidate. A changed
    file is still refused: reviewers never modify a candidate."""
    from pipeline_agents.contracts import Candidate

    context = Context("id", "return 42", ("value.py",), "base", {}, {}, acceptance_checks=CHECKS)
    sandbox = FixtureSandbox()
    review = DraftChecks(tmp_path, context, Candidate(dict(GOOD), "d", "s"), sandbox=sandbox)
    out = review.run(dict(GOOD), "import unittest\n")
    assert out["passed"] and "already in place" in out["note"] and sandbox.runs == 1
    assert draft_ledger(tmp_path)[-1]["sent"] == []  # nothing of the reviewer's was applied
    with pytest.raises(PermissionError, match="cannot modify"):
        review.run(dict(BAD), "import unittest\n")
    with pytest.raises(PermissionError, match="cannot modify"):
        review.run({**GOOD, "extra.py": "x = 1\n"}, "")  # a new file is a modification too
    assert sandbox.runs == 1
    plain = review.run({}, "import unittest\n")
    assert plain["passed"] and "note" not in plain
