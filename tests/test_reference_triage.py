"""D58: a candidate's own failing tests are triaged against the reference implementation."""

from pathlib import Path

import pytest

from pipeline_agents.contracts import Context
from pipeline_agents.reference_triage import (
    failing_tests,
    note,
    outcomes,
    triage,
)
from pipeline_agents.worker_checks import DraftChecks

OUT = """test_a (test_own.T.test_a) ... FAIL
test_b (test_own.T.test_b) ... ok
test_c (test_own.T.test_c) ... ERROR
test_x (test_acceptance.E.test_x) ... ok

======================================================================
FAIL: test_a (test_own.T.test_a)
ERROR: test_c (test_own.T.test_c)
"""


def test_failing_tests_and_outcomes_parse_unittest_streams():
    assert failing_tests(OUT, {"test_own"}) == ["test_a (test_own.T.test_a)",
                                                "test_c (test_own.T.test_c)"]
    assert failing_tests(OUT, {"test_other"}) == []
    assert outcomes(OUT)["test_b (test_own.T.test_b)"] == "ok"


def test_triage_separates_wrong_expectations_from_disagreeing_code():
    own = ["test_a (test_own.T.test_a)", "test_c (test_own.T.test_c)"]
    reference = ("test_a (test_own.T.test_a) ... FAIL\ntest_c (test_own.T.test_c) ... ok\n"
                 "FAIL: test_a (test_own.T.test_a)\nAssertionError: 1 != 2\n")
    wrong, disagrees, broken = triage(own, reference)
    assert wrong == ["test_a (test_own.T.test_a)"] and broken == []
    assert disagrees == ["test_c (test_own.T.test_c)"]
    text = note(wrong, disagrees)
    assert "expected values or expected exceptions are wrong" in text
    assert "your implementation is wrong on those inputs" in text


def test_inconclusive_reference_run_says_nothing():
    own = ["test_a (test_own.T.test_a)"]
    assert triage(own, "ImportError: Failed to import test module: test_own\n") == ([], [], [])
    assert note([], []) == ""


def test_name_errors_are_inconclusive_unless_identical_to_the_candidate_run():
    own = ["test_a (test_own.T.test_a)"]
    ref = ("ERROR: test_a (test_own.T.test_a)\n------\nTraceback (most recent call last):\n"
           "NameError: name 'EXAMPLES' is not defined\n")
    assert triage(own, ref, "") == ([], [], [])  # the reference may lack what the test uses
    assert triage(own, ref, ref) == ([], [], own)  # same error against both: the test is broken
    raises = ref.replace("NameError: name 'EXAMPLES' is not defined", "ValueError: n < 2")
    assert triage(own, raises, "") == (own, [], [])  # the reference rejects the input
    assert "the tests themselves are broken" in note([], [], own)






CHECKS = """import unittest
from value import value
class Acceptance(unittest.TestCase):
    def test_default(self):
        self.assertEqual(value(), 42)
"""
CANDIDATE = {
    "value.py": "def value(x=0):\n    return 42 if x == 0 else 0\n",
    "tests/test_own.py": (
        "import unittest\nfrom value import value\n"
        "class Own(unittest.TestCase):\n"
        "    def test_wrong_expectation(self):\n        self.assertEqual(value(), 41)\n"
        "    def test_reference_agrees(self):\n        self.assertEqual(value(1), 42)\n"),
}


@pytest.mark.docker
def test_draft_checks_report_the_reference_verdict_on_own_tests(tmp_path):
    reference = {"value.py": "def value(x=0):\n    return 42\n"}
    ctx = Context("id", "return 42", ("value.py", "tests/test_own.py"), "base", {}, {},
                  acceptance_checks=CHECKS, execution={"reference": reference})
    result = DraftChecks(tmp_path, ctx).run(CANDIDATE)
    assert not result["passed"]  # the verdict is information only: the draft still fails
    output = result["output"]
    assert output.startswith("REFERENCE CHECK: your own test(s) test_wrong_expectation")
    assert ("test_reference_agrees (test_own.Own.test_reference_agrees) but your "
            "implementation fails them") in output
    assert "VERDICT: every platform acceptance test passes" in output
    assert len(list(tmp_path.glob("drafts/*/reference/triage.json"))) == 1


@pytest.mark.docker
def test_no_reference_means_no_extra_run(tmp_path):
    ctx = Context("id", "return 42", ("value.py", "tests/test_own.py"), "base", {}, {},
                  acceptance_checks=CHECKS)
    result = DraftChecks(tmp_path, ctx).run(CANDIDATE)
    assert "REFERENCE CHECK" not in result["output"]
    assert not list(tmp_path.glob("drafts/*/reference"))




RECORDED = Path(__file__).parent / "fixtures" / "d58-cycle26-t1"
OWN_TEST = """import unittest
from numkit.rank_ranks import average_ranks
class OwnRanks(unittest.TestCase):
    def test_ties_share_the_mean_rank(self):
        self.assertEqual(average_ranks([1, 1, 2]), {pair})
    def test_order_is_preserved(self):
        self.assertEqual(average_ranks([2, 1]), [2.0, 1.0])
"""




