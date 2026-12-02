"""D107: planned tests whose premises about existing code are wrong, found before any
implementation (executed on the base tree), and adjudicated at plan time."""

import json

import pytest
from test_engineering_session import Scripted, _engineering_image

from pipeline_agents.engineering.planner import Goal, PlanSession, adjudicate_premises
from pipeline_agents.engineering.premises import (
    base_premises,
    check_item,
    neutral_premises,
    neutralize,
    new_symbols,
)
from pipeline_agents.engineering.testrun import Profile, TestReport, TestService
from pipeline_agents.engineering.workspace import Workspace
from pipeline_agents.repository import create_repository, git

# A miniature of TinyDB's existing behaviour: storages are classes, an empty query is
# refused, documents come back newest first.
KV = '''class MemoryStorage:
    def __init__(self):
        self.data = []


class DB:
    def __init__(self, storage=MemoryStorage):
        self._storage = storage()
        self.docs = self._storage.data

    def insert(self, doc):
        self.docs.append(doc)
        return len(self.docs)

    def search(self, cond):
        if cond is None:
            raise RuntimeError("Empty query was evaluated")
        return [d for d in self.docs if cond(d)]

    def all(self):
        return list(reversed(self.docs))
'''
TESTS = '''import pytest
from kv.db import DB, MemoryStorage


def test_batch_reads_see_pending_writes():
    db = DB()
    with db.batch():
        db.insert({"v": 1})
        assert db.search(lambda d: True) == [{"v": 1}]


def test_empty_query_inside_batch():
    db = DB()
    with db.batch():
        db.insert({"v": 1})
        assert db.search(None) == [{"v": 1}]


def test_order_after_batch():
    db = DB()
    with db.batch():
        db.insert(1)
        db.insert(2)
    assert db.all() == [1, 2]


def test_failing_storage_instance():
    db = DB(storage=MemoryStorage())
    with db.batch():
        db.insert(1)
    assert db.all() == [1]


def test_rollback_discards_writes():
    db = DB()
    with pytest.raises(KeyError):
        with db.batch():
            db.insert(1)
            raise KeyError("abort")
    assert db.all() == []


def test_batch_object_is_returned():
    from kv.batch import Batch
    db = DB()
    with db.batch() as b:
        assert isinstance(b, Batch)
'''
ITEM = {"key": "batch", "title": "batched writes", "kind": "feature",
        "objective": "Add DB.batch(): a context manager that writes once at exit and discards "
                     "every write when the block raises.",
        "scope": ["kv/db.py", "kv/batch.py", "tests/test_batch.py"],
        "provides": ["kv/batch.py::Batch(db)", "kv/db.py::DB.batch(self)"],
        "uses": [], "tests": TESTS, "holdout": "", "tier": "worker",
        "depends_on": [], "claims": []}  # fmt: skip
FILES = {"kv/__init__.py": "", "kv/db.py": KV, "tests/test_db.py": "def test_x():\n    pass\n"}
GOAL = Goal("kv-batch", "Batched writes", "Writes inside db.batch() are atomic.")


def test_new_symbols_and_neutralization_keep_only_statements_about_existing_code():
    names, modules = new_symbols(ITEM, FILES)
    assert names == {"Batch", "batch"} and modules == {"kv.batch"}
    source, kept = neutralize(TESTS, names, modules)
    assert set(kept) == {"test_batch_reads_see_pending_writes", "test_empty_query_inside_batch",
                         "test_order_after_batch", "test_failing_storage_instance",
                         "test_rollback_discards_writes"}  # fmt: skip
    assert "pipeline_null_context()" in source and ".batch()" not in source
    assert "def _pipeline_not_neutralizable_test_batch_object_is_returned" in source
    compile(source, "neutral.py", "exec")


def _report(outcomes, causes):
    return TestReport(False, outcomes, reported=True, causes=causes)


def test_causes_separate_a_missing_feature_from_a_wrong_premise():
    names, modules = new_symbols(ITEM, FILES)
    plain = _report(
        {"checks/t.py::test_a": "fail", "checks/t.py::test_b": "fail",
         "checks/t.py::test_c": "fail", "checks/t.py::test_d": "error"},
        {"checks/t.py::test_a": {"message": "AttributeError: 'DB' object has no attribute "
                                            "'batch'", "path": "checks/t.py", "line": 3},
         "checks/t.py::test_b": {"message": "TypeError: 'MemoryStorage' object is not callable",
                                 "path": "kv/db.py", "line": 8},
         "checks/t.py::test_c": {"message": "assert [2, 1] == [1, 2]", "path": "checks/t.py",
                                 "line": 9},
         "checks/t.py::test_d": {"message": "ModuleNotFoundError: No module named 'hypothesis'",
                                 "path": "checks/t.py", "line": 1}})  # fmt: skip
    found = {p.test: p.kind for p in base_premises(plain, FILES, names, modules)}
    assert found == {"test_b": "existing-code-raises", "test_d": "missing-dependency"}
    neutral = _report({"checks/n.py::test_c": "fail", "checks/n.py::test_e": "fail"},
                      {"checks/n.py::test_c": {"message": "assert [2, 1] == [1, 2]",
                                               "path": "checks/n.py", "line": 9},
                       "checks/n.py::test_e": {"message": "assert [1] == []",
                                               "path": "checks/n.py", "line": 4}})
    found = {p.test: p.kind for p in neutral_premises(neutral, FILES, ["test_c", "test_e"])}
    assert found == {"test_c": "neutral-order"}  # a feature-dependent assertion is not one
    indirect = _report({"checks/n.py::test_h": "fail"}, {"checks/n.py::test_h": {
        "message": "AttributeError: 'Table' object has no attribute 'batch'",
        "path": "kv/db.py", "line": 30}})  # reached through a helper: the feature is missing
    assert neutral_premises(indirect, FILES, ["test_h"], {"batch"}) == []
    assert [p.kind for p in neutral_premises(indirect, FILES, ["test_h"], {"other"})] == [
        "neutral-raises"]


@pytest.fixture
def kv(tmp_path):
    image = _engineering_image()
    if image is None:
        pytest.skip("the engineering sandbox image is not built on this host")
    repo = create_repository(tmp_path / "kv", {**FILES, "tests/test_db.py":
                                               "from kv.db import DB\n\n\ndef test_insert():\n"
                                               "    assert DB().insert(1) == 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")
    return repo, base, TestService(repo, Profile(style="pytest", image=image, timeout=120),
                                   tmp_path / "tests")  # fmt: skip


@pytest.mark.docker
def test_the_three_historical_kinds_of_wrong_premise_are_found_on_the_base(kv):
    """An empty query, an order the code does not produce and a storage instance where a
    class is taken: found in the sandbox, while the correct tests (one depends on the
    feature's rollback) raise nothing."""
    repo, base, tests = kv
    files = Workspace.from_repo(repo, base, scope=()).files
    premises, record = check_item(tests, base, ITEM, files)
    found = {p.test: p.kind for p in premises}
    assert found == {"test_empty_query_inside_batch": "neutral-raises",
                     "test_order_after_batch": "neutral-order",
                     "test_failing_storage_instance": "neutral-raises"}, record
    empty = next(p for p in premises if p.test == "test_empty_query_inside_batch")
    assert "RuntimeError: Empty query was evaluated" in empty.evidence
    assert "kv/db.py" in empty.evidence
    missing = {**ITEM, "tests": "import nonexistent_pkg_xyz\n\n\ndef test_x():\n"
                                "    assert nonexistent_pkg_xyz.DB().batch()\n"}
    premises, _ = check_item(tests, base, missing, files)
    assert [p.kind for p in premises] == ["missing-dependency"]


class _Tests:
    """Sandbox stand-in: plain runs fail with the feature missing; the neutralized run
    reports one wrong premise unless the test was corrected."""

    def __init__(self):
        self.runs = []

    def run(self, commit, overlay, files, checks=None, probe=None):
        (name, source), = checks.items()
        self.runs.append(name)
        if name == "test_plan_premise.py":
            bad = "db.search(None)" in source
            return _report({"checks/test_plan_premise.py::test_empty_query_inside_batch":
                            "fail" if bad else "pass"},
                           {"checks/test_plan_premise.py::test_empty_query_inside_batch": {
                               "message": "RuntimeError: Empty query was evaluated",
                               "path": "kv/db.py", "line": 18}} if bad else {})  # fmt: skip
        ids = [f"checks/{name}::{t}" for t in ("test_empty_query_inside_batch",)]
        return _report({i: "fail" for i in ids},
                       {i: {"message": "AttributeError: 'DB' object has no attribute 'batch'",
                            "path": f"checks/{name}", "line": 3} for i in ids})


ONE = {**ITEM, "tests": ("from kv.db import DB\n\n\ndef test_empty_query_inside_batch():\n"
                         "    db = DB()\n    with db.batch():\n        db.insert({'v': 1})\n"
                         "        assert db.search(None) == [{'v': 1}]\n")}


def test_the_planner_sees_premise_evidence_once_then_kept_tests_reach_adjudication(tmp_path):
    ws = Workspace(dict(FILES), base_commit="c0", scope=())
    client = Scripted([[("add_item", ONE)], [("submit_plan", {"summary": "s"})],
                       [("submit_plan", {"summary": "kept: the task changes it"})]])
    session = PlanSession(ws, client, tmp_path / "plan", GOAL, _Tests(), commit="c0")
    result = session.run()
    assert result["status"] == "submitted"
    shown = json.dumps(client.prompts[2])
    assert "Empty query was evaluated" in shown and "adjudicated independently" in shown
    [premise] = result["plan"]["premises"]
    assert premise["kind"] == "neutral-raises" and premise["item"] == "batch"
    amended = ONE["tests"].replace("db.search(None)", "db.search(lambda d: True)")
    replacement = "def test_empty_query_inside_batch" + amended.split(
        "def test_empty_query_inside_batch")[1]
    judge = Scripted([[("decide", {"verdict": "amend", "rationale": "an empty query is refused "
                                   "by existing code", "replacement": replacement})]])
    plan = adjudicate_premises(result["plan"], GOAL, lambda: ws, judge, _Tests(), "c0",
                               tmp_path / "adj", log_fn=lambda _: None)  # fmt: skip
    [record] = plan["adjudications"]
    assert record["verdict"] == "amend", record
    assert "db.search(lambda d: True)" in plan["items"][0]["tests"]
    assert "db.search(None)" in result["plan"]["items"][0]["tests"]  # the record is untouched
    assert any("amend by an independent adjudicator" in line for line in plan["report"])
    again = adjudicate_premises(result["plan"], GOAL, lambda: ws, Scripted([]), _Tests(), "c0",
                                tmp_path / "adj", log_fn=lambda _: None)  # fmt: skip
    assert again == plan  # resumed from its record, no second session
    # an amendment that keeps the wrong premise is refused, and the test stands
    judge = Scripted([[("decide", {"verdict": "amend", "rationale": "r", "replacement":
                                   replacement.replace("lambda d: True", "None") + "\n"})]])
    plan = adjudicate_premises(result["plan"], GOAL, lambda: ws, judge, _Tests(), "c0",
                               tmp_path / "adj2", log_fn=lambda _: None)  # fmt: skip
    assert plan["adjudications"][0]["verdict"] == "amend_refused"
    assert "db.search(None)" in plan["items"][0]["tests"]
    # an adjudication that ends without a decision leaves the test as it was
    plan = adjudicate_premises(result["plan"], GOAL, lambda: ws, Scripted(["..."] * 20),
                               _Tests(), "c0", tmp_path / "adj3", log_fn=lambda _: None)
    assert plan["adjudications"][0]["verdict"] == "none"
    assert "db.search(None)" in plan["items"][0]["tests"]


class _OracleTests:
    """The inherited work passes the goal tests (or not) and fails one planned test."""

    def __init__(self, goal_passes=True):
        self.goal_passes, self.runs = goal_passes, []

    def run(self, commit, overlay, files, checks=None, probe=None):
        (name, _), = checks.items()
        self.runs.append((name, bool(overlay)))
        if name == "test_goal.py":
            o = "pass" if self.goal_passes else "fail"
            return _report({"checks/test_goal.py::test_g": o}, {})
        return _report({"checks/test_plan_item.py::test_flush": "fail",
                        "checks/test_plan_item.py::test_ok": "pass"},
                       {"checks/test_plan_item.py::test_flush": {
                           "message": "assert 0 == (0 + 1)", "path": "checks/x", "line": 9}})


def test_a_planned_test_the_verified_inherited_work_fails_is_an_adjudication_candidate():
    from pipeline_agents.engineering.premises import oracle_premises

    oracle = {"files": {"kv/batch.py": "class Batch: ...\n"}, "checks": "def test_g(): ..."}
    tests, cache = _OracleTests(), {}
    [p] = oracle_premises(tests, "c0", ITEM, oracle, cache)
    assert p.test == "test_flush" and p.kind == "fails-on-verified-draft"
    assert "passes every visible operator goal test" in p.evidence
    oracle_premises(tests, "c0", ITEM, oracle, cache)
    assert [r for r in tests.runs if r[0] == "test_goal.py"] == [("test_goal.py", True)]  # once
    assert oracle_premises(_OracleTests(False), "c0", ITEM, oracle) == []  # not verified work
    assert oracle_premises(tests, "c0", ITEM, None) == []

    class Injected(_OracleTests):
        def run(self, commit, overlay, files, checks=None, probe=None):
            r = super().run(commit, overlay, files, checks, probe)
            if "test_plan_item.py" in checks:
                r.causes["checks/test_plan_item.py::test_flush"] = {
                    "message": "OSError: disk full", "path": "checks/test_plan_item.py",
                    "line": 12}
            return r

    # the test's own injected fault escaped the inherited work: remaining failure handling
    injected_item = {**ITEM, "tests": "class Failing:\n    def write(self, d):\n        "
                     "raise OSError('disk full')\n\n\ndef test_flush():\n    pass\n"}
    for line, expected in ((3, []), (7, ["test_flush"])):
        class At(Injected):
            def run(self, commit, overlay, files, checks=None, probe=None, at=line):
                r = super().run(commit, overlay, files, checks, probe)
                if "test_plan_item.py" in checks:
                    r.causes["checks/test_plan_item.py::test_flush"]["line"] = at
                return r
        found = oracle_premises(At(), "c0", injected_item, oracle)
        assert [p.test for p in found] == expected, line  # helper: skip; test body: signal


def test_a_planned_test_that_flips_on_the_unchanged_tree_is_a_plan_problem(tmp_path):
    class Flaky(_Tests):
        def run(self, commit, overlay, files, checks=None, probe=None):
            (name, _), = checks.items()
            self.runs.append(name)
            if name == "test_plan_item.py":
                n = sum(1 for r in self.runs if r == name)
                return _report({"checks/test_plan_item.py::test_empty_query_inside_batch":
                                "fail" if n % 2 else "pass"}, {})
            return _report({}, {})

    found, _ = check_item(Flaky(), "c0", ONE, FILES)
    assert [(p.test, p.kind) for p in found] == [("test_empty_query_inside_batch",
                                                  "flaky-on-base")]
    ws = Workspace(dict(FILES), base_commit="c0", scope=())
    session = PlanSession(ws, Scripted([]), tmp_path / "plan", GOAL, Flaky(), commit="c0")
    session.state["items"]["batch"] = ONE
    problems, _ = session.validate()
    assert any("cannot decide anything" in p for p in problems), problems


def test_an_amendment_is_checked_against_verified_inherited_work(tmp_path):
    ws = Workspace(dict(FILES), base_commit="c0", scope=())
    plan = {"items": [ONE], "report": [], "premises": [
        {"item": "batch", "test": "test_empty_query_inside_batch", "kind": "neutral-raises",
         "evidence": "e", "signature": "s"}]}
    amended = ONE["tests"].replace("db.search(None)", "db.search(lambda d: True)")
    replacement = "def test_empty_query_inside_batch" + amended.split(
        "def test_empty_query_inside_batch")[1]
    judge = Scripted([[("decide", {"verdict": "amend", "rationale": "r",
                                   "replacement": replacement})]])

    class WithOracle(_Tests):
        def run(self, commit, overlay, files, checks=None, probe=None):
            if overlay:  # the inherited work still fails the amended test
                return _report({"checks/test_plan_item.py::test_empty_query_inside_batch":
                                "fail"}, {})
            return super().run(commit, overlay, files, checks, probe)

    out = adjudicate_premises(plan, GOAL, lambda: ws, judge, WithOracle(), "c0", tmp_path / "a",
                              log_fn=lambda _: None, oracle={"files": {"kv/b.py": "x = 1\n"},
                                                             "checks": "def test_g(): ..."})
    assert out["adjudications"][0]["on_verified_work"] == "fail"
    assert "STILL FAILS on the inherited work" in out["report"][-1]


def test_executed_premise_checks_count_as_the_plan_reviewers_evidence(tmp_path):
    """D105 forced one reviewer run on the base before approving planned tests; the
    platform's premise checks (D107) execute every planned test there, so a plan that carries
    them can be approved without another run; one without them still cannot."""
    from pipeline_agents.engineering.planner import PlanReviewSession

    ws = Workspace(dict(FILES), base_commit="c0", scope=())
    approve = [("submit_plan_review", {"approved": True})]
    checked = {"summary": "s", "items": [ONE], "report": [], "premises": []}
    result = PlanReviewSession(ws, Scripted([approve]), tmp_path / "a", GOAL, checked,
                               tests=_Tests(), commit="c0").run()
    assert result["status"] == "submitted" and result["review"]["approved"]
    unchecked = {k: v for k, v in checked.items() if k != "premises"}
    session = PlanReviewSession(ws, Scripted([]), tmp_path / "b", GOAL, unchecked,
                                tests=_Tests(), commit="c0")  # fmt: skip
    assert session._submit(True).error  # D105 still applies without premise checks


def test_plan_review_findings_need_a_basis_and_optional_ones_never_reject(tmp_path):
    """D111: a reviewer cannot add requirements the goal does not have and reject the plan
    for lacking them; requirements quote the goal, optional findings become advice."""
    from pipeline_agents.engineering.planner import PlanReviewSession, _finding_text

    ws = Workspace(dict(FILES), base_commit="c0", scope=())
    plan = {"summary": "s", "items": [ONE], "report": [], "premises": []}
    session = PlanReviewSession(ws, Scripted([]), tmp_path / "r", GOAL, plan, tests=_Tests(),
                                commit="c0")  # fmt: skip
    optional = {"item": "batch", "problem": "close() inside a block is unspecified",
                "change": "make it raise", "basis": "optional"}
    assert session._submit(False, [optional]).error  # optional alone does not reject
    ok = session._submit(True, [optional])
    assert not ok.error and ok.finish["advice"][0]["problem"].startswith("close()")
    invented = {**optional, "basis": "operator", "quote": "close must raise inside a batch"}
    assert "not in the goal" in session._submit(False, [invented]).text
    quoted = {**optional, "basis": "operator", "quote": "Writes inside db.batch() are atomic"}
    assert not session._submit(False, [quoted]).error
    derived = {**quoted, "basis": "correctness"}
    assert "scenario" in session._submit(False, [derived]).text
    derived["scenario"] = "the storage write raises after half of the tables were replaced"
    assert not session._submit(False, [derived, optional]).error
    assert session._submit(False, [{**optional, "basis": "test", "test": "test_nope"}]).error
    assert not session._submit(False, [{**optional, "basis": "test",
                                        "test": "test_empty_query_inside_batch"}]).error
    assert session._submit(True, [quoted]).error  # a requirement cannot go with an approval
    assert _finding_text(optional).startswith("OPTIONAL (advice")
    assert _finding_text(derived).startswith("REQUIRED (correctness: the goal says")


def test_an_items_tests_may_not_rely_on_what_only_a_later_item_provides():
    """D112: the live replan-5 defect: the first item's tests call db.batch(), which the
    second item provides, and the second depends on the first."""
    from pipeline_agents.engineering.planner import repair_dependencies, test_dependency_problems

    core = {**ITEM, "key": "core", "scope": ["kv/batch.py", "tests/test_batch.py"],
            "provides": ["kv/batch.py::Batch(db)"], "depends_on": [],
            "tests": ("from kv.db import DB\n\n\ndef test_x():\n    with DB().batch():\n"
                      "        pass\n")}
    api = {**ITEM, "key": "api", "scope": ["kv/db.py"], "provides": ["kv/db.py::DB.batch(self)"],
           "depends_on": ["core"], "tests": "def test_y():\n    pass\n"}
    [problem] = test_dependency_problems({"core": core, "api": api}, FILES)
    assert problem.startswith("core: its planned tests use batch, which api provides, and api "
                              "depends on core")
    # without the reverse edge it is a missing dependency, which salvage repairs (D103)
    items = {"core": core, "api": {**api, "depends_on": []}}
    problems = test_dependency_problems(items, FILES)
    assert problems == ["core uses batch, which api provides, but does not depend on api"]
    assert repair_dependencies(items, problems) == ["core now depends on api"]
    # names that already exist in the repository are not new
    old = {**core, "tests": "from kv.db import DB\n\n\ndef test_z():\n    DB().insert(1)\n"}
    assert test_dependency_problems({"core": old, "api": api}, FILES) == []


def test_a_fault_the_test_injects_firing_before_the_feature_is_a_premise_failure():
    """A failing storage raising on the test's own setup write (live 2026-11-15); a helper
    whose call fails because a new parameter is missing is not one."""
    source = ("class Failing:\n    def write(self, d):\n        raise OSError('disk')\n\n\n"
              "def md(text):\n    return make(lines=True)(text)\n\n\n"
              "def test_a():\n    pass\n\n\ndef test_b():\n    pass\n")
    names, modules = new_symbols(ITEM, FILES)
    report = _report({"checks/t.py::test_a": "fail", "checks/t.py::test_b": "fail"},
                     {"checks/t.py::test_a": {"message": "OSError: disk",
                                              "path": "checks/t.py", "line": 3},
                      "checks/t.py::test_b": {"message": "TypeError: make() got an unexpected "
                                              "keyword argument 'lines'",
                                              "path": "checks/t.py", "line": 7}})
    found = {p.test: p.kind for p in base_premises(report, FILES, names, modules, source)}
    assert found == {"test_a": "fault-before-feature"}


def test_transparent_evidence_shows_what_the_existing_code_does_after_the_block():
    """D138: the block's assertions are left out, the new API is a no-op; a failing
    assertion after the block is returned as evidence; rollback blocks are left alone."""
    from pipeline_agents.engineering.premises import transparent_evidence
    from pipeline_agents.engineering.testrun import TestReport

    checks = (
        "import pytest\nfrom pkg.tx import Tx\n\n\n"
        "def test_commit():\n    seen = []\n    with Tx(seen):\n        seen.append(1)\n"
        "        assert seen == []\n    assert len(seen) == 3\n\n\n"
        "def test_rollback():\n    seen = []\n    with pytest.raises(KeyError):\n"
        "        with Tx(seen):\n            raise KeyError('x')\n    assert seen == []\n")
    item = {"provides": ["pkg/tx.py::Tx(seen)"], "scope": ["pkg/tx.py"]}
    files = {"pkg/__init__.py": ""}
    ran = []

    class Tests:
        def run(self, commit, overlay, files_, checks=None, probe=None):
            source = checks["test_transparent.py"]
            ran.append(source)
            return TestReport(False, {"checks/test_transparent.py::test_commit": "fail"},
                              reported=True, causes={"checks/test_transparent.py::test_commit":
                                                     {"message": "assert 1 == 3"}})

    evidence = transparent_evidence(Tests(), "c", checks, "test_commit", item, files)
    assert "assert 1 == 3" in evidence and "Platform evidence (D138)" in evidence
    source = ran[0]
    assert "assert seen == []" not in source.split("def test_commit")[1].split("def ")[0]
    assert "assert len(seen) == 3" in source and "def _pipeline_skip_test_rollback" in source
    # a test whose new-API block is expected to raise gives no evidence
    assert transparent_evidence(Tests(), "c", checks, "test_rollback", item, files) == ""


class _GuardTests:
    """Sandbox stand-in for D146: a test building the DB with a storage *instance* raises in
    existing code; one using ``batch`` fails for the missing feature; others pass."""

    def run(self, commit, overlay, files, checks=None, probe=None):
        import re as _re

        (name, source), = checks.items()
        outcomes, causes = {}, {}
        parts = _re.split(r"^(?=def test_)", source, flags=_re.M)
        for part in parts:
            m = _re.match(r"def (test_\w+)\(", part)
            if not m:
                continue
            tid = f"checks/{name}::{m.group(1)}"
            if "MemoryStorage()" in part:
                outcomes[tid] = "fail"
                causes[tid] = {"message": "TypeError: 'MemoryStorage' object is not callable",
                               "path": "kv/db.py", "line": 9}
            elif "batch" in part:
                outcomes[tid] = "fail"
                causes[tid] = {"message": "AttributeError: 'DB' object has no attribute "
                               "'batch'", "path": f"checks/{name}", "line": 3}
            else:
                outcomes[tid] = "pass"
        return _report(outcomes, causes)


GUARDED = {**ITEM, "tests": (
    "from kv.db import DB, MemoryStorage\n\n\n"
    "def test_one_write():\n    db = DB(storage=MemoryStorage())\n    assert db\n\n\n"
    "def test_two_writes():\n    db = DB(storage=MemoryStorage())\n    assert db.docs == []\n\n\n"
    "def test_batch_exists():\n    db = DB()\n    assert db.batch()\n")}


def test_plan_time_amendments_that_pass_on_the_base_are_kept_as_guards(tmp_path, monkeypatch):
    """D146 (TinyDB replan 2): the corrected form of a test that misused an existing API
    passes on the base; it is kept as a guard (the item still tests new behaviour) instead
    of leaving the never-passable original; a second test failing exactly the same way is
    adjudicated without using the round's budget."""
    from pipeline_agents.engineering import planner

    monkeypatch.setattr(planner, "MAX_PLAN_ADJUDICATIONS", 1)
    ws = Workspace(dict(FILES), base_commit="c0", scope=())
    evidence = ("fails on the base tree inside existing code: TypeError: 'MemoryStorage' "
                "object is not callable (raised at kv/db.py:9)")
    plan = {"items": [GUARDED], "report": [], "summary": "s", "premises": [
        {"item": "batch", "test": "test_one_write", "kind": "existing-code-raises",
         "evidence": evidence},
        {"item": "batch", "test": "test_two_writes", "kind": "existing-code-raises",
         "evidence": evidence}]}
    judge = Scripted([
        [("decide", {"verdict": "amend", "rationale": "storages are classes",
                     "replacement": "def test_one_write():\n    db = DB(storage=MemoryStorage)"
                                    "\n    assert db\n"})],
        [("decide", {"verdict": "amend", "rationale": "storages are classes",
                     "replacement": "def test_two_writes():\n    db = DB(storage=MemoryStorage)"
                                    "\n    assert db.docs == []\n"})]])
    out = adjudicate_premises(plan, GOAL, lambda: ws, judge, _GuardTests(), "c0",
                              tmp_path / "adj", log_fn=lambda _: None)  # fmt: skip
    verdicts = [(r["test"], r["verdict"], r.get("guard")) for r in out["adjudications"]]
    assert verdicts == [("test_one_write", "amend", True), ("test_two_writes", "amend", True)]
    assert "MemoryStorage()" not in out["items"][0]["tests"]
    # an item whose tests would all pass on the base after the amendment: refused, as before
    lone = {**GUARDED, "tests": GUARDED["tests"].split("\n\n\ndef test_two_writes")[0] + "\n"}
    plan = {"items": [lone], "report": [], "summary": "s", "premises": plan["premises"][:1]}
    judge = Scripted([judge.turns[0]])
    out = adjudicate_premises(plan, GOAL, lambda: ws, judge, _GuardTests(), "c0",
                              tmp_path / "adj2", log_fn=lambda _: None)  # fmt: skip
    assert out["adjudications"][0]["verdict"] == "amend_refused"
    assert "passes on the base tree" in str(out["adjudications"][0]["problems"])


def test_a_premise_signal_for_a_file_that_fails_to_collect_does_not_break_submit(tmp_path):
    """2026-11-16 live: a planned test file that fails to collect on the base yields a signal
    whose test id is the file; open_premises (submit_plan, salvage) raised KeyError."""
    from pipeline_agents.engineering.disputes import check_source

    assert check_source(ONE["tests"], "checks/test_plan_item.py") == ""
    session = PlanSession(Workspace(dict(FILES), base_commit="c0", scope=()), None,
                          tmp_path / "p", GOAL, None, commit="c0")
    session.state["items"]["batch"] = {**ONE, "holdout": ""}
    session.state["premises"] = {"batch": [
        {"test": "checks/test_plan_item.py", "kind": "existing-code-raises",
         "evidence": "ImportError at collection"}]}
    [p] = session.open_premises()
    assert p["item"] == "batch" and p["test"] == "checks/test_plan_item.py" and p["signature"]


def test_the_items_own_missing_api_on_inherited_work_is_not_a_premise_signal():
    """2026-11-16 (replan 3): an export item's tests failed to collect on the inherited work
    ('cannot import name Transaction'); the item provides that name, so it is work that
    remains, not a wrong requirement."""
    from pipeline_agents.engineering.premises import oracle_premises

    class Missing(_OracleTests):
        def run(self, commit, overlay, files, checks=None, probe=None):
            r = super().run(commit, overlay, files, checks, probe)
            if "test_plan_item.py" in checks:
                r.causes["checks/test_plan_item.py::test_flush"] = {
                    "message": "ImportError: cannot import name 'Batch' from 'kv'",
                    "path": "checks/test_plan_item.py", "line": 1}
            return r

    oracle = {"files": {"kv/db.py": KV}, "checks": "def test_g(): ..."}
    assert oracle_premises(Missing(), "c0", ITEM, oracle) == []  # ITEM provides Batch
    other = {**ITEM, "provides": ["kv/db.py::DB.flush(self)"]}
    [p] = oracle_premises(Missing(), "c0", other, oracle)  # a name the item does not provide
    assert p.kind == "fails-on-verified-draft"
