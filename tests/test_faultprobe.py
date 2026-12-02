"""Fault probes (ADR-046 D84): exception paths of a change, executed."""

import json
import subprocess

import pytest

from pipeline_agents.engineering import faultprobe as fp
from pipeline_agents.engineering.faultprobe import ProbeFinding, ProbeReport, analyze, points_of

FAILOPEN = '''class Gate:
    def __init__(self, runner):
        self.runner = runner

    def confirm(self, broken):
        passing = set(broken)
        try:
            result = self.runner(broken)
            passing &= result
        except (RuntimeError, OSError):
            pass
        return sorted(passing)
'''
FAILCLOSED = '''class Gate:
    def __init__(self, runner):
        self.runner = runner

    def confirm(self, broken):
        passing = set(broken)
        result = self.runner(broken)
        passing &= result
        return sorted(passing)
'''
TABLE = '''class Table:
    def __init__(self):
        self.docs = {}
        self.next_id = None
        self.listeners = []

    def insert(self, doc):
        if self.next_id is None:
            self.next_id = max(self.docs, default=0) + 1
        self.docs[self.next_id] = doc
        self.next_id += 1
        return self.next_id - 1

    def emit(self, kind):
        for f in self.listeners:
            f(kind)

    def truncate(self):
        self.docs.clear()
        self.emit("truncate")
        self.next_id = None

    def cleanup(self):
        try:
            self.emit("cleanup")
        except OSError:
            pass
'''
TABLE_FIXED = TABLE.replace('''        self.docs.clear()
        self.emit("truncate")
        self.next_id = None''', '''        self.docs.clear()
        self.next_id = None
        self.emit("truncate")''')


def test_points_are_call_lines_with_the_handler_exception_inside_try():
    pts = points_of(FAILOPEN, "Gate.confirm")
    assert [(p.text, p.exc, p.in_try) for p in pts] == [
        ("result = self.runner(broken)", "RuntimeError", True)]  # set() is trivial
    pts = points_of(TABLE, "Table.truncate")
    assert [(p.text, p.exc) for p in pts] == [("self.docs.clear()", ""),
                                               ('self.emit("truncate")', "")]


def test_points_skip_raise_constructors_nested_functions_generators_and_broad_handlers():
    src = '''import os
def f(path):
    def helper():
        os.remove(path)
    if not path:
        raise ValueError(str(path))
    try:
        os.unlink(path)
    except Exception:
        pass
    helper()

def g():
    yield os.listdir(".")
'''
    pts = points_of(src, "f")
    assert [(p.text, p.exc) for p in pts] == [("os.unlink(path)", ""), ("helper()", "")]
    assert points_of(src, "g") == []
    assert points_of(src, "missing") == []


def test_targets_rank_functions_with_added_call_lines_first():
    base = {"pkg/t.py": TABLE_FIXED}
    new = {"pkg/t.py": TABLE}
    ids = ["pkg/t.py::Table.insert", "pkg/t.py::Table.truncate", "tests/test_t.py::test_x"]
    new["tests/test_t.py"] = "def test_x():\n    print(1)\n"
    targets = fp.targets_of(base, new, ids, lambda p: p.startswith("tests/"))
    # truncate's lines exist in the base in another order: nothing new; insert has no
    # non-trivial calls at all
    assert [t.qualname for t in targets] == ["Table.truncate"]
    added = {"pkg/t.py": TABLE.replace("        self.emit(\"truncate\")\n",
                                       "        self.emit(\"truncate\")\n        self.save()\n")}
    ranked = fp.targets_of(base, added, ["pkg/t.py::Table.cleanup", "pkg/t.py::Table.truncate"])
    assert [t.qualname for t in ranked] == ["Table.truncate", "Table.cleanup"]
    assert "self.save()" in [p.text for p in ranked[0].points]
    # under a cap, the lines the change added are the ones probed
    old = fp.function_lines(TABLE_FIXED, "Table.truncate")
    capped = points_of(added["pkg/t.py"], "Table.truncate", max_points=1, old_lines=old)
    assert [p.text for p in capped] == ["self.save()"]


def _fault(target, line, exit_, normal, state=None, test="t.py::test"):
    st = {"committed": [], "uncommitted": [], "diverged": [], "unstable": 0}
    st.update(state or {})
    return {"test": test, "target": target, "line": line, "exc": "", "fired": True,
            "handled": line + 1 if exit_[0] == "return" else None, "exit": exit_,
            "normal_exit": normal, "state": st, "test_failed": True}


def test_analysis_reports_fail_open_and_half_applied_state_and_counts_harmless_handling():
    point = fp.ProbePoint(8, "r = run()", "", True)
    targets = [fp.ProbeTarget("p.py", "Gate.confirm", 5, (point,)),
               fp.ProbeTarget("p.py", "T.truncate", 30, (fp.ProbePoint(34, "emit()", "", False),
                                                          fp.ProbePoint(35, "save()", "", False))),
               fp.ProbeTarget("p.py", "T.__init__", 2, (fp.ProbePoint(3, "make()", "", False),))]
    half = {"committed": [["self.docs.len", "2", "0"]],
            "uncommitted": [["self.next_id", "3", "None"]]}
    raw = {"reruns": 6, "faults": [
        _fault("p.py::Gate.confirm", 8, ["return", "['a']"], ["return", "[]"]),
        _fault("p.py::Gate.confirm", 8, ["return", "[]"], ["return", "[]"], test="t.py::other"),
        _fault("p.py::T.truncate", 34, ["raise", "RuntimeError: x"], ["return", "None"], half),
        _fault("p.py::T.truncate", 35, ["raise", "RuntimeError: x"], ["return", "None"], half),
        _fault("p.py::T.__init__", 3, ["raise", "RuntimeError: x"], ["return", "None"], half),
        _fault("p.py::T.truncate", 34, ["return", "None"], ["return", "None"]),  # harmless
    ]}
    report = analyze(raw, targets)
    kinds = [(f.id, f.kind, f.target, f.line) for f in report.findings]
    assert kinds == [("P1", "swallowed", "p.py::Gate.confirm", 8),
                     ("P2", "partial", "p.py::T.truncate", 34)]  # 35 merged, __init__ ignored
    first = report.findings[0].detail
    assert "returned ['a']" in first and "returns []" in first
    assert "also when line 35 raises" in report.findings[1].detail
    assert "self.next_id: 3 -> None" in report.findings[1].detail
    assert report.swallowed_unchanged == 2  # the second confirm run and the harmless truncate
    assert "2 findings" in report.summary()
    restored = ProbeReport.from_record(json.loads(json.dumps(report.as_record())))
    assert [f.render() for f in restored.findings] == [f.render() for f in report.findings]


def test_findings_the_base_tree_already_has_are_not_the_change():
    f1 = ProbeFinding("P1", "partial", "a.py::f", 10, "save(x)", "", "t", "d")
    f2 = ProbeFinding("P2", "swallowed", "a.py::g", 20, "run()", "", "t", "d")
    base = ProbeReport(True, findings=[ProbeFinding("P1", "partial", "a.py::f", 7, "  save(x)",
                                                    "", "t", "d")])  # moved, same text
    report = ProbeReport(True, findings=[f1, f2]).without(base)
    assert [(f.id, f.target) for f in report.findings] == [("P1", "a.py::g")]
    assert report.preexisting == [["partial", "a.py::f", "save(x)"]]
    assert "1 more also occur on the base tree" in report.summary()
    assert ProbeReport(True, findings=[f1]).without(ProbeReport(False)).findings == [f1]


def test_unparsable_or_missing_probe_output_is_reported_as_not_run():
    assert fp.parse_marker("x\nPIPELINE_PROBE_ab={bad\n", "ab") is None
    assert fp.parse_marker("PIPELINE_PROBE_ab={}\nPIPELINE_PROBE_ab={}\n", "ab") is None
    report = analyze(None, [], "the probe run did not report")
    assert not report.ran and "did not run" in report.summary()


def _review(tmp_path, probes):
    from pipeline_agents.engineering.session import ReviewSession, review_workspace

    ws = review_workspace({"a.py": "x = 1\n"}, {"a.py": "x = 2\n"}, "c0")
    return ReviewSession(ws, None, tmp_path / "log", "task", "evidence", probes=probes)


def test_a_review_must_answer_every_probe_and_a_defect_answer_is_a_rejection(tmp_path):
    finding = ProbeFinding("P1", "swallowed", "a.py::f", 3, "run()", "OSError", "t",
                           "the function returned [] ...")
    session = _review(tmp_path, [finding])
    assert "FAULT PROBES TO ANSWER" in session.request() and "[P1] SWALLOWED" in session.request()
    tool = {t.name: t for t in session.tools()}["submit_review"]
    assert "probe_answers" in tool.parameters["required"]
    assert session._submit(True).error  # missing answers
    assert session._submit(True, None, [{"id": "P9", "assessment": "acceptable",
                                         "reason": "x"}]).error  # unknown id
    assert session._submit(True, None, [{"id": "P1", "assessment": "acceptable"}]).error
    defect = [{"id": "P1", "assessment": "defect", "reason": "a rerun failure excuses tests"}]
    assert session._submit(True, None, defect).error  # a defect cannot be approved
    done = session._submit(False, None, defect)
    assert not done.error
    assert done.finish["approved"] is False
    assert done.finish["findings"][0]["location"] == "a.py::f line 3"
    assert "Fault probe P1" in done.finish["findings"][0]["evidence"]
    ok = session._submit(True, None, [{"id": "P1", "assessment": "acceptable",
                                       "reason": "best-effort cache read"}])
    assert not ok.error and ok.finish["probe_answers"][0]["assessment"] == "acceptable"


def test_a_review_without_probes_is_unchanged(tmp_path):
    session = _review(tmp_path, [])
    tool = {t.name: t for t in session.tools()}["submit_review"]
    assert tool.parameters["required"] == ["approved"]
    assert "FAULT PROBES" not in session.request()
    assert session._submit(True).finish == {"approved": True, "findings": []}


def _image():
    from pipeline_agents.engineering.testrun import ENGINEERING_IMAGE

    found = subprocess.run(["docker", "image", "inspect", ENGINEERING_IMAGE],
                           capture_output=True).returncode == 0  # fmt: skip
    return ENGINEERING_IMAGE if found else None


GATE_TESTS = '''from pkg.core import Gate


def test_confirm_keeps_reproducible_failures():
    assert Gate(lambda tests: set()).confirm(["a", "b"]) == []


def test_confirm_excuses_tests_that_pass():
    assert Gate(lambda tests: {"a"}).confirm(["a", "b"]) == ["a"]
'''
TABLE_TESTS = '''from pkg.table import Table


def test_truncate_restarts_ids():
    t = Table()
    t.insert({"x": 1})
    t.insert({"x": 2})
    t.truncate()
    assert t.insert({"x": 3}) == 1


def test_cleanup():
    Table().cleanup()
'''


@pytest.mark.docker
@pytest.mark.parametrize("variant", ["defects", "fixed"])
def test_the_gate_records_probe_findings_for_the_two_2026_11_13_defects(tmp_path, variant):
    """The fail-open handler and the notify-before-reset ordering that reached integration on
    2026-11-13 are found by executing their failure paths; the corrected code is not
    flagged, and the gate's verdict is the tests' in both cases."""
    image = _image()
    if image is None:
        pytest.skip("the engineering sandbox image is not built on this host")
    from pipeline_agents.engineering.adapter import EngineeringGate
    from pipeline_agents.engineering.testrun import Profile, TestService
    from pipeline_agents.repository import create_repository, git, worktree

    base = {"pkg/__init__.py": "", "pkg/core.py": FAILCLOSED, "pkg/table.py": TABLE_FIXED.replace(
        '        self.emit("truncate")\n', ""), "tests/test_core.py": GATE_TESTS,
        "tests/test_table.py": TABLE_TESTS}  # fmt: skip
    repo = create_repository(tmp_path / "project", base)
    work = tmp_path / "wt"
    worktree(repo, work, git(repo, "rev-parse", "refs/heads/main"))
    changed = {"pkg/core.py": FAILOPEN, "pkg/table.py": TABLE} if variant == "defects" else {
        "pkg/table.py": TABLE_FIXED}
    for path, text in changed.items():
        (work / path).write_text(text)
    git(work, "add", "-A")
    git(work, "commit", "-m", "candidate")
    checks = tmp_path / "checks"
    checks.mkdir()
    (checks / "test_acceptance.py").write_text("def test_ok():\n    assert True\n")
    tests = TestService(repo, Profile(style="pytest", image=image, timeout=120), tmp_path / "t")
    gate = EngineeringGate(tests)
    result = gate.check(work, checks)
    assert result.passed  # probes never decide the verdict
    record = json.loads(next((tmp_path / "t" / "gate").glob("*.json")).read_text())
    probes = ProbeReport.from_record(record["probes"])
    assert probes.ran, probes.note
    found = {(f.kind, f.target.split("::")[1]) for f in probes.findings}
    if variant == "defects":
        assert found == {("swallowed", "Gate.confirm"), ("partial", "Table.truncate")}
        partial = next(f for f in probes.findings if f.kind == "partial")
        assert "self.next_id" in partial.detail and 'emit("truncate")' in partial.text
    else:
        assert found == set()


CLASS_TESTS = '''import pytest
from pkg.table import Table


@pytest.fixture
def table():
    t = Table()
    t.insert({"x": 1})
    t.insert({"x": 2})
    return t


class TestTable:
    def test_reset_restarts_ids(self, table):
        # state on self must not leak into the next (faulted) run of this test
        assert not hasattr(self, "used")
        self.used = True
        table.truncate()
        assert table.insert({"x": 3}) == 1
'''


@pytest.mark.docker
def test_reruns_get_a_fresh_test_instance_and_fixtures(tmp_path):
    image = _image()
    if image is None:
        pytest.skip("the engineering sandbox image is not built on this host")
    from pipeline_agents.engineering.testrun import Profile, TestSandbox

    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "pkg" / "__init__.py").write_text("")
    (ws / "pkg" / "table.py").write_text(TABLE)
    (ws / "tests" / "test_table.py").write_text(CLASS_TESTS)
    targets = fp.targets_of({}, {"pkg/table.py": TABLE}, ["pkg/table.py::Table.truncate"])
    report = TestSandbox(Profile(style="pytest", image=image, timeout=120)).run(
        ws, ["tests"], None, probe=fp.probe_spec(targets))
    assert report.outcomes == {"tests/test_table.py::TestTable::test_reset_restarts_ids": "pass"}
    found = analyze(report.probe, targets)
    assert [(f.kind, f.line) for f in found.findings] == [("partial", 20)], found.summary()


UNITTEST_TESTS = '''import unittest

from pkg.core import Gate
from pkg.table import Table


class GateTests(unittest.TestCase):
    def test_confirm_keeps_reproducible_failures(self):
        self.assertEqual(Gate(lambda tests: set()).confirm(["a", "b"]), [])


class TableTests(unittest.TestCase):
    calls = 0

    @classmethod
    def setUpClass(cls):
        cls.shared = "set up once"  # class fixtures stay set up around the faulted reruns

    def setUp(self):
        self.assertEqual(self.shared, "set up once")
        self.assertFalse(hasattr(self, "used"))  # a fresh instance per rerun
        self.used = True

    def test_truncate_restarts_ids(self):
        t = Table()
        t.insert({"x": 1})
        t.insert({"x": 2})
        t.truncate()
        self.assertEqual(t.insert({"x": 3}), 1)
'''


@pytest.mark.docker
def test_unittest_suites_are_probed_with_class_fixtures_and_fresh_instances(tmp_path):
    """D95: the same two defects, found through a unittest suite."""
    image = _image()
    if image is None:
        pytest.skip("the engineering sandbox image is not built on this host")
    from pipeline_agents.engineering.testrun import Profile, TestSandbox

    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "pkg" / "__init__.py").write_text("")
    (ws / "pkg" / "core.py").write_text(FAILOPEN)
    (ws / "pkg" / "table.py").write_text(TABLE)
    (ws / "tests" / "test_units.py").write_text(UNITTEST_TESTS)
    targets = fp.targets_of({}, {"pkg/core.py": FAILOPEN, "pkg/table.py": TABLE},
                            ["pkg/core.py::Gate.confirm", "pkg/table.py::Table.truncate"])
    report = TestSandbox(Profile(style="unittest", image=image, timeout=120)).run(
        ws, ["tests"], None, probe=fp.probe_spec(targets))
    assert report.outcomes == {
        "tests/test_units.py::GateTests::test_confirm_keeps_reproducible_failures": "pass",
        "tests/test_units.py::TableTests::test_truncate_restarts_ids": "pass"}, report.output
    found = analyze(report.probe, targets)
    assert found.ran, found.note
    kinds = {(f.kind, f.target.split("::")[1]) for f in found.findings}
    assert kinds == {("swallowed", "Gate.confirm"), ("partial", "Table.truncate")}, (
        found.summary())
    assert not report.probe["errors"]


def test_submit_shows_new_probe_findings_once_then_goes_through(tmp_path):
    """D86: the implementer sees the probe evidence before the change leaves the session."""
    from pipeline_agents.engineering.session import EngineeringTask, EngineerSession, fingerprint
    from pipeline_agents.engineering.workspace import Workspace

    ws = Workspace({"pkg/__init__.py": "", "pkg/t.py": TABLE_FIXED}, base_commit="c0",
                   scope=("pkg/t.py",))  # fmt: skip
    ws.files["pkg/t.py"] = TABLE  # the change: notify before resetting the counter
    ws._graph = None
    calls = []

    line = [20]

    class Tests:
        def probe(self, commit, targets, files, checks=None, overlay=None):
            calls.append((commit, [t.key for t in targets], overlay is not None))
            if overlay is None:  # the base tree: nothing to report
                return ProbeReport(True, [t.key for t in targets])
            return ProbeReport(True, [t.key for t in targets], findings=[ProbeFinding(
                "P1", "partial", "pkg/t.py::Table.truncate", line[0], f"line {line[0]}", "",
                "t", "self.next_id not applied", roots=("self",))])

    session = EngineerSession(ws, None, tmp_path / "log", EngineeringTask("reset ids",
                                                                         ("pkg/t.py",)),
                              tests=Tests())  # fmt: skip
    session.state["verified"] = fingerprint(ws.changed())  # the tests passed on this change
    first = session._submit("done")
    assert first.error and "PARTIAL in pkg/t.py::Table.truncate" in first.text
    assert calls[0] == ("c0", ["pkg/t.py::Table.truncate"], True)
    assert (tmp_path / "log" / "probes-01.json").exists()
    # D106: a listener can raise there, so the finding is a classified defect: every submit
    # is refused while it remains (the review would reject it without a model session)
    assert "rejected without review" in first.text and "PLATFORM ANALYSIS (defect)" in first.text
    assert session._submit("done").error
    # a finding the platform cannot classify (no call on the line) is shown once, as before
    line[0] = 18  # (the def line: no call to classify)
    third = session._submit("done")
    assert third.error and "rejected without review" not in third.text
    second = session._submit("done")  # the same finding again: shown already
    assert not second.error and second.finish == {"summary": "done"}
    off = EngineerSession(ws, None, tmp_path / "log2", EngineeringTask("x", ("pkg/t.py",)),
                          tests=Tests(), probes=False)  # fmt: skip
    off.state["verified"] = fingerprint(ws.changed())
    assert not off._submit("done").error


def test_a_change_to_safety_machinery_gets_a_second_failure_path_review(tmp_path):
    """D87: after an approval, a candidate touching a sensitive path is reviewed again in a
    fresh context with the failure-path mandate; either rejection decides."""
    from test_engineering_session import Scripted

    from pipeline_agents.contracts import Candidate
    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.repository import create_repository, git

    repo = create_repository(tmp_path / "p", {"gate/check.py": FAILCLOSED, "app/x.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")

    def review(files, turns, name):
        client = Scripted(turns)
        adapter = EngineerAdapter(tmp_path / name, client, "engineer/m/critic", None,
                                  sensitive=("gate/",))  # fmt: skip
        context, _, _ = engineering_context(repo, {"id": "t" + name},
                                            {"objective": "o", "paths": list(files),
                                             "checks": ""}, {}, base, "reviewer", "review", ())
        verdict = adapter.review(context, Candidate(files, "d", "s"))
        return verdict, client

    approve = [("submit_review", {"approved": True})]
    reject = [("submit_review", {"approved": False, "findings": [
        {"category": "bug", "location": "gate/check.py:8",
         "evidence": "a runner failure excuses every test"}]})]  # fmt: skip
    verdict, client = review({"gate/check.py": FAILOPEN}, [approve, reject], "a")
    assert not verdict.approved and "excuses every test" in verdict.findings[0].evidence
    assert client.calls == 2
    second = client.prompts[1][0]["content"]
    assert "second, independent reviewer of a change to safety" in second
    assert "Safety machinery touched by this change: gate/check.py" in json.dumps(
        client.prompts[1])
    verdict, client = review({"gate/check.py": FAILOPEN}, [approve, approve], "b")
    assert verdict.approved and client.calls == 2
    verdict, client = review({"gate/check.py": FAILOPEN}, [reject], "c")
    assert not verdict.approved and client.calls == 1  # a first rejection decides
    verdict, client = review({"app/x.py": "A = 2\n"}, [approve], "d")
    assert verdict.approved and client.calls == 1  # not safety machinery: one review


def test_sensitive_paths_come_from_the_run_configuration(tmp_path):
    from pipeline_agents.engineering import driver
    from pipeline_agents.repository import create_repository

    other = create_repository(tmp_path / "o", {"tinydb/table.py": "X = 1\n"})
    driver.init(tmp_path / "ro", other)
    driver.init(tmp_path / "rc", other, "HEAD", {"sensitive": ["tinydb/storages.py"]})
    assert driver.sensitive_paths(tmp_path / "ro") == ()
    assert driver.sensitive_paths(tmp_path / "rc") == ("tinydb/storages.py",)


def test_the_harness_refuses_to_target_its_own_orchestration_code(tmp_path):
    """Agents change the repositories they are given, never the hierarchy supervising them."""
    import pytest

    from pipeline_agents.engineering import driver
    from pipeline_agents.repository import create_repository, git

    for marker in driver.HARNESS_MARKERS:
        own = create_repository(tmp_path / marker.replace("/", "_"), {marker: "X = 1\n"})
        with pytest.raises(driver.SelfTargetRefused):
            driver.init(tmp_path / ("r-" + marker.replace("/", "_")), own)
        assert not (tmp_path / ("r-" + marker.replace("/", "_"))).exists()
    # a root whose main later gains the harness is refused before any run starts
    other = create_repository(tmp_path / "o2", {"lib/a.py": "X = 1\n"})
    driver.init(tmp_path / "late", other)
    own = create_repository(tmp_path / "own", {"src/pipeline_agents/scheduler.py": "X = 1\n"})
    head = git(own, "rev-parse", "HEAD")
    git(tmp_path / "late" / "repo.git", "fetch", str(own), f"{head}:refs/heads/main",
        "--update-head-ok", "--force")
    with pytest.raises(driver.SelfTargetRefused):
        driver._run(tmp_path / "late", 3600, 1, 6, "worker", False)


def test_a_retry_continues_from_the_draft_of_an_attempt_that_ran_out(tmp_path):
    """D91: an implementation that ended without submitting is not thrown away."""
    from test_engineering_session import Scripted

    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.engineering.toolloop import Limits
    from pipeline_agents.repository import create_repository, git

    repo = create_repository(tmp_path / "p", {"pkg/a.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")

    def attempt(turns, feedback, steps, folder="inf"):
        client = Scripted(turns)
        adapter = EngineerAdapter(tmp_path / folder, client, "engineer/m/implementer", None,
                                  limits=Limits(max_steps=steps,
                                                final_tool="submit" if steps > 2 else None))
        context, _, _ = engineering_context(repo, {"id": "task-1"},
                                            {"objective": "add B", "paths": ["pkg/"],
                                             "checks": ""}, {}, base, "manager", "implement",
                                            feedback)  # fmt: skip
        try:
            return adapter.implement(context), client
        except RuntimeError as exc:
            return exc, client

    first, _ = attempt([[("create_file", {"path": "pkg/b.py", "content": "B = 2\n"})],
                        [("view", {"target": "pkg/a.py"})]], (), 2)
    assert isinstance(first, RuntimeError)  # ran out of calls before submitting
    draft = json.loads((tmp_path / "inf" / "draft-task-1.json").read_text())
    assert draft["files"] == {"pkg/b.py": "B = 2\n"} and draft["base"] == base
    second, client = attempt([[("submit", {"summary": "done"})]],
                             ("Implementation failure: steps",), 5)
    assert second.files == {"pkg/b.py": "B = 2\n"}  # continued, not started over
    assert "ALREADY APPLIED" in client.prompts[0][1]["content"]
    # D120: the submission stays the task's draft, marked submitted (a rejection continues it)
    kept = json.loads((tmp_path / "inf" / "draft-task-1.json").read_text())
    assert kept["status"] == "submitted" and kept["files"] == {"pkg/b.py": "B = 2\n"}


def test_a_retry_after_a_rejection_continues_from_the_rejected_submission(tmp_path):
    """D120: a submitted change the gate or review rejected is fixed, not redone."""
    from test_engineering_session import Scripted

    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.engineering.toolloop import Limits
    from pipeline_agents.repository import create_repository, git

    repo = create_repository(tmp_path / "p", {"pkg/a.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")

    def attempt(turns, feedback):
        client = Scripted(turns)
        adapter = EngineerAdapter(tmp_path / "inf", client, "engineer/m/implementer", None,
                                  limits=Limits(max_steps=4, final_tool="submit"))
        context, _, _ = engineering_context(repo, {"id": "task-1"},
                                            {"objective": "add B", "paths": ["pkg/"],
                                             "checks": ""}, {}, base, "manager", "implement",
                                            feedback)  # fmt: skip
        return adapter.implement(context), client

    first, _ = attempt([[("create_file", {"path": "pkg/b.py", "content": "B = 2\n"})],
                        [("submit", {"summary": "B"})]], ())
    assert first.files == {"pkg/b.py": "B = 2\n"}
    second, client = attempt([[("edit", {"path": "pkg/b.py", "old": "B = 2", "new": "B = 3"})],
                              [("submit", {"summary": "fixed"})]],
                             ("bug at pkg/b.py: B must be 3",))
    prompt = client.prompts[0][1]["content"]
    assert "SUBMITTED THIS CHANGE AND IT WAS REJECTED" in prompt and "B = 2" in prompt
    assert second.files == {"pkg/b.py": "B = 3\n"}  # edited the rejected change in place


def test_a_retry_continues_from_the_best_draft_when_the_latest_regressed(tmp_path):
    """D115: drafts are scored on the task's acceptance tests; a later attempt that made the
    draft worse does not erase the better one (live 2026-11-15: 12/14 -> a crashing draft)."""
    from test_engineering_session import Scripted

    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.engineering.testrun import TestReport
    from pipeline_agents.engineering.toolloop import Limits
    from pipeline_agents.repository import create_repository, git

    repo = create_repository(tmp_path / "p", {"pkg/a.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")

    class Tests:  # scores a draft by its content: "good" passes 2 of 2, others 0
        work = tmp_path / "t"

        def run(self, commit, overlay, files, checks=None, probe=None):
            good = overlay.get("pkg/b.py", "").startswith("B = 'good'")
            return TestReport(False, {"checks/test_acceptance.py::t1": "pass" if good else "fail",
                                      "checks/test_acceptance.py::t2": "pass" if good else "fail"},
                              reported=True)

    def attempt(turns, feedback):
        client = Scripted(turns)
        adapter = EngineerAdapter(tmp_path / "inf", client, "engineer/m/implementer", Tests(),
                                  limits=Limits(max_steps=2, final_tool=None))
        context, _, _ = engineering_context(repo, {"id": "task-1"},
                                            {"objective": "add B", "paths": ["pkg/"],
                                             "checks": "def t1():\n    pass\n"}, {}, base,
                                            "manager", "implement", feedback)  # fmt: skip
        try:
            adapter.implement(context)
        except RuntimeError:
            pass
        return client

    attempt([[("create_file", {"path": "pkg/b.py", "content": "B = 'good'\n"})],
             [("view", {"target": "pkg/a.py"})]], ())
    attempt([[("edit", {"path": "pkg/b.py", "old": "B = 'good'", "new": "B = 'broken'"})],
             [("view", {"target": "pkg/a.py"})]], ("Implementation failure: 1",))
    latest = json.loads((tmp_path / "inf" / "draft-task-1.json").read_text())
    best = json.loads((tmp_path / "inf" / "best-draft-task-1.json").read_text())
    assert latest["score"]["passed"] == 0 and best["score"]["passed"] == 2
    client = attempt([[("view", {"target": "pkg/b.py"})], [("view", {"target": "pkg/a.py"})]],
                     ("Implementation failure: 2",))
    first = client.prompts[0][1]["content"]
    assert "You continue from that better draft" in first and "B = 'good'" in first
    assert "draft passed 0 of 2 acceptance tests; an earlier attempt's passed 2 of 2" in first
    # a latest draft whose test run did not report is named as such (2026-11-15 live: "0 of 0")
    latest = json.loads((tmp_path / "inf" / "draft-task-1.json").read_text())
    latest["score"] = {"passed": 0, "of": 0, "reported": False}
    (tmp_path / "inf" / "draft-task-1.json").write_text(json.dumps(latest))
    client = attempt([[("view", {"target": "pkg/b.py"})], [("view", {"target": "pkg/a.py"})]],
                     ("Implementation failure: 3",))
    assert "did not run: its test run crashed or hung" in client.prompts[0][1]["content"]


def test_a_file_the_task_already_changed_can_be_rewritten_whole(tmp_path):
    """D125: live 2026-11-15 a 27B implementer generated a whole new 7,904-character module for
    the file it had inherited, and create_file refused it because the file existed."""
    from test_engineering_session import Scripted

    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.engineering.toolloop import Limits
    from pipeline_agents.repository import create_repository, git

    repo = create_repository(tmp_path / "p", {"pkg/a.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")

    def attempt(turns, feedback, steps, folder="inf"):
        client = Scripted(turns)
        adapter = EngineerAdapter(tmp_path / folder, client, "engineer/m/implementer", None,
                                  limits=Limits(max_steps=steps,
                                                final_tool="submit" if steps > 2 else None))
        context, _, _ = engineering_context(repo, {"id": "task-1"},
                                            {"objective": "add B", "paths": ["pkg/"],
                                             "checks": ""}, {}, base, "manager", "implement",
                                            feedback)  # fmt: skip
        try:
            return adapter.implement(context), client
        except RuntimeError as exc:
            return exc, client

    attempt([[("create_file", {"path": "pkg/b.py", "content": "B = 2\n"})],
             [("view", {"target": "pkg/a.py"})]], (), 2)
    result, client = attempt(
        [[("create_file", {"path": "pkg/b.py", "content": "B = 3\nC = 4\n"})],
         [("create_file", {"path": "pkg/a.py", "content": "A = 9\n"})],
         [("submit", {"summary": "rewrote b"})]], ("Implementation failure: steps",), 5)
    assert result.files == {"pkg/b.py": "B = 3\nC = 4\n"}  # the draft's file, rewritten
    replies = [m["content"] for m in client.prompts[-1] if m.get("role") == "tool"]
    assert any("pkg/a.py already exists" in r for r in replies)  # a pristine file: refused


def test_a_continuation_starts_with_what_its_previous_attempt_read(tmp_path, monkeypatch):
    """D127: the continued attempt's prompt carries the regions the last one viewed when the
    digest is enabled; D148: by default it does not (it crowded the context)."""
    from test_engineering_session import Scripted

    from pipeline_agents.engineering import adapter as adapter_module
    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.engineering.toolloop import Limits
    from pipeline_agents.repository import create_repository, git

    repo = create_repository(tmp_path / "p", {"pkg/a.py": "A = 1\nHELPER = 'read me'\n",
                                              "pkg/b.py": "B = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")

    def attempt(turns, feedback, steps, folder="inf"):
        client = Scripted(turns)
        adapter = EngineerAdapter(tmp_path / folder, client, "engineer/m/implementer", None,
                                  limits=Limits(max_steps=steps,
                                                final_tool="submit" if steps > 2 else None))
        context, _, _ = engineering_context(repo, {"id": "task-1"},
                                            {"objective": "change B", "paths": ["pkg/b.py"],
                                             "checks": ""}, {}, base, "manager", "implement",
                                            feedback)  # fmt: skip
        try:
            adapter.implement(context)
        except RuntimeError:
            pass
        return client

    attempt([[("view", {"target": "pkg/a.py"})],
             [("edit", {"path": "pkg/b.py", "old": "B = 1", "new": "B = 2"})]], (), 2)
    client = attempt([[("submit", {"summary": "done"})]], ("Implementation failure: x",), 4)
    prompt = client.prompts[0][1]["content"]
    assert "WHAT YOUR PREVIOUS ATTEMPT READ" not in prompt  # D148 default
    monkeypatch.setattr(adapter_module, "CONTINUATION_READING_CHARS", 12_000)
    attempt([[("view", {"target": "pkg/a.py"})],
             [("edit", {"path": "pkg/b.py", "old": "B = 1", "new": "B = 2"})]], (), 2, "on")
    client = attempt([[("submit", {"summary": "done"})]], ("Implementation failure: x",), 4,
                     "on")
    prompt = client.prompts[0][1]["content"]
    assert "WHAT YOUR PREVIOUS ATTEMPT READ" in prompt and "HELPER = 'read me'" in prompt


def test_a_continuation_reaches_its_commit_phase_earlier(tmp_path):
    """D137: a continued session is nudged to commit at 30% of its calls, not 50%."""
    from test_engineering_session import Scripted

    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.engineering.toolloop import Limits
    from pipeline_agents.repository import create_repository, git

    repo = create_repository(tmp_path / "p", {"pkg/a.py": "A = 1\n"})
    base = git(repo, "rev-parse", "refs/heads/main")

    def attempt(turns, feedback, steps, folder="inf"):
        client = Scripted(turns)
        adapter = EngineerAdapter(tmp_path / folder, client, "engineer/m/implementer", None,
                                  limits=Limits(max_steps=steps,
                                                final_tool="submit" if steps > 2 else None,
                                                commit_tools=("edit", "create_file"),
                                                commit_at=0.5))  # fmt: skip
        context, _, _ = engineering_context(repo, {"id": "task-1"},
                                            {"objective": "add B", "paths": ["pkg/"],
                                             "checks": ""}, {}, base, "manager", "implement",
                                            feedback)  # fmt: skip
        try:
            adapter.implement(context)
        except RuntimeError:
            pass
        return client

    attempt([[("create_file", {"path": "pkg/b.py", "content": "B = 2\n"})],
             [("view", {"target": "pkg/a.py"})]], (), 2)
    client = attempt([[("search", {"query": f"q{i}"})] for i in range(9)]
                     + [[("submit", {"summary": "x"})]], ("Implementation failure: x",), 20)
    first_nudge = next(i for i, p in enumerate(client.prompts)
                       if "have not called" in json.dumps(p))  # fmt: skip
    assert first_nudge == 6  # 30% of 20 calls (it would be 10 at 50%)


def test_state_rows_show_objects_and_absent_paths_not_none():
    """A snapshot lists an object's attributes instead of the object, and has no entry for a
    path that does not exist; neither is the value None."""
    from pipeline_agents.engineering.faultprobe import _paths

    rows = [["self._working_storage", "None", None],
            ["self._working_storage.memory", None, "None"],
            ["self.count", "1", "2"]]
    assert _paths(rows) == ("self._working_storage: None -> <object>; "
                            "self._working_storage.memory: <absent> -> None; "
                            "self.count: 1 -> 2")
