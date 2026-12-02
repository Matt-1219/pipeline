"""D106: can a faulted call raise, and what a review then establishes."""

import json

import pytest
from test_engineering_session import Scripted
from test_faultprobe import FAILOPEN, TABLE, TABLE_FIXED

from pipeline_agents.contracts import Candidate
from pipeline_agents.engineering.failurepath import Classifier, assess, decide
from pipeline_agents.engineering.faultprobe import ProbeFinding, ProbeReport
from pipeline_agents.engineering.testrun import OUTPUT_BYTES, bounded_output


def _finding(kind, target, line, text="", exc="", detail="", roots=("self",)):
    return ProbeFinding("P1", kind, target, line, text, exc, "t", detail, roots=roots)


def _line(source, needle):
    return next(i for i, t in enumerate(source.splitlines(), 1) if needle in t)


PARTIAL = "Applied as in an unfaulted call: self.docs.len: 2 -> 0. Not applied: self.next_id"
SUBSTITUTED = "state differs from an unfaulted call: regression.broken.len: 4 -> 2 (unfaulted: 3)"
UNCHANGED = "left unchanged although an unfaulted call changes it: self.items.len: 1 -> 0"


def test_a_half_state_left_by_a_listener_is_a_defect_and_the_fixed_order_is_not_probed():
    files = {"pkg/t.py": TABLE}
    line = _line(TABLE, 'self.emit("truncate")')
    [f] = assess([_finding("partial", "pkg/t.py::Table.truncate", line, detail=PARTIAL)], files)
    assert f.verdict == "defect" and f.reach == "raises"
    assert "Table.emit" in f.why and "callable value" in f.why
    # the same call line is benign when the callee cannot raise
    quiet = TABLE.replace("        for f in self.listeners:\n            f(kind)",
                          "        self.listeners.append(kind)")
    [g] = assess([_finding("partial", "pkg/t.py::Table.truncate",
                           _line(quiet, 'self.emit("truncate")'), detail=PARTIAL)],
                 {"pkg/t.py": quiet})
    assert g.verdict == "benign" and g.reach == "total"
    assert TABLE_FIXED != TABLE  # the operator's order: reset before the call that can fail


def test_a_handler_that_substitutes_a_success_for_an_environment_failure_is_fail_open():
    line = _line(FAILOPEN, "result = self.runner(broken)")
    [f] = assess([_finding("swallowed", "a.py::Gate.confirm", line, exc="RuntimeError",
                           detail=SUBSTITUTED, roots=("broken",))], {"a.py": FAILOPEN})
    assert f.verdict == "defect" and "fail open" in f.why
    # a lookup-error branch (update-or-insert) is the function's own logic: the model decides
    branch = FAILOPEN.replace("except (RuntimeError, OSError):", "except KeyError:")
    [g] = assess([_finding("swallowed", "a.py::Gate.confirm", line, exc="KeyError",
                           detail=SUBSTITUTED)], {"a.py": branch})
    assert g.verdict == "open"


def test_a_narrow_handler_for_a_builtin_contract_exception_that_changes_nothing_is_benign():
    src = '''class Bus:
    def __init__(self):
        self.items = []

    def drop(self, x):
        try:
            self.items.remove(x)
        except ValueError:
            pass
'''
    [f] = assess([_finding("swallowed", "b.py::Bus.drop", 7, exc="ValueError",
                           detail=UNCHANGED)], {"b.py": src})
    assert f.verdict == "benign" and "documented" in f.why


def test_a_half_state_only_in_arguments_is_left_to_the_reviewer_and_waivers_are_operator_only():
    line = _line(TABLE, 'self.emit("truncate")')
    [f] = assess([_finding("partial", "pkg/t.py::Table.truncate", line, roots=("state",),
                           detail="Applied as in an unfaulted call: state.x: 1 -> 2")],
                 {"pkg/t.py": TABLE})
    assert f.verdict == "open" and "only in the arguments" in f.why
    [w] = assess([_finding("partial", "pkg/t.py::Table.truncate", line, detail=PARTIAL)],
                 {"pkg/t.py": TABLE}, waivers=("Table.truncate",))
    assert w.verdict == "waived"


def test_calls_are_resolved_through_generic_bases_imports_and_defaults():
    core = '''from typing import Generic, TypeVar
T = TypeVar("T")


class Parser(Generic[T]):
    def compile(self):
        return self.cache.setdefault("k", 1)
'''
    inline = '''from core import Parser


def helper(d):
    return d.pop("k", None)


class Inline(Parser[int]):
    def __init__(self):
        self.cache = {}

    def parse(self, state):
        state.n += 1
        self.compile()
        helper(self.cache)
        return open(state.path).read()
'''
    c = Classifier({"core.py": core, "inline.py": inline})
    assert c.line_reach("inline.py", "Inline.parse", 14).kind == "total"  # inherited method
    assert c.line_reach("inline.py", "Inline.parse", 15).kind == "total"  # pop with default
    assert c.line_reach("inline.py", "Inline.parse", 16).kind == "raises"  # I/O
    assert "I/O" in c.line_reach("inline.py", "Inline.parse", 16).why


def test_a_contract_exception_deep_inside_a_callee_is_an_invariant_not_a_reachable_failure():
    src = '''def first(xs):
    return xs.index(0)


class C:
    def __init__(self):
        self.seen = []

    def f(self, xs):
        self.seen.append(1)
        i = first(xs)
        j = xs.index(1)
        return i, j
'''
    c = Classifier({"m.py": src})
    assert c.line_reach("m.py", "C.f", 11).kind == "unknown"
    assert c.line_reach("m.py", "C.f", 12).kind == "raises"


def test_review_outcomes_distinguish_what_was_established():
    defect = _finding("partial", "pkg/t.py::Table.truncate", 20, "self.emit()", detail=PARTIAL)
    defect.verdict, defect.why = "defect", "listeners can raise"
    benign = _finding("partial", "pkg/t.py::Table.add", 9)
    benign.verdict = "benign"
    probes = ProbeReport(True, ["pkg/t.py::Table.truncate"], findings=[defect])
    out = decide(probes)  # before any model: the executed + classified evidence decides
    assert out.status == "verified_defective" and out.approved is False
    assert "Failure path (executed fault probe P1" in out.findings[0]["evidence"]
    assert "neither" not in out.findings[0]["location"]
    # a model approval does not override it
    out = decide(probes, "submitted", {"approved": True, "findings": []})
    assert out.approved is False and out.status == "verified_defective"
    clean = ProbeReport(True, ["x"], findings=[benign])
    assert decide(clean).status == "insufficient_evidence"  # no review ran yet
    assert decide(clean, "submitted", {"approved": True, "findings": []}).approved is True
    timed = decide(clean, "timeout", None)
    assert timed.status == "timed_out" and timed.approved is None
    rej = {"approved": False, "findings": [{"category": "bug", "location": "x",
                                            "evidence": "y"}]}  # fmt: skip
    assert decide(clean, "submitted", rej).status == "inconclusive"
    assert decide(clean, "submitted", rej).approved is False
    assert decide(clean, "submitted", rej, [True, False]).status == "verified_defective"
    probe_defect = {**rej, "probe_answers": [{"id": "P2", "assessment": "defect", "reason": "r"}]}
    assert decide(clean, "submitted", probe_defect).status == "verified_defective"
    assert decide(None, gate_present=False).status == "insufficient_evidence"
    lost = ProbeReport(False, ["x"], note="the probe run did not report")
    assert decide(lost, "submitted", {"approved": True, "findings": []}).approved is None
    unsupported = ProbeReport(False, ["x"], note="script suites are not probed")
    assert decide(unsupported, "submitted", {"approved": True, "findings": []}).approved


def test_bounded_output_keeps_marker_lines_that_start_before_the_tail():
    probe = "PIPELINE_PROBE_ab12=" + json.dumps({"faults": [1] * 10})
    outcomes = "PIPELINE_TEST_OUTCOMES_ab12=" + json.dumps({"outcomes": {"t": "pass"}})
    text = "x\n" + probe + "\n" + ("." * 99 + "\n") * (OUTPUT_BYTES // 100 + 5) + outcomes + "\n"
    out = bounded_output(text)
    assert out.count(probe) == 1 and out.count(outcomes) == 1
    assert len(out) <= OUTPUT_BYTES + len(probe) + 2
    assert bounded_output("short") == "short"
    small = "PIPELINE_PROBE_ab12={}\n" + "y" * 50
    assert bounded_output(small, limit=30).count("PIPELINE_PROBE_ab12={}") == 1


class _Tests:
    def __init__(self, work):
        self.work = work


def _gate(work, files, probes):
    from pipeline_agents.engineering.session import fingerprint

    (work / "gate").mkdir(parents=True, exist_ok=True)
    (work / "gate" / f"{fingerprint(files)}.json").write_text(json.dumps(
        {"passed": True, "text": "gate passed", "commit": "c", "base": "b", "checks": "",
         "probes": probes.as_record()}))  # fmt: skip


def _review(tmp_path, files, turns, probes=None, record=None, gate=True):
    from pipeline_agents.engineering.adapter import EngineerAdapter, engineering_context
    from pipeline_agents.repository import create_repository, git

    repo = create_repository(tmp_path / "p", {"pkg/__init__.py": "", "pkg/t.py": TABLE_FIXED})
    base = git(repo, "rev-parse", "refs/heads/main")
    work = tmp_path / "tests"
    if gate:
        _gate(work, files, probes or ProbeReport(True, []))
    client = Scripted(turns)
    adapter = EngineerAdapter(tmp_path / "ev", client, "engineer/m/critic", _Tests(work))
    context, _, _ = engineering_context(repo, {"id": "task1234"},
                                        {"objective": "Reset ids on truncate.",
                                         "paths": list(files), "checks": ""},
                                        record or {}, base, "reviewer", "review", ())  # fmt: skip
    return adapter, client, context


def test_a_classified_failure_path_defect_is_rejected_without_a_model_session(tmp_path):
    files = {"pkg/t.py": TABLE}
    line = _line(TABLE, 'self.emit("truncate")')
    probes = ProbeReport(True, ["pkg/t.py::Table.truncate"],
                         findings=assess([_finding("partial", "pkg/t.py::Table.truncate", line,
                                                   detail=PARTIAL)], files))  # fmt: skip
    adapter, client, context = _review(tmp_path, files, [], probes)
    verdict = adapter.review(context, Candidate(files, "d", "s"))
    assert not verdict.approved and verdict.status == "verified_defective"
    assert client.calls == 0  # no model time spent on a decided case
    assert "Table.emit" in verdict.findings[0].evidence
    record = json.loads(next((tmp_path / "ev").glob("review-outcome-*.json")).read_text())
    assert record["status"] == "verified_defective"


def test_settled_findings_are_not_put_to_the_model_and_open_ones_are(tmp_path):
    files = {"pkg/t.py": TABLE_FIXED.replace("self.next_id = None\n", "self.next_id = 0\n")}
    benign = _finding("partial", "pkg/t.py::Table.insert", 9)
    benign.verdict, benign.why = "benign", "cannot raise"
    opened = ProbeFinding("P2", "partial", "pkg/t.py::Table.truncate", 20, "x", "", "t", "d",
                          verdict="open", why="only arguments")  # fmt: skip
    probes = ProbeReport(True, ["a"], findings=[benign, opened])
    approve = [("submit_review", {"approved": True, "probe_answers": [
        {"id": "P2", "assessment": "acceptable", "reason": "the caller discards it"}]})]
    adapter, client, context = _review(tmp_path, files, [approve], probes)
    verdict = adapter.review(context, Candidate(files, "d", "s"))
    assert verdict.approved and verdict.status == "verified_correct"
    prompt = json.dumps(client.prompts[0])
    assert "settled (no answer needed)" in prompt and "FAULT PROBES TO ANSWER" in prompt
    request = prompt.split("FAULT PROBES TO ANSWER", 1)[1]
    assert "[P2]" in request and "[P1]" not in request


def test_a_review_without_a_verdict_or_without_its_evidence_decides_nothing(tmp_path):
    files = {"pkg/t.py": TABLE_FIXED.replace("self.next_id = None\n", "self.next_id = 0\n")}
    adapter, client, context = _review(tmp_path / "a", files, ["thinking..."] * 3)
    adapter.review_limits = adapter.review_limits.__class__(
        **{**adapter.review_limits.__dict__, "max_steps": 2})
    with pytest.raises(RuntimeError, match="Review timed_out"):
        adapter.review(context, Candidate(files, "d", "s"))
    adapter, client, context = _review(tmp_path / "b", files, [], gate=False)
    with pytest.raises(RuntimeError, match="insufficient_evidence"):
        adapter.review(context, Candidate(files, "d", "s"))
    assert client.calls == 0


def test_a_planned_item_is_reviewed_against_the_operators_requirements(tmp_path):
    files = {"pkg/t.py": TABLE_FIXED.replace("self.next_id = None\n", "self.next_id = 0\n")}
    record = {"provenance": "planned", "requirements": "Truncate must restart ids at 1."}
    adapter, client, context = _review(tmp_path, files, [[("submit_review",
                                                           {"approved": True})]],
                                       record=record)  # fmt: skip
    assert adapter.review(context, Candidate(files, "d", "s")).approved
    prompt = json.dumps(client.prompts[0])
    assert "OPERATOR REQUIREMENTS (the authority" in prompt
    assert "Truncate must restart ids at 1." in prompt


def test_receivers_with_a_stated_class_and_own_constructors_are_resolved():
    src = '''class Store:
    def __init__(self):
        self.items = []

    def put(self, x):
        self.items.append(x)

    def copy(self):
        return self.__class__()

    def clone(self):
        return type(self)()


class Box:
    def __init__(self):
        self.store = Store()

    def add(self, x, other: "Store", maybe: "Store | None" = None):
        self.store.put(x)
        other.put(x)
        fresh = Store()
        fresh.put(x)
        self.store.copy()
        self.store.clone()
'''
    c = Classifier({"m.py": src})
    for line in (20, 21, 23, 24, 25):
        assert c.line_reach("m.py", "Box.add", line).kind == "total", line


TX = '''class Tx:
    def __init__(self, listeners):
        self.listeners = listeners
        self.active = None

    def __exit__(self, exc_type, exc, tb):
        self.active = None
        self._commit()
        return False

    def _commit(self):
        self.state = "restored"
        for callback in self.listeners:
            callback(1)
'''


def test_a_call_site_half_state_covered_by_the_callees_own_probes_is_benign():
    """D132: the callee's raising lines were probed without a defect, and it raises nothing
    itself: a failure cannot leave it before its own handling."""
    from pipeline_agents.engineering.failurepath import assess
    from pipeline_agents.engineering.faultprobe import ProbeFinding

    files = {"pkg/tx.py": TX}
    line = _line(TX, "self._commit()")

    def finding():
        return ProbeFinding("P1", "partial", "pkg/tx.py::Tx.__exit__", line, "self._commit()",
                            "", "t", "self.state not applied", roots=("self",))

    probed = ["pkg/tx.py::Tx.__exit__", "pkg/tx.py::Tx._commit"]
    [plain] = assess([finding()], files)
    assert plain.verdict == "defect"  # without the report's coverage: unchanged
    [covered] = assess([finding()], files, probed=probed)
    assert covered.verdict == "benign" and "covered by the callee's own probes" in covered.why
    # the callee was not probed (or the report was truncated): unchanged
    [unprobed] = assess([finding()], files, probed=["pkg/tx.py::Tx.__exit__"])
    assert unprobed.verdict == "defect"
    # the callee has its own defect: the call-site finding stays a defect
    own = ProbeFinding("P2", "partial", "pkg/tx.py::Tx._commit", _line(TX, "callback(1)"),
                       "callback(1)", "", "t", "half", roots=("self",))
    site, _ = assess([finding(), own], files, probed=probed)
    assert site.verdict == "defect"
    # the callee raises explicitly: not covered by line probes
    raising = {"pkg/tx.py": TX.replace('        self.state = "restored"\n',
                                       '        self.state = "restored"\n'
                                       '        raise ValueError("x")\n')}
    [explicit] = assess([finding()], raising, probed=probed)
    assert explicit.verdict == "defect"


def test_a_half_state_after_a_handler_that_recovers_and_reraises_is_the_reviewers_call():
    """D142: `except BaseException: self._rollback(); raise` establishes the failure state on
    purpose (a rollback to before the operation); the probe cannot judge it; still a defect
    without such a handler, or with a narrow one."""
    from pipeline_agents.engineering.failurepath import assess
    from pipeline_agents.engineering.faultprobe import ProbeFinding

    handled = (
        "class T:\n"
        "    def commit(self):\n"
        "        try:\n"
        "            self._storage.write(self._data)\n"
        "        except BaseException:\n"
        "            self._rollback()\n"
        "            raise\n"
        "        self._listeners = []\n"
    )
    narrow = handled.replace("except BaseException", "except ValueError")
    bare = handled.replace("            self._rollback()\n", "")

    def verdict(src):
        f = ProbeFinding("P1", "partial", "t.py::T.commit", 4, "", "RuntimeError", "t", "d",
                         roots=("self",))
        return assess([f], {"t.py": src})[0]

    out = verdict(handled)
    assert out.reach == "raises" and out.verdict == "open" and "D142" in out.why
    assert verdict(narrow).verdict == "defect"
    assert verdict(bare).verdict == "defect"  # re-raise without recovery: nothing restored


def test_a_container_subclass_constructor_and_its_super_calls_are_total():
    """D143: `class _DeferredList(list)` whose __init__ calls super().__init__ builds a value."""
    from pipeline_agents.engineering.failurepath import assess
    from pipeline_agents.engineering.faultprobe import ProbeFinding

    src = (
        "class _Deferred(list):\n"
        "    def __init__(self, initial):\n"
        "        super().__init__(initial)\n"
        "        self.deferred = []\n"
        "\n"
        "    def remove(self, value):\n"
        "        super().remove(value)\n"
        "\n"
        "\n"
        "class T:\n"
        "    def enter(self):\n"
        "        self._a = 1\n"
        "        self._listeners = _Deferred(list(self._listeners))\n"
        "        self._b = 2\n"
        "\n"
        "    def drop(self, x):\n"
        "        self._a = 1\n"
        "        self._listeners.remove(x)\n"
    )

    def finding(qual, line):
        f = ProbeFinding("P1", "partial", f"t.py::{qual}", line, "", "RuntimeError", "t", "d",
                         roots=("self",))
        return assess([f], {"t.py": src})[0]

    assert finding("T.enter", 13).verdict == "benign"
    # list.remove raises ValueError by contract: still not total
    assert finding("_Deferred.remove", 7).verdict != "benign"


TX_HANDLED = '''class Tx:
    def __init__(self, listeners, storage):
        self.listeners, self.storage = listeners, storage
        self.active = None

    def __exit__(self, exc_type, exc, tb):
        self.active = None
        self._commit()
        return False

    def _commit(self):
        try:
            self.storage.write(1)
        except BaseException:
            self._rollback()
            raise
        for callback in self.listeners:
            callback(1)

    def _rollback(self):
        self.state = "old"
'''


def test_a_callee_whose_open_finding_a_review_accepted_covers_the_call_site():
    """D132 with D98 (2026-11-16, TinyDB verification): the callee's only open finding (a
    storage write handled by rollback and re-raise) was judged acceptable by the approving
    review; the call-site finding at `self._commit()` is then covered."""
    from pipeline_agents.engineering.failurepath import assess
    from pipeline_agents.engineering.faultprobe import ProbeFinding, signature

    files = {"pkg/tx.py": TX_HANDLED}
    probed = ["pkg/tx.py::Tx.__exit__", "pkg/tx.py::Tx._commit"]

    def findings():
        site = ProbeFinding("P1", "partial", "pkg/tx.py::Tx.__exit__",
                            _line(TX_HANDLED, "self._commit()"), "self._commit()", "", "t",
                            "storage not written", roots=("self",))
        write = ProbeFinding("P2", "partial", "pkg/tx.py::Tx._commit",
                             _line(TX_HANDLED, "self.storage.write(1)"),
                             "self.storage.write(1)", "RuntimeError", "t", "rolled back",
                             roots=("self",))
        return site, write

    site, write = assess(list(findings()), files, probed=probed)
    assert write.verdict == "open" and site.verdict == "defect"  # undecided callee
    site, write = assess(list(findings()), files, probed=probed,
                         accepted={signature(findings()[1])})
    assert write.verdict == "open"  # still the reviewer's (accepted) decision
    assert site.verdict == "benign" and "D132" in site.why


def test_a_planned_item_is_reviewed_with_the_plan_around_it(tmp_path):
    """D264 (live 11-23/24: tinydb-snapshot-diff parked; its module item was rejected every attempt
    for not exporting from tinydb/__init__.py, the next item's job, because the reviewer saw the
    operator's requirements but not the plan that divides them)."""
    files = {"pkg/t.py": TABLE_FIXED.replace("self.next_id = None\n", "self.next_id = 0\n")}
    plan = ("- snapshot-module  <- THIS ITEM [submitted] Add snapshot.py; scope: "
            "tinydb/snapshot.py\n- snapshot-export [proposed] Export from the package; scope: "
            "tinydb/__init__.py; after snapshot-module")
    record = {"provenance": "planned", "requirements": "6. Both are exported from tinydb.",
              "plan": plan}
    adapter, client, context = _review(tmp_path, files, [[("submit_review",
                                                           {"approved": True})]],
                                       record=record)  # fmt: skip
    assert adapter.review(context, Candidate(files, "d", "s")).approved
    prompt = json.dumps(client.prompts[0])
    assert "THE PLAN AROUND THIS ITEM" in prompt and "snapshot-export" in prompt
    assert "another item" in prompt


def test_the_objectives_store_outlines_the_plan_around_an_item(tmp_path):
    from pipeline_agents.engineering.objectives import Objectives

    obj = Objectives(tmp_path / "objectives.db")
    obj.create("o", "t")
    obj.add_item("o", "mod", "Add the module", "feature",
                 {"objective": "x", "scope": ["pkg/m.py"], "checks": ["true"]})
    obj.add_item("o", "exp", "Export it", "feature",
                 {"objective": "y", "scope": ["pkg/__init__.py"], "checks": ["true"]},
                 deps=["mod"])
    text = obj.plan_outline("o", "mod")
    assert "mod  <- THIS ITEM" in text and "pkg/__init__.py" in text and "after mod" in text
    assert obj.plan_outline("o", "mod") .count("\n") == 1
    obj.close()
