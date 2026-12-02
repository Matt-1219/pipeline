"""Disputes of planned tests (D94).

A planned item carries tests a planner model wrote. They can be wrong: on 2026-11-13 one
item's tests required fail-open code (the implementer complied, and the defect reached main)
and another read a storage counter on an object the item's own design replaces. Until now an
implementer could only satisfy a planned test, however wrong.

The dispute path, inside the existing planning, session and gate architecture:

- **Who may dispute what.** The implementer of a *planned* item (record provenance
  ``planned``) may dispute one of the item's visible planned tests: not the generated
  interface-contract tests, not the planner's holdout, never the operator's goal tests (they
  are not item checks at all and still decide ``driver verify``). Not before it has a change
  and has run the tests on it, and only a test that fails on that change: the platform
  attaches the executed outcome and failure output; the implementer adds its claim.
- **Who decides.** A fresh-context 27B adjudicator that wrote neither the test nor the
  change (``AdjudicationSession``). It reads the repository with the change applied, can run
  its own tests against the base or the change, and either upholds the test (its explanation
  becomes the implementer's feedback; the attempt is charged) or amends that one function.
- **What an amendment must satisfy (deterministic, ``validate_amendment``).** Same test name,
  the rest of the checks byte-identical (holdout included), at least one assertion, different
  from the original, and it still fails on the base tree (it tests the new behaviour). Whether
  it passes on the disputed change is recorded as information, never required.
- **Provenance.** The store keeps the original and the replacement source, the claim, the
  executed evidence and the adjudication (``Store.amend_checks``); the attempt that found a
  defective specification is not charged; amendments are bounded per task. The reviewer is
  told about the amendment.
"""

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..context_pack import HIDDEN_MARKER
from ..durable import atomic_json
from .testrun import compact_output
from .toolloop import Limits, Tool, ToolResult

DISPUTE_PREFIX = "Test dispute"
AMENDED_PREFIX = "Planned test amended"
MAX_DISPUTES = 2  # per task: after two disputes the tool is no longer offered
CONTRACT_TEST = re.compile(r"^test_pipeline_contract_\d+$")

ADJUDICATION_LIMITS = Limits(max_steps=16, max_seconds=1500, max_tokens=6144, call_timeout=900,
                             final_tool="decide")  # fmt: skip

ADJUDICATOR_SYSTEM = """You are an independent adjudicator of a dispute about one planned \
acceptance test of a Python repository. A planner (another model) wrote the task and its \
tests. An implementer (another model) says this test is wrong. You wrote neither, and you do \
not see the implementer's reasoning beyond its claim. The implementer is an interested party: \
its change fails this test.

Decide whether the TEST is a correct, satisfiable specification of the task, judged against \
the task text and the repository; not whether the implementer's change is good.

The test is wrong when it contradicts the task text or another planned test; relies on \
something the task's own design replaces or removes; asserts behaviour that is impossible or \
nondeterministic; or checks an incidental detail (an exact message, a private attribute) \
that the task does not specify. The test is right when a correct implementation of the task \
passes it, even if this implementer's change does not: then uphold it and say concretely what \
a correct implementation does.

To amend, give the replacement source of the same test function (same name, written at \
column 0, with any imports it needs inside the function). It must test the same requirement \
correctly, keep every assertion that was right, add no new requirement, and still fail on \
the base repository (where the feature does not exist). Make the smallest correction. Never \
weaken a test to fit the implementer's change and never drop the requirement.

When the defect is not in the test function but in a helper function or fixture of the test \
module that it uses (a shared setup that contradicts the task, for example one that performs \
an operation the task forbids before the asserted step), amend that helper instead: name it \
in replaces and give its whole new source. Every test that uses the helper must still fail on \
the base repository.

When the task wraps, defers, batches, buffers or replays behaviour the repository already \
has (a transaction, a cache, a retry, deferred events), what the existing code does without \
the new feature is the reference for what the test may expect afterwards: run the same \
operations without the feature on the base repository and compare the values, counts and \
orders the test asserts; a test expecting something else is wrong unless the task says so.

Verify before deciding: view the code, and use run_tests with a short test file of your own \
against the base or against the change. Finish with decide."""


# D107: the same adjudicator at plan time, before any implementation exists. The claim is the
# platform's executed premise check, not an implementer's.
PLAN_ADJUDICATOR_SYSTEM = """You are an independent adjudicator of one planned acceptance \
test of a Python repository, before anyone implements the task. A planner (another model) \
wrote the task and its tests. The platform executed the test's statements about the EXISTING \
code on the unchanged repository and found a premise that looks wrong: an exception raised by \
existing code, or an order the existing code does not produce. You wrote neither the task \
nor the test.

Decide whether the TEST is a correct, satisfiable specification of the task, judged against \
the operator's goal, the task text and the repository as it is. The platform's evidence shows \
what the existing code does; it cannot tell whether the task deliberately changes that \
behaviour. Uphold the test when a correct implementation of the task passes it (the task \
changes that behaviour on purpose, or the evidence does not apply), and say why. Amend it when \
it relies on behaviour the existing code does not have and the task does not ask to change: \
an API used in a way the code rejects, an order or value the code does not produce, an \
incidental detail the task does not specify.

To amend, give the replacement source of the same test function (same name, written at \
column 0, with any imports it needs inside the function). It must test the same requirement \
correctly, keep every assertion that was right, add no new requirement, and still fail on \
the base repository (where the feature does not exist). Make the smallest correction; never \
drop the requirement.

When the wrong premise is in a helper function or fixture of the test module that the test \
uses, amend that helper instead (name it in replaces); every test that uses it must still fail \
on the base repository.

When the task wraps, defers, batches, buffers or replays behaviour the repository already \
has (a transaction, a cache, a retry, deferred events), what the existing code does without \
the new feature is the reference for what the test may expect afterwards: run the same \
operations without the feature on the base repository and compare the values, counts and \
orders the test asserts; a test expecting something else is wrong unless the task says so.

Verify before deciding: view the code, and use run_tests with a short test file of your own \
against the base repository. Finish with decide."""


# ---------------------------------------------------------------- test source handling
def split_checks(checks: str) -> tuple[str, str]:
    """(visible part, hidden rest including the marker): only the visible part is ever
    disputed or amended; the rest is carried through byte for byte."""
    head, sep, tail = (checks or "").partition(HIDDEN_MARKER)
    return head, (sep + tail if sep else "")


def check_units(source: str) -> dict:
    """Test functions of a pytest/unittest source: name -> (first line, last line) of the
    function with its decorators. Module-level ``test_*`` and methods ``Class.test_*``."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    out = {}

    def span(node):
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        return first, node.end_lineno

    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        if isinstance(node, funcs) and node.name.startswith("test"):
            out[node.name] = span(node)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, funcs) and sub.name.startswith("test"):
                    out[f"{node.name}.{sub.name}"] = span(sub)
    return out


def helper_units(source: str) -> dict:
    """D156: module-level functions of the checks that are not tests (setup helpers and
    pytest fixtures): name -> (first line, last line) with decorators."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                not node.name.startswith("test")):  # fmt: skip
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out[node.name] = (first, node.end_lineno)
    return out


def _all_units(source: str) -> dict:
    return {**helper_units(source), **check_units(source)}


def _function(source: str, name: str):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    short = name.split(".")[-1]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == short:
            return node
    return None


def helpers_used(checks: str, test: str) -> list[str]:
    """D156: the helpers a test uses, directly or through other helpers (names it loads and
    fixture parameters), in first-use order."""
    visible, _ = split_checks(checks)
    helpers = helper_units(visible)
    seen, todo = [], [test]
    while todo:
        node = _function(visible, todo.pop(0))
        if node is None:
            continue
        names = [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]
        names += [a.arg for a in node.args.args]
        for name in names:
            if name in helpers and name not in seen and name != node.name:
                seen.append(name)
                todo.append(name)
    return seen


def tests_using(checks: str, helper: str) -> list[str]:
    """D156: the visible planned tests that use ``helper`` (directly or transitively)."""
    return [t for t in disputable_tests(checks) if helper in helpers_used(checks, t)]


def disputable_tests(checks: str) -> tuple:
    """The visible planned tests an implementer may dispute (never contract tests)."""
    visible, _ = split_checks(checks)
    return tuple(n for n in check_units(visible) if not CONTRACT_TEST.match(n.split(".")[-1]))


def check_source(checks: str, name: str) -> str:
    """The source of test ``name`` in the visible checks; "" when there is no such test
    (2026-11-16: a premise signal for a test file that fails to collect names the file,
    ``checks/test_plan_item.py``, and the planner's submit_plan failed on a KeyError three
    times running)."""
    visible, _ = split_checks(checks)
    span = check_units(visible).get(name)
    if span is None:
        return ""
    first, last = span
    return "\n".join(visible.splitlines()[first - 1:last])


def unit_source(checks: str, name: str) -> str:
    """The source of test or helper ``name`` in the visible checks ("" when absent)."""
    visible, _ = split_checks(checks)
    span = _all_units(visible).get(name)
    if span is None:
        return ""
    first, last = span
    return "\n".join(visible.splitlines()[first - 1:last])


def check_id_matches(test_id: str, name: str) -> bool:
    """A reported acceptance id (``checks/f.py::Class::test[param]``) names test ``name``."""
    if not test_id.startswith("checks/"):
        return False
    bare = re.sub(r"\[.*\]$", "", test_id)
    return bare.endswith("::" + name.replace(".", "::"))


def has_assertion(node) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assert):
            return True
        if isinstance(sub, ast.Call):
            f = sub.func
            attr = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if attr.startswith("assert") or attr in ("raises", "fail"):
                return True
    return False


def replace_test(checks: str, name: str, replacement: str) -> str:
    """The checks with test ``name`` replaced by ``replacement`` (one function definition,
    written at column 0; indented to the method's level for ``Class.test``). Raises
    ValueError when the replacement is not exactly one function of that name."""
    visible, hidden = split_checks(checks)
    units = _all_units(visible)  # D156: a helper of the checks may be replaced too
    if name not in units:
        raise ValueError(f"no planned test or helper {name!r}")
    helper = name not in check_units(visible)
    short = name.split(".")[-1]
    try:
        tree = ast.parse(replacement.strip("\n"))
    except SyntaxError as exc:
        raise ValueError(f"the replacement does not parse: {exc.msg} (line {exc.lineno})") from None
    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    others = [n for n in tree.body if n not in defs]
    if len(defs) != 1 or defs[0].name != short or others:
        raise ValueError(f"the replacement must be exactly one function named {short!r} "
                         "(imports it needs go inside the function)")
    if not helper and not has_assertion(defs[0]):
        raise ValueError("the replacement asserts nothing")
    lines = visible.splitlines()
    first, last = units[name]
    indent = re.match(r"\s*", lines[first - 1]).group(0)
    new = [(indent + line) if line.strip() else "" for line in
           replacement.strip("\n").splitlines()]  # fmt: skip
    text = "\n".join(lines[:first - 1] + new + lines[last:])
    if visible.endswith("\n"):
        text += "\n"
    if name not in _all_units(text):
        raise ValueError("the amended checks do not parse")
    return text + hidden


def validate_amendment(original: str, amended: str, name: str) -> list[str]:
    """Problems of an amendment, besides the base-tree run (done by the caller): every other
    test byte-identical, the hidden part untouched, the test itself changed."""
    problems = []
    v0, h0 = split_checks(original)
    v1, h1 = split_checks(amended)
    if h0 != h1:
        problems.append("the hidden part of the checks changed")
    if set(check_units(v0)) != set(check_units(v1)):
        problems.append(f"the set of tests changed: "
                        f"{sorted(set(check_units(v0)) ^ set(check_units(v1)))}")
        return problems
    u0, u1 = _all_units(v0), _all_units(v1)  # D156: the target may be a helper
    if set(u0) != set(u1) or name not in u0:
        problems.append(f"the set of helpers changed: {sorted(set(u0) ^ set(u1))}")
        return problems
    if unit_source(original, name) == unit_source(amended, name):
        problems.append("the replacement is identical to the original "
                        + ("test" if name in check_units(v0) else "helper"))

    def without(text, units):
        first, last = units[name]
        lines = text.splitlines()
        return lines[:first - 1] + lines[last:]

    if without(v0, u0) != without(v1, u1):
        problems.append("text outside the disputed test changed")
    return problems


# ---------------------------------------------------------------- the adjudication session
@dataclass
class Dispute:
    test: str
    reason: str
    evidence: str
    outcome: str = ""  # the disputed test's executed outcome on the change
    output: str = ""  # its failure output (excerpt)

    def as_record(self):
        return {"test": self.test, "reason": self.reason, "evidence": self.evidence,
                "outcome": self.outcome, "output": self.output}  # fmt: skip


@dataclass
class Adjudication:
    verdict: str  # uphold | amend | none (the session ended without a decision)
    rationale: str = ""
    replacement: str = ""
    checks: str = ""  # the amended checks (amend only, after validation)
    problems: list = field(default_factory=list)  # why a proposed amendment was refused
    base_outcome: str = ""  # the amended test on the base tree
    change_outcome: str = ""  # the amended test on the disputed change (information)
    session: str = ""
    guard: bool = False  # D146: a plan-time amendment kept as a guard of existing behaviour
    target: str = ""  # D156: the function replaced (the disputed test, or a helper it uses)

    def as_record(self):
        return {k: getattr(self, k) for k in ("verdict", "rationale", "replacement", "problems",
                                               "base_outcome", "change_outcome", "session",
                                               "guard", "target")}


def _outcome(report, name):
    """The test's outcome; for a parametrized test the worst of its cases. D129: when the
    acceptance file itself failed to collect (it imports a module the change creates, as most
    planned test files do), every test in it errors: "error", not "missing" (live
    2026-11-15, a correct amendment of tx-core's tests was refused as "did not run on the base
    tree" for this reason, while the plan check counts the same run as failing, as it must)."""
    found = [o for t, o in report.outcomes.items() if check_id_matches(t, name)]
    if not found:
        collected = [o for t, o in report.outcomes.items()
                     if t.startswith("checks/") and "::" not in t]  # fmt: skip
        if "error" in collected:
            return "error"
        return "missing"
    return next((o for o in ("error", "fail") if o in found), found[0])


def objective_base_outcome(tests, outcome, commit, feature_base, amended_checks, name):
    """D141: an amended test that passes on the item's base may test behaviour a prerequisite
    item already delivered (live 2026-11-16: `tx-events`' amended events test passed on main
    after `tx-wire` was integrated and was refused as "no longer tests the new behaviour",
    which blocked the task). It must fail where the objective was planned (``feature_base``,
    the item's ``planned_at``); the outcome says so when it does."""
    if outcome != "pass" or not feature_base or feature_base == commit:
        return outcome
    report = tests.run(feature_base, {}, [],
                       {"test_acceptance.py": split_checks(amended_checks)[0]})  # fmt: skip
    there = _outcome(report, name)
    if there in ("fail", "error"):
        return (f"pass on the item's base (a prerequisite delivered it); {there} where the "
                "objective was planned")
    return outcome


def execute_amendment(tests, commit, overlay, amended_checks, name):
    """Run the amended checks on the base and on the change: (base outcome, change outcome)."""
    checks = {"test_acceptance.py": split_checks(amended_checks)[0]}
    base = tests.run(commit, {}, [], checks)
    change = tests.run(commit, overlay, [], checks)
    return _outcome(base, name), _outcome(change, name)


def compiles(source: str) -> bool:
    try:
        compile(source, "<checks>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError):
        return False
    return True


def compile_repair(original: str, amended: str) -> bool:
    """D160: the visible checks did not compile and the amended ones do."""
    return not compiles(split_checks(original)[0]) and compiles(split_checks(amended)[0])


def still_fails_on_base(tests, commit, amended: str) -> bool:
    """D160: some visible test of the amended checks fails on the base (the item still tests
    new behaviour)."""
    report = tests.run(commit, {}, [], {"test_acceptance.py": split_checks(amended)[0]})
    own = [o for t, o in report.outcomes.items() if t.startswith("checks/") and "::" in t]
    return report.reported and any(o in ("fail", "error") for o in own)


def base_passes(outcome: str) -> bool:
    """The amended checks pass on the base where they must fail: "pass", or (D156) "pass
    (<test>, which uses <helper>)". D141's "pass on the item's base ...; fail where the
    objective was planned" is not one."""
    return outcome == "pass" or outcome.startswith("pass (")


def amendment_outcomes(tests, commit, overlay, amended, test, target, feature_base=None):
    """(base outcome, change outcome) of an amendment of ``target``: the disputed ``test``
    itself, or (D156) a helper it uses. For a helper, every test that uses it must still
    fail where the objective was planned: the base outcome is "pass" (naming the test) if
    one of them passes there, else the disputed test's outcome."""
    base, change = execute_amendment(tests, commit, overlay, amended, test)
    base = objective_base_outcome(tests, base, commit, feature_base, amended, test)
    if target == test or base_passes(base) or base == "missing":
        return base, change
    report = tests.run(commit, {}, [], {"test_acceptance.py": split_checks(amended)[0]})
    for user in tests_using(amended, target):
        there = objective_base_outcome(tests, _outcome(report, user), commit, feature_base,
                                       amended, user)  # fmt: skip
        if there == "pass":
            return f"pass ({user}, which uses {target})", change
    return base, change


class AdjudicationSession:
    """Fresh-context 27B session deciding one dispute (built on the review session's tools)."""

    MAX_TEST_RUNS = 4

    def __init__(self, workspace, client, log: Path, task_text: str, checks: str,
                 dispute: Dispute, diff: str, tests=None, commit=None, limits=None,
                 stage="dispute", requirements=""):  # fmt: skip
        from .session import _Session

        self.stage, self.requirements = stage, requirements

        self._s = _Session(workspace, client, log, tests, limits or ADJUDICATION_LIMITS)
        self.ws, self.log, self.tests = workspace, Path(log), tests
        self.task_text, self.checks, self.dispute, self.diff = task_text, checks, dispute, diff
        self.commit = commit or workspace.base_commit
        self.overlay = workspace.changed()

    def request(self) -> str:
        d = self.dispute
        visible, _ = split_checks(self.checks)
        others = visible if len(visible) <= 5000 else visible[:5000] + "\n...[truncated]..."
        if self.stage == "plan":
            parts = []
            if self.requirements.strip():
                parts.append("THE OPERATOR'S GOAL (the authority)\n"
                             + self.requirements.strip()[:4000])  # fmt: skip
            return "\n\n".join(parts + [
                "THE TASK (written by the planner)\n" + self.task_text.strip()[:5000],
                f"THE TEST IN QUESTION: {d.test}\n" + check_source(self.checks, d.test),
                "ALL PLANNED TESTS OF THE TASK\n" + others,
                "THE PLATFORM'S PREMISE CHECK (executed on the unchanged repository)\n"
                + d.reason.strip()[:2500]
                + ("\n" + d.evidence.strip()[:2500] if d.evidence.strip() else ""),
                "Nothing has been implemented yet: your workspace is the unchanged repository "
                "(run_tests on='base')."])  # fmt: skip
        diff = self.diff if len(self.diff) <= 8000 else self.diff[:8000] + "\n...[truncated]..."
        return "\n\n".join([
            "THE TASK (written by the planner)\n" + self.task_text.strip()[:5000],
            f"THE DISPUTED TEST: {d.test}\n" + check_source(self.checks, d.test),
            "ALL PLANNED TESTS OF THE TASK (the disputed one included)\n" + others,
            "THE IMPLEMENTER'S CLAIM (an interested party)\n" + d.reason.strip()[:2500]
            + ("\nIts evidence: " + d.evidence.strip()[:2500] if d.evidence.strip() else ""),
            f"EXECUTED: the disputed test on the implementer's change: {d.outcome}\n"
            + compact_output(d.output, 2500),
            "THE IMPLEMENTER'S CHANGE (applied in your workspace; the base is the repository "
            "without it)\n" + diff])  # fmt: skip

    def _run_tests(self, test_source, on="change"):
        state = self._s.state
        if self.tests is None:
            return ToolResult("No test sandbox is available.", error=True)
        if state["test_runs"] >= self.MAX_TEST_RUNS:
            return ToolResult("Your test runs are used; decide.", error=True)
        if not test_source.strip():
            return ToolResult("test_source is empty.", error=True)
        if on not in ("base", "change"):
            return ToolResult("on is 'base' or 'change'.", error=True)
        state["test_runs"] += 1
        report = self.tests.run(self.commit, self.overlay if on == "change" else {}, [],
                                {"test_adjudication.py": test_source})  # fmt: skip
        atomic_json(self.log / f"adjudication-test-{state['test_runs']:02d}.json",
                    {"on": on, "test_source": test_source, **report.as_record()})
        return ToolResult(f"[{on}] " + report.summary() + "\n"
                          + compact_output(report.output, 3000), error=not report.ok)

    def _decide(self, verdict, rationale, replacement="", replaces=""):
        if verdict not in ("uphold", "amend") or not str(rationale).strip():
            return ToolResult("decide needs verdict (uphold or amend) and a rationale.",
                              error=True)  # fmt: skip
        target = (replaces or "").strip() or self.dispute.test
        if verdict == "amend":
            allowed = [self.dispute.test] + helpers_used(self.checks, self.dispute.test)
            if target not in allowed:
                return ToolResult(f"replaces must be the disputed test or a helper it uses: "
                                  f"{', '.join(allowed)}.", error=True)  # fmt: skip
            try:
                replace_test(self.checks, target, replacement or "")
            except ValueError as exc:
                return ToolResult(f"The replacement is not usable: {exc}. Fix it, or uphold.",
                                  error=True)  # fmt: skip
        return ToolResult("Decision recorded.", finish={
            "verdict": verdict, "rationale": str(rationale).strip()[:3000],
            "replacement": (replacement or "") if verdict == "amend" else "",
            "target": target if verdict == "amend" else ""})

    def tools(self):
        string = {"type": "string"}
        schema = {"type": "object", "required": ["test_source"], "properties": {
            "test_source": string, "on": {"type": "string", "enum": ["base", "change"]}}}
        decide = {"type": "object", "required": ["verdict", "rationale"], "properties": {
            "verdict": {"type": "string", "enum": ["uphold", "amend"]}, "rationale": string,
            "replacement": {**string, "description": "amend only: the whole new function "
                            "(the one named in replaces), same name, at column 0"},
            "replaces": {**string, "description": "amend only: the function you replace: the "
                         "test in question (the default) or a helper function or fixture of "
                         "the test module that it uses, when the defect is there"}}}  # fmt: skip
        return [
            *self._s.navigation_tools(),
            Tool("run_tests", "Run a short test file of your own (pytest or unittest style) "
                 "against the base repository (on='base') or with the implementer's change "
                 "applied (on='change', the default).", schema,
                 self._s._guard(lambda test_source, on="change": self._run_tests(test_source,
                                                                                 on))),
            Tool("decide", "Your decision: uphold the test, or amend it with replacement "
                 "source for the same function.", decide,
                 self._s._guard(lambda verdict, rationale, replacement="", replaces="":
                                self._decide(verdict, rationale, replacement, replaces))),
        ]  # fmt: skip

    def run(self) -> dict | None:
        footer = lambda: f"your test runs: {self._s.state['test_runs']} of {self.MAX_TEST_RUNS}"  # noqa: E731
        system = PLAN_ADJUDICATOR_SYSTEM if self.stage == "plan" else ADJUDICATOR_SYSTEM
        loop = self._s._loop(system, self.request(), self.tools(), footer)
        if not (self.log / "task.md").exists():  # a resumed session keeps the task it
            (self.log / "task.md").write_text(loop.task)  # started with (its record)
        outcome = loop.run()
        result = outcome.result if outcome.status == "finished" else None
        atomic_json(self.log / "result.json", {"status": outcome.status, "decision": result,
                                               "outcome": outcome.as_record()})  # fmt: skip
        return result


def adjudicate(workspace, client, log: Path, task_text: str, checks: str, dispute: Dispute,
               diff: str, tests, commit, stage="dispute", requirements="",
               validate=None, feature_base=None, guard_ok=None) -> Adjudication:  # fmt: skip
    """Run the adjudication and validate an amendment deterministically. An amendment that
    fails validation is not applied: the test stands (fail closed) and the reasons are kept.
    ``validate(amended_checks)`` returns further problems (D107: the premise must be gone).

    ``guard_ok(amended_checks)`` (D146, plan time only): an amended test that passes on the
    base is accepted when this returns True (the item's tests as amended still fail on the
    base, so the item still tests new behaviour); the test is then a guard of existing
    behaviour. 2026-11-16 (TinyDB replan 2): the corrected form of a test that built TinyDB
    with a storage *instance* passed on the base (one write per commit already held), the
    amendment was refused, and the never-passable original stayed in the item. During
    implementation (``guard_ok`` None) a base-passing amendment is still refused: there an
    implementer's dispute must not turn a test into one the base already satisfies."""
    session = AdjudicationSession(workspace, client, log, task_text, checks, dispute, diff,
                                  tests, commit, stage=stage,
                                  requirements=requirements)  # fmt: skip
    decision = session.run()

    def record(result):
        atomic_json(Path(log) / "adjudication.json", {**result.as_record(),
                                                       "dispute": dispute.as_record()})
        return result

    if not decision:
        return record(Adjudication("none", "the adjudicator ended without a decision",
                                   session=Path(log).name))  # fmt: skip
    result = Adjudication(decision["verdict"], decision["rationale"], decision["replacement"],
                          session=Path(log).name,
                          target=decision.get("target") or "")  # fmt: skip
    if result.verdict != "amend":
        return record(result)
    target = result.target or dispute.test
    try:
        if target not in [dispute.test] + helpers_used(checks, dispute.test):
            raise ValueError(f"{target!r} is neither the disputed test nor a helper it uses")
        amended = replace_test(checks, target, result.replacement)
    except ValueError as exc:
        result.problems = [str(exc)]
    else:
        result.problems = validate_amendment(checks, amended, target)
        if not result.problems and tests is not None:
            result.base_outcome, result.change_outcome = amendment_outcomes(
                tests, commit, workspace.changed(), amended, dispute.test, target,
                feature_base)  # fmt: skip
            if base_passes(result.base_outcome):
                if guard_ok is not None and guard_ok(amended):
                    result.guard = True
                elif compile_repair(checks, amended) and still_fails_on_base(tests, commit,
                                                                            amended):
                    # D160: the planned file did not compile, so no test in it could ever
                    # pass; an amendment that makes it compile is kept as a guard of existing
                    # behaviour when the item's tests as amended still fail on the base
                    result.guard = True
                else:
                    result.problems.append("the amended test passes on the base tree: it no "
                                           "longer tests the new behaviour")
            elif result.base_outcome == "missing":
                result.problems.append("the amended test did not run on the base tree")
        if not result.problems and validate is not None:
            result.problems += list(validate(amended))
        if not result.problems:
            result.checks = amended
    if result.problems:
        result.verdict = "amend_refused"
    return record(result)


def dispute_feedback(dispute: Dispute, result: Adjudication) -> str:
    """The implementer's feedback when its dispute does not change the test."""
    head = f"{DISPUTE_PREFIX} of {dispute.test} not accepted"
    if result.verdict == "uphold":
        return (f"{head}: an independent adjudicator upheld the test. Its reasoning: "
                f"{result.rationale[:1200]} Make the test pass; it is not wrong.")
    if result.verdict == "amend_refused":
        return (f"{head}: the adjudicator proposed an amendment the platform refused "
                f"({'; '.join(result.problems)[:600]}); the test stands as planned.")
    return f"{head}: no decision was reached ({result.rationale}); the test stands as planned."


def amendment_feedback(dispute: Dispute, result: Adjudication) -> str:
    target = result.target or dispute.test
    what = (dispute.test if target == dispute.test else
            f"{target} (a helper used by {', '.join(tests_using(result.checks, target))})")
    return (f"{AMENDED_PREFIX}: {what} was amended after your dispute by an "
            f"independent adjudicator. Reason: {result.rationale[:1000]}\nIt now "
            f"reads:\n{unit_source(result.checks, target)[:2500]}")


def dispute_record(dispute: Dispute, result: Adjudication, original: str) -> dict:
    target = result.target or dispute.test
    return {"test": dispute.test, "target": target, "dispute": dispute.as_record(),
            "adjudication": result.as_record(),
            "original": unit_source(original, target),
            "replacement": unit_source(result.checks, target) if result.checks else ""}


def disputes_used(feedback) -> int:
    return sum(1 for f in feedback or () if str(f).startswith(
        (DISPUTE_PREFIX, AMENDED_PREFIX, "Implementation failure: " + DISPUTE_PREFIX)))

