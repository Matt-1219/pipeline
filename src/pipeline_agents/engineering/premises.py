"""Premise checks of planned tests: does a test rely on behaviour the existing code does not
have? (D107)

A planned test can be unsatisfiable by every implementation. The November 13/14
``tinydb-transactions`` replan carried three such tests, and all of them were approved by
the plan review and then cost hours of implementation sessions before the platform's
adjudicator (D100) amended two of them:

- ``test_reads_inside_block_see_pending_writes`` searched with an empty query, which
  TinyDB rejects (``RuntimeError: Empty query was evaluated``) with or without transactions;
- ``test_truncate_remove_upsert_in_transaction`` expected ``[2, 99]`` where TinyDB's
  documents come back as ``[99, 2]``;
- ``test_commit_failure_leaves_db_consistent`` passed a storage *instance* where TinyDB
  takes a class (``TypeError: 'FailingStorage' object is not callable``, raised before the
  feature is even reached) and expected a document id that was already taken.

Each of them is wrong about the *existing* code, and each is visible on the base tree once
the test's statements about existing code are executed. The checks here are executed, not
judged:

- **Causes on the base.** Every planned test fails on the base tree (a feature's tests must);
  the harness now records why (exception, innermost frame). Failing because the feature is
  missing (an ``AttributeError``/``ImportError``/``NameError`` naming something the item
  provides, or an assertion) is expected. Failing with another exception raised inside the
  repository's existing code is a premise failure (``existing-code-raises``); a missing
  third-party module is a missing dependency (the test can never run).
- **Neutralized run.** The item's new API is reduced to no-ops (a ``with`` over it becomes a
  null context, a statement that only calls it is dropped, imports of new modules are
  removed); tests that then no longer touch the new API run on the base tree. An exception
  from existing code (``neutral-raises``), or an equality assertion whose two sides hold the
  same elements in a different order (``neutral-order``), shows that the test's expectation
  about existing behaviour is wrong *whatever the feature does*; other assertion failures are
  expected (the feature changes the outcome) and are not reported.

Signals are evidence, not verdicts: the planner sees them at submit (once), and the ones it
keeps go to the independent adjudicator before the plan review (``planner.plan_goal``).
"""

import ast
import re
from dataclasses import dataclass

FEATURE_MISSING = ("AttributeError", "ImportError", "ModuleNotFoundError", "NameError")
STRENGTH = {"missing-dependency": 0, "flaky-on-base": 0, "neutral-raises": 1,
            "fault-before-feature": 1,
            "existing-code-raises": 2,
            "neutral-order": 3, "fails-on-verified-draft": 4}  # fmt: skip
NULL = "pipeline_null_context"


@dataclass
class Premise:
    test: str
    kind: str  # missing-dependency | existing-code-raises | neutral-raises | neutral-order
    evidence: str

    def render(self) -> str:
        return f"{self.test} [{self.kind}]: {self.evidence}"

    def as_record(self):
        return {"test": self.test, "kind": self.kind, "evidence": self.evidence}


# ---------------------------------------------------------------- what the item adds


def new_symbols(item: dict, files: dict) -> tuple[set, set]:
    """(names, modules) an item adds: the last name of each contract entry (``Class``,
    ``method``, ``function``) and the dotted modules of new source files in its scope."""
    names, modules = set(), set()
    for entry in item.get("provides") or ():
        path, _, sym = str(entry).partition("::")
        sym = sym.split("(", 1)[0].strip()
        if sym:
            names.add(sym.rsplit(".", 1)[-1])
            if path not in files:  # a class of a new module is new as a whole
                names.add(sym.split(".", 1)[0])
        if path.endswith(".py") and path not in files:
            modules.add(_module(path))
    for path in item.get("scope") or ():
        if path.endswith(".py") and path not in files and "test" not in path.rsplit("/", 1)[-1]:
            modules.add(_module(path))
    names.discard("__init__")
    return names, {m for m in modules if m}


def _module(path: str) -> str:
    mod = path[:-3].replace("/", ".")
    if mod.startswith("src."):
        mod = mod[4:]
    return mod[: -len(".__init__")] if mod.endswith(".__init__") else mod


def _refs(node, names, modules) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id in names:
            return True
        if isinstance(n, ast.Attribute) and n.attr in names:
            return True
        if isinstance(n, ast.ImportFrom) and (n.module or "") in modules:
            return True
        if isinstance(n, ast.ImportFrom) and any(a.name in names for a in n.names):
            return True
        if isinstance(n, ast.Import) and any(a.name in modules for a in n.names):
            return True
    return False


# ---------------------------------------------------------------- neutralization


class _Neutralize(ast.NodeTransformer):
    def __init__(self, names, modules):
        self.names, self.modules = names, modules

    def _block(self, body):
        out = []
        for stmt in body:
            new = self.visit(stmt)
            if new is None:
                continue
            out.extend(new if isinstance(new, list) else [new])
        return out or [ast.Pass()]

    def generic_visit(self, node):
        for field_name in ("body", "orelse", "finalbody"):
            block = getattr(node, field_name, None)
            if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
                setattr(node, field_name, self._block(block))
        if isinstance(node, ast.Try):
            for h in node.handlers:
                h.body = self._block(h.body)
        return node

    def visit_With(self, node):
        for item in node.items:
            if _refs(item.context_expr, self.names, self.modules):
                item.context_expr = ast.Call(ast.Name(NULL, ast.Load()), [], [])
        return self.generic_visit(node)

    def visit_Expr(self, node):
        return None if _refs(node, self.names, self.modules) else node

    def visit_Import(self, node):
        return None if _refs(node, self.names, self.modules) else node

    def visit_ImportFrom(self, node):
        if (node.module or "") in self.modules:
            return None
        kept = [a for a in node.names if (a.asname or a.name) not in self.names]
        if not kept:
            return None
        node.names = kept
        return node


def _tests(tree):
    """(name, node) of test functions: module-level ``test_*`` and ``Test*`` class methods."""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                node.name.startswith("test")):  # fmt: skip
            yield node.name, node
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                        sub.name.startswith("test")):  # fmt: skip
                    yield f"{node.name}::{sub.name}", sub


def neutralize(source: str, names: set, modules: set) -> tuple[str, list]:
    """(source with the new API reduced to no-ops, names of the tests it changed and that no
    longer touch the new API). Tests it cannot neutralize are renamed so they do not run."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "", []
    touched = {name for name, node in _tests(tree) if _refs(node, names, modules)}
    imports = {(a.asname or a.name.split(".")[0]) for n in tree.body
               if isinstance(n, ast.ImportFrom) and (n.module or "") in modules for a in n.names}
    names = set(names) | imports
    tree = _Neutralize(names, modules).visit(tree)
    kept = []
    for name, node in _tests(tree):
        if name not in touched:
            node.name = "_pipeline_unchanged_" + node.name  # its plain base run says it all
        elif _refs(node, names, modules):
            node.name = "_pipeline_not_neutralizable_" + node.name
        else:
            kept.append(name)
    tree.body.insert(0, ast.ImportFrom("contextlib", [ast.alias("nullcontext", NULL)], 0))
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n", kept


# ---------------------------------------------------------------- classification


def _test_name(test_id: str) -> str:
    """``checks/f.py::TestX::test_y[1]`` -> ``TestX::test_y``."""
    parts = test_id.split("::")[1:]
    return "::".join(parts).split("[", 1)[0] if parts else test_id


def _exception(message: str) -> str:
    head = (message or "").split(":", 1)[0].strip()
    return head.rsplit(".", 1)[-1] if re.fullmatch(r"[\w.]+", head) else ""


def _repo_file(path: str, files: dict) -> bool:
    return bool(path) and path in files and not path.startswith("checks/")


def _missing_module(message: str) -> str:
    m = re.search(r"No module named '([\w.]+)'", message or "")
    return m.group(1) if m else ""


def base_premises(report, files: dict, names: set, modules: set, source: str = ""
                  ) -> list[Premise]:  # fmt: skip
    """Premise failures in the plain base run of an item's tests (``report``: TestReport
    with ``causes``; ``source``: the tests' source, to tell an injected fault)."""
    repo_tops = {p.split("/", 1)[0] for p in files} | {p.split("/")[1] for p in files
                                                       if p.startswith("src/") and "/" in p[4:]}
    out = []
    for test_id, outcome in sorted(report.outcomes.items()):
        if outcome not in ("fail", "error"):
            continue
        cause = report.causes.get(test_id) or {}
        message = cause.get("message", "")
        exc = _exception(message)
        name = _test_name(test_id)
        missing = _missing_module(message)
        if missing:
            top = missing.split(".", 1)[0]
            if missing not in modules and top not in repo_tops and not any(
                    missing.startswith(m) or m.startswith(missing) for m in modules):  # fmt: skip
                out.append(Premise(name, "missing-dependency",
                                   f"imports `{missing}`, which neither the repository, the "
                                   f"sandbox nor the item provides ({message[:200]})"))
            continue
        if exc in FEATURE_MISSING or exc in ("AssertionError", "Failed", "") or (
                message.startswith("assert")):  # fmt: skip
            continue
        if source and str(cause.get("path", "")).startswith("checks/") and _injected(
                source, cause.get("line"), raise_only=True):  # fmt: skip
            # a fault the test injects fired on the unchanged repository and escaped the
            # test before the new feature was reached (which would have raised first): it
            # fires without the feature (2026-11-15: a failing storage that raised on the
            # test's own setup insert, found only by D100 after two sessions)
            out.append(Premise(name, "fault-before-feature",
                               f"the fault the test injects fires on the unchanged repository "
                               f"before the new feature is reached: {message[:200]} (raised at "
                               f"{cause['path']}:{cause.get('line')}); it would fire the same "
                               "way with any implementation"))
            continue
        if _repo_file(cause.get("path", ""), files):
            out.append(Premise(name, "existing-code-raises",
                               f"fails on the base tree inside existing code, before or apart "
                               f"from the new feature: {message[:300]} (raised at "
                               f"{cause['path']}:{cause.get('line')})"))
    return out


def _permutation(message: str) -> str:
    m = re.search(r"assert (.+?) == (.+?)(?:\n|$)", message or "")
    if not m:
        return ""
    try:
        left, right = ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2))
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return ""
    if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
        return ""
    if left == right or len(left) != len(right) or len(left) < 2:
        return ""
    try:
        same = sorted(map(repr, left)) == sorted(map(repr, right))
    except TypeError:
        return ""
    return f"{m.group(1)} != {m.group(2)}" if same else ""


def _names_new(message: str, names: set) -> bool:
    return any(re.search(rf"\b{re.escape(n)}\b", message or "") for n in names)


def neutral_premises(report, files: dict, kept: list, names=()) -> list[Premise]:
    """Premise failures in the neutralized run (only tests in ``kept`` ran). A
    missing-feature error naming a new symbol is not one: the test still reached the new API
    indirectly (a helper the neutralizer leaves alone; live 2026-11-14: TinyDB forwarding
    ``transaction`` to its table)."""
    out = []
    kept = set(kept)
    for test_id, outcome in sorted(report.outcomes.items()):
        name = _test_name(test_id)
        if name not in kept or outcome not in ("fail", "error"):
            continue
        cause = report.causes.get(test_id) or {}
        message = cause.get("message", "")
        exc = _exception(message)
        order = _permutation(message)
        if order:
            out.append(Premise(name, "neutral-order",
                               "with the new feature reduced to no-ops, the existing code "
                               f"returns the same elements in another order: {order}. Unless "
                               "the item is meant to change that order, the expected order is "
                               "wrong"))
        elif exc in FEATURE_MISSING and _names_new(message, set(names)):
            continue
        elif exc not in ("AssertionError", "") and not message.startswith("assert") and (
                _repo_file(cause.get("path", ""), files)):  # fmt: skip
            out.append(Premise(name, "neutral-raises",
                               "with the new feature reduced to no-ops, the test's own "
                               f"statements about existing code fail: {message[:300]} (raised "
                               f"at {cause['path']}:{cause.get('line')}). Unless the item "
                               "changes that existing behaviour, no implementation can pass it"))
    return out


def check_item(tests, commit, item: dict, files: dict, plain=None) -> tuple[list[Premise], dict]:
    """Run an item's planned tests on the base tree twice (plain, neutralized) and return
    (premises strongest first, record). ``tests``: the sandbox TestService; ``plain``: the
    plain run's TestReport when the caller already has it."""
    names, modules = new_symbols(item, files)
    source = item["tests"] + ("\n\n" + item["holdout"] if item.get("holdout", "").strip() else "")
    if plain is None:
        plain = tests.run(commit, {}, [], {"test_plan_item.py": source})
    premises = base_premises(plain, files, names, modules, source)
    # a second run: a test whose outcome on the unchanged tree differs between two runs
    # cannot decide anything (a plan problem, like a missing dependency)
    again = tests.run(commit, {}, [], {"test_plan_item.py": source})
    if again.reported and plain.reported:
        for test_id in sorted(set(plain.outcomes) | set(again.outcomes)):
            first, second = plain.outcomes.get(test_id), again.outcomes.get(test_id)
            if first != second and first and second:
                premises.append(Premise(_test_name(test_id), "flaky-on-base",
                                        f"gives {first} and then {second} on the unchanged "
                                        "repository: its outcome does not depend only on the "
                                        "code, so it cannot decide anything"))
    record = {"names": sorted(names), "modules": sorted(modules), "plain": plain.summary(),
              "neutralized": [], "neutral": ""}  # fmt: skip
    neutral_source, kept = neutralize(source, names, modules)
    if kept:
        neutral = tests.run(commit, {}, [], {"test_plan_premise.py": neutral_source})
        premises += neutral_premises(neutral, files, kept, names | modules)
        record.update(neutralized=kept, neutral=neutral.summary())
    seen, out = set(), []
    for p in sorted(premises, key=lambda p: STRENGTH[p.kind]):
        if p.test not in seen:  # one (the strongest) signal per test
            seen.add(p.test)
            out.append(p)
    record["premises"] = [p.as_record() for p in out]
    return out, record


# ---------------------------------------------------------------- verified work as an oracle


def _injected(source: str, line, raise_only=False) -> bool:
    """True when ``line`` of a test module lies in a function that is not a test (a helper
    or a method of a fake the test hands to the code under test). ``raise_only``: and the
    line is a ``raise`` statement (a fault the test injects on purpose, not a helper's call
    failing because a new parameter does not exist yet)."""
    try:
        tree = ast.parse(source)
        line = int(line)
    except (SyntaxError, TypeError, ValueError):
        return False
    if raise_only and not any(isinstance(n, ast.Raise) and n.lineno == line
                              for n in ast.walk(tree)):  # fmt: skip
        return False
    best = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                node.lineno <= line <= (node.end_lineno or node.lineno)):  # fmt: skip
            if best is None or node.lineno >= best.lineno:
                best = node  # the innermost function containing the line
    return best is not None and not best.name.startswith("test")


def oracle_premises(tests, commit, item: dict, oracle: dict, cache: dict | None = None
                    ) -> list[Premise]:  # fmt: skip
    """D109: a replan inherits a blocked item's work (D97). When that work passes every one of
    the operator's visible goal tests (D145: not the holdout, which stays evaluation-only), it is an
    implementation the operator's tests accept, and a new planned test it fails asserts
    either work that remains or a requirement the goal does not have (2026-11-14: a flush
    through CachingMiddleware at commit, which the goal's own test does not require). Those
    tests are adjudication candidates. ``oracle``: {"files": overlay, "checks": operator
    tests}. Nothing is reported when the work fails an operator test."""
    if not oracle or not oracle.get("files") or not str(oracle.get("checks", "")).strip():
        return []
    cache = cache if cache is not None else {}
    if "accepted" not in cache:
        goal = tests.run(commit, oracle["files"], [], {"test_goal.py": oracle["checks"]})
        cache["accepted"] = bool(goal.reported and goal.counts["pass"] > 0
                                 and not goal.failing)  # fmt: skip
        cache["goal"] = goal.summary()
    if not cache["accepted"]:
        return []
    source = item["tests"] + ("\n\n" + item["holdout"] if item.get("holdout", "").strip() else "")
    report = tests.run(commit, oracle["files"], [], {"test_plan_item.py": source})
    provided, _ = new_symbols(item, oracle["files"])
    out = []
    for test_id, outcome in sorted(report.outcomes.items()):
        if outcome in ("fail", "error"):
            cause = report.causes.get(test_id) or {}
            message = cause.get("message", "")
            exc = _exception(message)
            if exc in FEATURE_MISSING and any(
                    re.search(rf"\b{re.escape(n)}\b", message) for n in provided):  # fmt: skip
                # the item's own new API is missing from the inherited work: work that
                # remains, not a wrong requirement (2026-11-16 replan 3: an export item's
                # `from tinydb import Transaction` was flagged; submit_plan then failed on
                # the signal and the planner dropped the item)
                continue
            if str(cause.get("path", "")).startswith("checks/") and exc not in (
                    "", "AssertionError", "Failed") and not message.startswith("assert") and (
                    _injected(source, cause.get("line"))):  # fmt: skip
                # a fault the test injects (raised in a helper it hands to the code, such as
                # a failing storage) escaped the inherited work: failure handling that
                # remains to be written, not a wrong requirement (2026-11-14 replan 4: three
                # commit-write-failure tests). An exception raised by the test body itself
                # (a KeyError in its own indexing) stays a signal.
                continue
            out.append(Premise(_test_name(test_id), "fails-on-verified-draft",
                               "the inherited work passes every visible operator goal test "
                               f"({cache['goal']}) but fails this planned test: "
                               f"{message[:300]}. Either it asks for work that remains, or "
                               "for something the goal does not require"))
    return out


# ---------------------------------------------------------------- D138: transparent wrappers


class _DropBlockAsserts(ast.NodeTransformer):
    """Inside ``with pipeline_null_context():`` blocks (a new-API context the neutralizer made a
    no-op) that complete normally (no ``raise``, not under ``pytest.raises``), drop the
    assertions: they check state inside the block, which a transparent wrapper changes."""

    def __init__(self):
        self.dropped = self.blocks = 0

    @staticmethod
    def _is_null(item):
        call = item.context_expr
        return isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and (
            call.func.id == NULL)  # fmt: skip

    @staticmethod
    def _expects_raise(item):
        return "raises" in ast.unparse(item.context_expr)

    def visit_With(self, node):
        if any(self._expects_raise(i) for i in node.items):
            return node  # a block expected to raise is the rollback path: left as it is
        if any(self._is_null(i) for i in node.items) and not any(
                isinstance(n, ast.Raise) for n in ast.walk(node)):  # fmt: skip
            self.blocks += 1
            before = len(node.body)
            node.body = [s for s in node.body if not isinstance(s, ast.Assert)] or [ast.Pass()]
            self.dropped += before - len([s for s in node.body if not isinstance(s, ast.Pass)])
            return node
        return self.generic_visit(node)


def transparent_evidence(tests, commit, checks: str, test: str, item: dict,
                         files: dict) -> str:
    """D138: evidence for adjudicating a planned test of a feature used as a ``with`` block:
    the test run on the base with the new API reduced to no-ops (D107) and the assertions inside
    its normally-completing blocks left out, so that the assertions after the block meet what
    the existing code does without the feature. A failing assertion there is returned as
    evidence ("" otherwise): for a feature that only defers, batches or wraps work, the outcome
    after a successful block is the existing code's (live 2026-11-14: a planned test expected 3
    event deliveries where the same writes make 4; the D100 adjudicator upheld it twice).
    Evidence, not a verdict: a feature may change that outcome on purpose (one storage write
    instead of three)."""
    names, modules = new_symbols(item, files)
    source, kept = neutralize(checks, names, modules)
    name = test.split("::")[-1]
    if not source or name not in kept:
        return ""
    tree = ast.parse(source)
    dropper = _DropBlockAsserts()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == name:
                dropper.visit(node)
            elif node.name.startswith("test"):
                node.name = "_pipeline_skip_" + node.name
    if not dropper.blocks:
        return ""  # no new-API block that completes normally
    report = tests.run(commit, {}, [], {"test_transparent.py": ast.unparse(tree) + "\n"})
    outcome = next((o for t, o in report.outcomes.items() if _test_name(t) == name), None)
    if outcome not in ("fail", "error"):
        return ""
    message = (report.causes.get(next(t for t in report.outcomes
                                      if _test_name(t) == name)) or {}).get("message", "")
    if not (message.startswith("assert") or _exception(message) == "AssertionError"):
        return ""
    return ("Platform evidence (D138): with the feature reduced to a transparent no-op and the "
            "assertions inside the block left out, the test's assertions after the block fail on "
            f"the existing code: {message[:400]}. That is what the existing code produces after "
            "the same operations without the feature. If the feature is not meant to change that "
            "outcome (it only defers, batches or wraps the work), the test expects the wrong "
            "value; if the task says it changes it on purpose, the test may be right.")
