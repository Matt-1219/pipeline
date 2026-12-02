"""Oracle-backed repair tasks generated from an existing repository (ADR-044).

The catalogue backlog needs a hand-validated reference for every item, and it was empty
again after each run. A repository with a test suite already contains an oracle: seed a
small defect into a function its tests reach, confirm in the sandbox that tests which
passed now fail, and the task "make these tests pass again without changing them" has an
independent, platform-owned acceptance criterion (the named tests, plus no regression
anywhere else) and a known answer the hierarchy never sees.

A mutation is one small source-level change of the kind real defects are made of: a
comparison boundary, a swapped boolean operator, an off-by-one constant, a flipped
arithmetic sign, an inverted boolean result. Candidates are drawn (seeded, reproducible)
from production functions that tests reach, then *validated by execution*: only mutations
that break between 1 and ``max_broken`` previously passing tests are kept.

The generator measures localization at the same time: for each task, where the mutated
symbol ranks in the deterministic localizer's output given only the failing tests and their
output.
"""

import ast
import random
from dataclasses import asdict, dataclass, field

from .codegraph import CodeGraph, is_test_path
from .localize import Localizer
from .testrun import TestService, compact_output, require_header

COMPARE = {ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">", ast.Eq: "!=",
           ast.NotEq: "==", ast.In: "not in", ast.NotIn: "in", ast.Is: "is not",
           ast.IsNot: "is"}  # fmt: skip
ARITH = {ast.Add: "-", ast.Sub: "+"}
SENTINEL = ("\nimport unittest\n\n\nclass TaskDeclaration(unittest.TestCase):\n"
            "    def test_task_declares_required_tests(self):\n"
            "        # The acceptance criterion is the repository's own tests named above,\n"
            "        # judged by the platform together with the regression comparison.\n"
            "        self.assertTrue(True)\n")


@dataclass(frozen=True)
class Mutation:
    path: str
    symbol: str  # id of the function or method that contains it
    operator: str  # compare, boolean, constant, arithmetic, bool-result
    line: int
    before: str
    after: str
    source: str = field(repr=False, default="")  # the whole mutated file

    def describe(self):
        return f"{self.path}:{self.line} [{self.operator}] {self.before!r} -> {self.after!r}"


def _between(lines, a, b):
    """Source text between two AST positions on one line, with its column span."""
    (line_a, col_a), (line_b, col_b) = a, b
    if line_a != line_b:
        return None
    return lines[line_a - 1][col_a:col_b], line_a, col_a, col_b


def _replace(lines, line, start, end, text):
    out = list(lines)
    out[line - 1] = out[line - 1][:start] + text + out[line - 1][end:]
    return "\n".join(out)


def candidates(source: str, first: int, last: int):
    """(operator, line, before, after, mutated source) for every applicable change inside
    lines ``first``..``last`` of ``source``. Each differs from the original by one token."""
    lines = source.split("\n")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if not first <= line <= last:
            continue
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            got = _between(lines, (node.left.end_lineno, node.left.end_col_offset),
                           (node.comparators[0].lineno, node.comparators[0].col_offset))
            if got and got[0].strip():
                text, ln, a, b = got
                new = COMPARE[type(node.ops[0])]
                yield "compare", ln, text.strip(), new, _replace(lines, ln, a, b, f" {new} ")
        elif isinstance(node, ast.BoolOp) and len(node.values) == 2:
            got = _between(lines, (node.values[0].end_lineno, node.values[0].end_col_offset),
                           (node.values[1].lineno, node.values[1].col_offset))
            if got and got[0].strip() in ("and", "or"):
                text, ln, a, b = got
                new = "or" if text.strip() == "and" else "and"
                yield "boolean", ln, text.strip(), new, _replace(lines, ln, a, b, f" {new} ")
        elif isinstance(node, ast.BinOp) and type(node.op) in ARITH:
            got = _between(lines, (node.left.end_lineno, node.left.end_col_offset),
                           (node.right.lineno, node.right.col_offset))
            if got and got[0].strip() in ("+", "-"):
                text, ln, a, b = got
                new = ARITH[type(node.op)]
                yield "arithmetic", ln, text.strip(), new, _replace(lines, ln, a, b, f" {new} ")
        elif isinstance(node, ast.Constant) and node.end_lineno == node.lineno:
            a, b = node.col_offset, node.end_col_offset
            if isinstance(node.value, bool):
                new = "False" if node.value else "True"
                yield "bool-result", line, str(node.value), new, _replace(lines, line, a, b, new)
            elif isinstance(node.value, int) and 0 <= node.value <= 10 and (
                    lines[line - 1][a:b].isdigit()):  # fmt: skip
                new = str(node.value + 1)
                yield "constant", line, str(node.value), new, _replace(lines, line, a, b, new)


def reached_functions(graph: CodeGraph, max_lines=80):
    """Production functions and methods some test reaches within two calls, with the test
    files that reach them (nearest first)."""
    out = {}
    for sym in graph.symbols.values():
        if sym.kind not in ("function", "method") or is_test_path(sym.path):
            continue
        if sym.end - sym.line > max_lines or sym.name.startswith("__"):
            continue
        reach = graph.dependents([sym.id], 0.8, 2)
        tests = sorted((d, s) for s, (d, _c) in reach.items()
                       if s in graph.symbols and graph.symbols[s].is_test)  # fmt: skip
        if tests:
            out[sym.id] = list(dict.fromkeys(s.split("::", 1)[0] for _, s in tests))
    return out


def draw(graph: CodeGraph, files: dict, seed: int, count: int, per_file=1):
    """``count`` mutations, at most ``per_file`` per source file, drawn reproducibly."""
    rng = random.Random(seed)
    reached = reached_functions(graph)
    order = sorted(reached)
    rng.shuffle(order)
    used, chosen = {}, []
    for symbol in order:
        if len(chosen) >= count:
            break
        sym = graph.symbols[symbol]
        if used.get(sym.path, 0) >= per_file:
            continue
        options = list(candidates(files[sym.path], sym.line, sym.end))
        if not options:
            continue
        operator, line, before, after, mutated = rng.choice(options)
        try:
            ast.parse(mutated)
        except SyntaxError:
            continue
        used[sym.path] = used.get(sym.path, 0) + 1
        chosen.append((Mutation(sym.path, symbol, operator, line, before, after, mutated),
                       reached[symbol][:6]))  # fmt: skip
    return chosen


@dataclass
class RepairTask:
    key: str
    mutation: dict
    fail_to_pass: list
    trace: str
    test_files: list
    scope: list = field(default_factory=list)
    rank: int | None = None  # position of the mutated symbol in the localizer's ranking
    file_rank: int | None = None

    def objective(self):
        listed = "\n".join(f"- {t}" for t in self.fail_to_pass[:12])
        more = f"\n(and {len(self.fail_to_pass) - 12} more)" if len(self.fail_to_pass) > 12 else ""
        return ("Tests of this repository fail. They passed before a recent change to the "
                "production code, and the tests themselves are correct.\n"
                f"Failing tests:\n{listed}{more}\n\n"
                "Find the defect in the production code and fix it so that these tests pass "
                "again without breaking any other test. Do not change any test.")

    def checks(self):
        return require_header(self.fail_to_pass) + SENTINEL

    def record(self):
        return {"protected": [], "targets": self.test_files,
                "failing_tests": self.fail_to_pass, "trace": self.trace}  # fmt: skip


def validate(service: TestService, commit: str, mutation: Mutation, test_files, max_broken=12):
    """Run the tests that reach the mutated function on the base tree with the mutation
    applied. Returns (tests it breaks, failure output) or (None, reason)."""
    evaluation = service.evaluate(commit, {mutation.path: mutation.source}, test_files)
    if not evaluation.report.reported or evaluation.report.timed_out:
        return None, "the run did not report"
    if not evaluation.report.outcomes:
        # a run that collected nothing (2026-11-15: a profile without the repository's
        # "-o addopts=" override made pytest exit 4 on every run) is not "breaks 0 tests"
        return None, "no test ran: " + compact_output(evaluation.report.output, 300)
    broken = evaluation.regression.broken
    if not 1 <= len(broken) <= max_broken:
        return None, f"breaks {len(broken)} tests"
    return broken, compact_output(evaluation.report.output, 3000)


def localize(graph: CodeGraph, files: dict, task: RepairTask, scope_files=3):
    """Fill the task's scope from the deterministic localizer (never from the answer) and
    record where the mutated symbol and its file rank.

    The evidence is the failing tests and their output only. The task's own wording is not
    evidence: in run eng-1112-a the objective's boilerplate ("tests of this repository
    fail ... production code") matched this module's template text, so taskgen.py entered
    the scope of 6 of 10 tasks and their path claims serialized them."""
    localizer = Localizer(graph, files)
    evidence = "\n".join(task.fail_to_pass)
    locations = localizer.rank(evidence, task.fail_to_pass, task.trace, k=20)
    ids = [loc.id for loc in locations]
    symbol, path = task.mutation["symbol"], task.mutation["path"]
    task.rank = next((i + 1 for i, s in enumerate(ids)
                      if s == symbol or symbol.startswith(s + ".")), None)  # fmt: skip
    ranked_files = localizer.scope_files(locations, scope_files)
    task.file_rank = ranked_files.index(path) + 1 if path in ranked_files else None
    task.scope = ranked_files[:scope_files]
    return task


def generate(service: TestService, commit: str, graph: CodeGraph, files: dict, seed: int,
             count: int, oversample=4, log=print):  # fmt: skip
    """``count`` validated repair tasks whose mutations lie in different files and whose
    broken tests do not overlap (so each task has its own acceptance tests)."""
    tasks, taken_tests = [], set()
    for mutation, test_files in draw(graph, files, seed, count * oversample):
        if len(tasks) >= count:
            break
        broken, detail = validate(service, commit, mutation, test_files)
        if broken is None or taken_tests & set(broken):
            log(f"  rejected {mutation.describe()}: {detail if broken is None else 'overlap'}")
            continue
        taken_tests |= set(broken)
        record = {k: v for k, v in asdict(mutation).items() if k != "source"}
        task = RepairTask(f"repair-{len(tasks) + 1:02d}", record, broken, detail,
                          sorted({t.split("::", 1)[0] for t in broken}))  # fmt: skip
        task.source = mutation.source
        tasks.append(localize(graph, files, task))
        log(f"  {task.key}: {mutation.describe()} breaks {len(broken)} tests; "
            f"symbol rank {task.rank}, file rank {task.file_rank}")
    return tasks
