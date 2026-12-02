"""Dependency analysis of a plan beyond names: shared new values, contradictory tests, goal
coverage, and the execution order the dependencies allow.

The symbol checks (``planner.test_dependency_problems``, ``undeclared_import_problems``) order
items whose tests use a *name* another item adds. They cannot see a *value* another item adds.
Live 2026-12-01 (``unitconv-temperature``): two items, no edge. ``parse-format-quantity``'s
tests called ``parse_quantity("-.5 C")`` and ``format_quantity(100, "C")``; the unit symbol
``"C"`` existed only once ``temperature-dimension`` taught the existing ``dimension_of`` and
``convert`` about it. Both items started on the base, the first could not pass its own tests
within its scope, both blocked, and the objective failed. Then a replan proposed a single item
for ``parse_quantity`` alone, leaving most of the goal's tests to nobody; its review rejected it.

This module finds, statically and before any implementation:

- **value dependencies**: a test passes a string value that the base repository does not
  know (no string literal of its Python files contains the token) and that another item's
  tests pass *to functions that already exist* (it extends their domain: it introduces the
  value). The consumer must depend on the introducer. Reported in the form the planner's
  D103 repair understands ("X uses 'C', which P provides, but does not depend on P"), so a
  missing edge is added automatically when it keeps the graph acyclic; it only orders work.
- **contradictions**: two planned tests (of one item, of two items, or a planned test and an
  operator test) that call the same function with the same constant arguments and expect
  different results (different values, or a value and an exception). No implementation can
  pass both.
- **coverage**: an operator test of the goal that exercises an existing or new function with
  a value the base does not know, where no planned item's tests call that function with any
  of those values: the plan leaves that part of the goal to nobody.
- **waves**: the items in dependency order, grouped into waves of items that may run in
  parallel; items of a later wave start only after their prerequisites integrated (staged
  integration). Parallel items that change the same files are listed (merged at integration).
"""

from __future__ import annotations

import ast
import re

TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
MAX_TOKEN = 40


def _tokens(text: str) -> set:
    return {t for t in TOKEN.findall(text) if len(t) <= MAX_TOKEN}


MAX_SOURCE = 400_000  # characters of test source analysed (planned tests are model-written)


def _parse(source: str):
    """The AST of untrusted (model-written) source, or None: too large, invalid, or nested
    deeply enough to exhaust the parser (an analysis never crashes validation)."""
    if len(source or "") > MAX_SOURCE:
        return None
    try:
        return ast.parse(source or "")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


QUOTED = re.compile(r"\"([^\"\n]{1,60})\"|'([^'\n]{1,60})'|`([^`\n]{1,60})`")


def vocabulary(*texts: str) -> set:
    """Tokens a specification quotes ("C", 'kelvin', `slug`): values the work is about, as
    opposed to arbitrary test data (a store key 'x'). Only these count as new values one item
    introduces and others depend on."""
    out = set()
    for text in texts:
        for m in QUOTED.finditer(text or ""):
            out |= _tokens(next(g for g in m.groups() if g is not None))
    return out


def known_values(files: dict) -> set:
    """Tokens of the string literals of the repository's Python files (code and tests): the
    values the repository already knows."""
    known = set()
    for path, text in files.items():
        if not path.endswith(".py") or text is None:
            continue
        tree = _parse(text)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                known |= _tokens(node.value)
    return known


def defined_functions(files: dict) -> set:
    names = set()
    for path, text in files.items():
        if not path.endswith(".py") or text is None:
            continue
        tree = _parse(text)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
    return names


def _call_name(node: ast.Call) -> str | None:
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _raises_context(item: ast.withitem) -> bool:
    call = item.context_expr
    return isinstance(call, ast.Call) and _call_name(call) in ("raises", "assertRaises")


class _Uses(ast.NodeVisitor):
    """String-value uses in test source: (token, function called with it or None, whether the
    call is inside a ``pytest.raises``/``assertRaises`` block)."""

    def __init__(self):
        self.uses: list[tuple[str, str | None, bool]] = []
        self._raises = 0

    def visit_With(self, node):
        raising = any(_raises_context(i) for i in node.items)
        for i in node.items:
            self.visit(i)
        self._raises += raising
        for stmt in node.body:
            self.visit(stmt)
        self._raises -= raising

    def visit_Call(self, node):
        name = _call_name(node)
        args = list(node.args) + [k.value for k in node.keywords]
        for arg in args:
            for const in ast.walk(arg):
                if isinstance(const, ast.Constant) and isinstance(const.value, str):
                    for t in _tokens(const.value):
                        self.uses.append((t, name, self._raises > 0))
        self.visit(node.func)
        for arg in args:
            if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
                self.visit(arg)

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            for t in _tokens(node.value):
                self.uses.append((t, None, self._raises > 0))


def value_uses(source: str) -> list[tuple[str, str | None, bool]]:
    tree = _parse(source)
    if tree is None:
        return []
    v = _Uses()
    try:
        v.visit(tree)
    except RecursionError:
        return []
    return v.uses


def _test_source(item: dict) -> str:
    return (item.get("tests") or "") + "\n" + (item.get("holdout") or "")


def _ancestors(items: dict, key) -> set:
    seen, frontier = set(), [key]
    while frontier:
        for dep in items.get(frontier.pop(), {}).get("depends_on", ()):
            if dep not in seen:
                seen.add(dep)
                frontier.append(dep)
    return seen


def value_edges(items: dict, files: dict, provided=frozenset(), vocab=None):
    """[(consumer, introducer, token)] for each new value a consumer's tests use that exactly
    one other item introduces (passes, outside an exception check, to a function the base
    defines). ``provided``: names the items add (their functions are not "existing").
    Also returns the notes on values several unordered items introduce (advisory).
    ``vocab``: only these tokens are considered (None: every token)."""
    known = known_values(files)
    existing = defined_functions(files) - set(provided)
    introducers: dict[str, set] = {}
    consumers: dict[str, set] = {}
    for key, item in items.items():
        for token, func, raising in value_uses(_test_source(item)):
            if token in known or (vocab is not None and token not in vocab):
                continue
            consumers.setdefault(token, set()).add(key)
            if func in existing and not raising:
                introducers.setdefault(token, set()).add(key)
    edges, notes = [], []
    for token, intro in sorted(introducers.items()):
        if len(intro) > 1:
            unordered = [a for a in sorted(intro) for b in sorted(intro) if a < b
                         and a not in _ancestors(items, b) and b not in _ancestors(items, a)]
            if unordered:
                notes.append(f"items {', '.join(sorted(intro))} all make existing functions "
                             f"accept the new value {token!r}; if one adds it, the others "
                             "should depend on that one")
            continue
        (provider,) = intro
        for consumer in sorted(consumers.get(token, ()) - {provider}):
            edges.append((consumer, provider, token))
    return edges, notes


def value_dependency_problems(items: dict, files: dict, provided=frozenset(),
                              vocab=None) -> list[str]:
    edges, _notes = value_edges(items, files, provided, vocab)
    out, seen = [], set()
    for consumer, provider, token in edges:
        if (consumer, provider) in seen:
            continue
        before = _ancestors(items, consumer)
        if provider in before:
            continue
        seen.add((consumer, provider))
        if consumer in _ancestors(items, provider):
            out.append(f"{consumer}: its planned tests use the value {token!r}, which "
                       f"{provider} introduces (its tests make existing functions accept it), "
                       f"and {provider} depends on {consumer}: {consumer} cannot pass its own "
                       f"tests within its scope. Introduce {token!r} in {consumer}, or test "
                       f"{consumer} without it")
        else:
            out.append(f"{consumer} uses {token!r}, which {provider} provides, but does not "
                       f"depend on {provider} (a value: the repository does not know "
                       f"{token!r} yet and {provider}'s tests make existing functions "
                       "accept it)")
    return out


# ---- contradictions


def _const(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return _NOT_CONST


_NOT_CONST = object()


def _constant_call(node) -> str | None:
    """The normalized source of a call whose arguments are all constants, else None."""
    if not isinstance(node, ast.Call) or _call_name(node) is None:
        return None
    for arg in list(node.args) + [k.value for k in node.keywords]:
        if _const(arg) is _NOT_CONST:
            return None
    try:
        return ast.unparse(node)
    except (RecursionError, ValueError):
        return None


class _Expectations(ast.NodeVisitor):
    def __init__(self, label):
        self.label = label
        self.found: list[tuple[str, str, object, str]] = []  # (call, kind, value, test)
        self._test = ""
        self._raises: list[str] = []

    def visit_FunctionDef(self, node):
        prev, self._test = self._test, node.name
        self.generic_visit(node)
        self._test = prev

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_With(self, node):
        names = []
        for i in node.items:
            if _raises_context(i) and i.context_expr.args:
                names.append(ast.unparse(i.context_expr.args[0]))
        self._raises.extend(names)
        for stmt in node.body:
            if names and isinstance(stmt, ast.Expr):
                call = _constant_call(stmt.value)
                if call:
                    self.found.append((call, "raises", names[-1], self._test))
            self.visit(stmt)
        del self._raises[len(self._raises) - len(names):]

    def visit_Assert(self, node):
        test = node.test
        if (isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)):
            left, right = test.left, test.comparators[0]
            for call_node, value_node in ((left, right), (right, left)):
                call = _constant_call(call_node)
                value = _const(value_node)
                if call and value is not _NOT_CONST:
                    self.found.append((call, "equals", value, self._test))
                    break
        self.generic_visit(node)


def expectations(source: str, label: str):
    tree = _parse(source)
    if tree is None:
        return []
    v = _Expectations(label)
    try:
        v.visit(tree)
    except RecursionError:
        return []
    return [(call, kind, value, test, label) for call, kind, value, test in v.found]


def _same(a, b) -> bool:
    try:
        return bool(a == b) and type(a) is type(b) or (
            isinstance(a, (int, float)) and isinstance(b, (int, float)) and a == b)
    except Exception:  # noqa: BLE001 - incomparable values are different expectations
        return False


def contradiction_problems(items: dict, operator_tests: str = "") -> list[str]:
    """Planned tests (and the goal's visible operator tests) that expect different outcomes of
    the same constant call."""
    found = []
    for key, item in items.items():
        found += expectations(_test_source(item), key)
    if operator_tests.strip():
        found += expectations(operator_tests, "the goal's tests")
    by_call: dict[str, list] = {}
    for entry in found:
        by_call.setdefault(entry[0], []).append(entry)
    out = []
    for call, entries in sorted(by_call.items()):
        first = entries[0]
        for other in entries[1:]:
            same = (first[1] == other[1] == "raises") or (
                first[1] == other[1] == "equals" and _same(first[2], other[2]))
            if same:
                continue
            out.append(f"contradictory tests: {first[4]}::{first[3]} expects {call} "
                       f"{_describe(first)}, but {other[4]}::{other[3]} expects it "
                       f"{_describe(other)}; no implementation can pass both. Decide which "
                       "is right and change the other")
            break
    return out


def _describe(entry) -> str:
    return f"to raise {entry[2]}" if entry[1] == "raises" else f"== {entry[2]!r}"


# ---- coverage of the goal's tests


def _test_functions(source: str) -> dict:
    tree = _parse(source)
    if tree is None:
        return {}
    return {n.name: ast.unparse(n) for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name.startswith("test")}


def coverage_problems(items: dict, files: dict, operator_tests: str,
                      repository_functions=frozenset(), vocab=None) -> list[str]:
    """Operator tests that exercise a function with a value the base does not know (and the
    specification quotes, when ``vocab`` is given), where no planned item's tests call that
    function with any of those values; and names the goal's tests import from the repository
    that nothing defines or plans."""
    if not operator_tests.strip():
        return []
    known = known_values(files)
    functions = defined_functions(files) | set(repository_functions)
    planned: dict[str, set] = {}
    for item in items.values():
        for token, func, _raising in value_uses(_test_source(item)):
            if func:
                planned.setdefault(func, set()).add(token)
    referenced = set()
    for item in items.values():
        referenced |= _names(_test_source(item))
    packages = _packages(files)
    out = []
    for name in sorted(_imported(operator_tests, packages) - functions - referenced
                       - _module_names(files)):
        out.append(f"the goal's tests use {name}, which the repository does not define and no "
                   "planned item's tests use: that part of the goal is planned by nobody. Add "
                   "an item (with tests) that provides it")
    for name, source in sorted(_test_functions(operator_tests).items()):
        needs: dict[str, set] = {}
        for token, func, _raising in value_uses(source):
            if func in functions and token not in known and (vocab is None or token in vocab):
                needs.setdefault(func, set()).add(token)
        missing = sorted(f for f, tokens in needs.items() if not tokens & planned.get(f, set()))
        if missing:
            f = missing[0]
            out.append(f"the goal's test {name} calls {f}() with "
                       f"{', '.join(repr(t) for t in sorted(needs[f]))}, which the repository "
                       f"does not know yet, and no planned item's tests call {f}() with any of "
                       "them: that part of the goal is planned by nobody. Add an item (with "
                       "tests) for it, or extend the tests of the item that implements it")
    return out


def _names(source: str) -> set:
    tree = _parse(source)
    out = set()
    if tree is None:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            out.update(a.name for a in node.names)
    return out


def _packages(files: dict) -> set:
    out = set()
    for path in files:
        parts = path.split("/")
        if parts[-1] == "__init__.py" and len(parts) == 2:
            out.add(parts[0])
        elif parts[0] == "src" and parts[-1] == "__init__.py" and len(parts) == 3:
            out.add(parts[1])
    return out


def _module_names(files: dict) -> set:
    """Module-level names of the repository (assignments, imports, module stems)."""
    out = set()
    for path, text in files.items():
        if not path.endswith(".py") or text is None:
            continue
        out.add(path.rsplit("/", 1)[-1][:-3])
        tree = _parse(text)
        if tree is None:
            continue
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                out.update(t.id for t in targets if isinstance(t, ast.Name))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                out.update((a.asname or a.name).split(".")[0] for a in node.names)
    return out


def _imported(source: str, packages: set) -> set:
    """Names the source imports from the repository's own packages, or uses as attributes of
    an imported package (``import pkg`` ... ``pkg.name``)."""
    tree = _parse(source)
    out = set()
    if tree is None:
        return out
    aliases = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.ImportFrom) and node.module and not node.level
                and node.module.split(".")[0] in packages):
            out.update(a.name for a in node.names if a.name != "*")
        elif isinstance(node, ast.Import):
            aliases.update(a.asname or a.name for a in node.names if a.name in packages)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id in aliases):
            out.add(node.attr)
    return out


# ---- order and waves


def waves(items: dict) -> list[list[str]] | None:
    """Item keys grouped by dependency depth (wave 1 has no prerequisites among the items);
    None if there is a cycle."""
    depth, pending = {}, dict(items)
    while pending:
        ready = [k for k in pending if all(d in depth or d not in items
                                           for d in items[k].get("depends_on", ()))]
        if not ready:
            return None
        for k in ready:
            depth[k] = 1 + max((depth[d] for d in items[k].get("depends_on", ()) if d in depth),
                               default=0)
            del pending[k]
    out: list[list[str]] = []
    for key, d in depth.items():
        while len(out) < d:
            out.append([])
        out[d - 1].append(key)
    return [sorted(w) for w in out]


def shared_files(items: dict) -> list[tuple[str, str, list[str]]]:
    """Pairs of items that may run in parallel (neither depends on the other) and change the
    same files."""
    out = []
    keys = sorted(items)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a in _ancestors(items, b) or b in _ancestors(items, a):
                continue
            common = sorted(set(items[a].get("scope") or ()) & set(items[b].get("scope") or ()))
            if common:
                out.append((a, b, common))
    return out


def report(items: dict, files: dict, operator_tests: str = "", provided=frozenset(),
           vocab=None) -> str:
    """The platform's dependency analysis of a plan, for the plan reviewer (facts, not a
    verdict)."""
    lines = ["DEPENDENCY ANALYSIS (by the platform, deterministic):"]
    w = waves(items)
    if w is None:
        lines.append("- the dependencies form a cycle")
    else:
        for n, wave in enumerate(w, 1):
            lines.append(f"- wave {n} (may run in parallel): {', '.join(wave)}")
    for a, b, common in shared_files(items):
        lines.append(f"- {a} and {b} run in parallel and both change {', '.join(common)} "
                     "(merged at integration)")
    edges, notes = value_edges(items, files, provided, vocab)
    for consumer, provider, token in edges:
        status = ("declared" if provider in _ancestors(items, consumer) else "MISSING")
        lines.append(f"- {consumer} uses the new value {token!r} that {provider} introduces "
                     f"(edge {status})")
    lines += [f"- note: {n}" for n in notes]
    for p in contradiction_problems(items, operator_tests):
        lines.append(f"- {p}")
    for p in coverage_problems(items, files, operator_tests, provided, vocab):
        lines.append(f"- {p}")
    return "\n".join(lines)
