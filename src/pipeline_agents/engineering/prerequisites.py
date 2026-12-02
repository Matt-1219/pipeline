"""Prerequisites found at dispatch: an item whose tests need another open item's work (D155).

A plan's dependency edges order the items; an edge the planner omitted lets an item start
on a base without its prerequisite, and its attempt is lost whatever the implementer does.
Live 2026-11-16 (`tinydb-readonly`): three items, no edges. `readonly-flag`'s tests imported
`ReadOnlyError`, which `readonly-error` was adding at the same moment; `table-guard`'s tests
built `TinyDB(..., read_only=True)`, which only `readonly-flag` adds (in another file). Two
charged attempts each ended without a submission. D154 now asks the planner to declare new
imported names, but a keyword or an attribute another item adds is not an import, and an
adopted plan is not re-planned.

So before an attempt starts the platform asks, on the current main, whether the item's own
tests fail for want of a sibling's work:

- **imports** (static): a test imports a name from the repository's package that main does not
  define, and an open sibling declares it (``provides``) or owns the module it is imported
  from, while the item itself does neither;
- **executed**: the tests are run on main; a ``TypeError``/``AttributeError``/``NameError``/
  ``ImportError`` raised inside a repository file the item does not own but an open sibling
  does, whose message names an identifier the sibling's own text mentions (``'read_only'``
  in "add a `read_only` keyword argument to `TinyDB`").

A found prerequisite becomes a dependency edge (it only orders the work; it changes no
item's content, as in D103) unless it would close a cycle. The item then waits, uncharged,
until the sibling is integrated; if the sibling blocks, the item is dependency-blocked and
can be reopened with it. Evidence, not a verdict about the tests: the item's own tests are
not changed.
"""

import ast
import re
from pathlib import PurePosixPath

ERRORS = ("TypeError", "AttributeError", "NameError", "ImportError")
QUOTED = re.compile(r"'([A-Za-z_]\w*)'")


def packages(files) -> set:
    """Top-level packages of the repository (flat or ``src/`` layout)."""
    out = set()
    for p in files:
        parts = PurePosixPath(p).parts
        if p.endswith("/__init__.py") and len(parts) == 2:
            out.add(parts[0])
        elif p.startswith("src/") and p.endswith("/__init__.py") and len(parts) == 3:
            out.add(parts[1])
    return out


def module_files(module: str) -> set:
    """Tree paths that may hold ``module`` (``a.b`` -> ``a/b.py``, ``a/b/__init__.py``, and
    the same under ``src/``)."""
    base = module.replace(".", "/")
    paths = {base + ".py", base + "/__init__.py"}
    return paths | {"src/" + p for p in paths}


def _exception(message: str) -> str:
    head = (message or "").split(":", 1)[0].strip()
    return head.rsplit(".", 1)[-1] if re.fullmatch(r"[\w.]+", head) else ""


def _mentions(item: dict, name: str) -> bool:
    text = " ".join([item.get("objective", ""), " ".join(map(str, item.get("provides") or ()))])
    return re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", text) is not None


def _imports(source: str):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                if alias.name != "*":
                    yield node.module, alias.name


def import_prerequisites(item: dict, siblings: dict, files: dict) -> list[tuple[str, str]]:
    """[(sibling key, evidence)] for names the item's tests import that main lacks."""
    from .planner import _module_level_names
    from .premises import new_symbols

    tops, defined = packages(files), _module_level_names(files)
    own_names, _ = new_symbols(item, files)
    own_scope = set(item.get("scope") or ())
    declared = {key: new_symbols(sib, files)[0] for key, sib in siblings.items()}
    out = {}
    for module, name in _imports(item.get("tests", "")):
        if module.split(".")[0] not in tops or name in defined or name in own_names:
            continue
        homes = module_files(module)
        if homes & own_scope:
            continue  # the item adds it where it is imported from: its own work
        for key, sib in siblings.items():
            if name in declared[key] or homes & set(sib.get("scope") or ()):
                out.setdefault(key, f"its tests import {name} from {module}, which main does "
                                    f"not define and {key} adds")  # fmt: skip
                break
    return sorted(out.items())


def value_prerequisites(item: dict, siblings: dict, files: dict) -> list[tuple[str, str]]:
    """[(sibling key, evidence)] for new values the item's tests use that an open sibling
    introduces (``dependencies.value_edges``; the unitconv failure of 2026-12-01: an adopted
    plan without the edge is ordered at dispatch). Values count only when the items' texts
    quote them (``dependencies.vocabulary``)."""
    from .dependencies import value_edges, vocabulary
    from .premises import new_symbols

    key = item.get("key") or "(item)"
    items = {key: {**item, "depends_on": []},
             **{k: {**s, "depends_on": []} for k, s in siblings.items()}}
    provided = set()
    for it in items.values():
        provided |= new_symbols(it, files)[0]
    vocab = vocabulary(*(f"{it.get('title', '')} {it.get('objective', '')}"
                         for it in items.values()))
    edges, _notes = value_edges(items, files, provided, vocab)
    out = {}
    for consumer, provider, token in edges:
        if consumer == key and provider in siblings:
            out.setdefault(provider, f"its tests use the value {token!r}, which main does not "
                                     f"know yet and {provider}'s tests make existing "
                                     "functions accept")
    return sorted(out.items())


def executed_needs(item: dict, siblings: dict, files: dict, report, where="main"
                   ) -> list[tuple[str, str, str]]:  # fmt: skip
    """[(sibling key, name, evidence)] from a plain run of the item's tests (``report``:
    TestReport with ``causes``)."""
    own_scope = set(item.get("scope") or ())
    out = {}
    for test_id, outcome in sorted(report.outcomes.items()):
        if outcome not in ("fail", "error"):
            continue
        cause = report.causes.get(test_id) or {}
        message, path = cause.get("message", ""), str(cause.get("path", ""))
        if _exception(message) not in ERRORS or path not in files or path in own_scope:
            continue
        names = QUOTED.findall(message)
        for key, sib in siblings.items():
            if key in out or path not in set(sib.get("scope") or ()):
                continue
            hit = next((n for n in names if _mentions(sib, n)), None)
            if hit:
                test = test_id.split("::", 1)[-1]
                out[key] = (hit, f"its test {test} fails on {where} inside {path}:"
                                 f"{cause.get('line')} ({message[:200]}), a file {key} "
                                 f"changes, about `{hit}`, which {key} adds")  # fmt: skip
    return [(k, name, ev) for k, (name, ev) in sorted(out.items())]


def executed_prerequisites(item: dict, siblings: dict, files: dict, report
                           ) -> list[tuple[str, str]]:  # fmt: skip
    """[(sibling key, evidence)] from a plain run of the item's tests on main."""
    return [(k, ev) for k, _name, ev in executed_needs(item, siblings, files, report)]


def stub_missing_imports(source: str, files: dict) -> str:
    """The test source with every name it imports from the repository's package that the
    repository does not define replaced by a placeholder class (an ``Exception`` subclass:
    it can be raised, caught, called and subclassed). At plan time the items' new names do
    not exist yet; without placeholders the module fails at its import line and nothing
    after it runs (D107's premise checks saw nothing of `table-guard`'s tests for that
    reason). Placeholders only let the tests reach the existing code; their outcomes about
    the placeholders themselves mean nothing and are not used."""
    from .planner import _module_level_names

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    tops, defined = packages(files), _module_level_names(files)
    stubs = []

    class Strip(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node.level or not node.module or node.module.split(".")[0] not in tops:
                return node
            kept = []
            for alias in node.names:
                if alias.name == "*" or alias.name in defined:
                    kept.append(alias)
                else:
                    stubs.append(alias.asname or alias.name)
            if not kept:
                return ast.Pass()
            node.names = kept
            return node

    tree = Strip().visit(tree)
    if not stubs:
        return source
    body = [ast.parse(f"class {n}(Exception):\n    pass").body[0] for n in dict.fromkeys(stubs)]
    tree.body = body + tree.body
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def plan_time_needs(item: dict, others: dict, files: dict, run) -> list[tuple[str, str, str]]:
    """[(other key, name, evidence)]: other planned items whose work the item's tests need on
    the base, found by running them with the other items' new names stubbed (see
    ``stub_missing_imports``). ``run(source)`` -> TestReport on the planning base."""
    if not others or not item.get("tests", "").strip():
        return []
    source = stub_missing_imports(item["tests"], files)
    return executed_needs(item, others, files, run(source), where="the base")


def find_prerequisites(item: dict, siblings: dict, files: dict, run=None
                       ) -> list[tuple[str, str]]:  # fmt: skip
    """Open siblings the item's tests need (see the module docstring). ``siblings``: key ->
    item dict (``scope``, ``provides``, ``objective``) of the objective's other open items;
    ``run(source)``: run test source on main, returning a TestReport (None: static only)."""
    if not siblings or not item.get("tests", "").strip():
        return []
    found = import_prerequisites(item, siblings, files)
    found += [f for f in value_prerequisites(item, siblings, files)
              if f[0] not in {k for k, _ in found}]
    if found or run is None:
        return found  # tests that cannot import their names cannot run any further
    return executed_prerequisites(item, siblings, files, run(item["tests"]))
