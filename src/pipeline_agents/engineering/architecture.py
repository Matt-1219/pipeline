"""Module-level architecture of a repository, from the code graph (D78).

The code graph (``codegraph``) resolves symbols and references; this module lifts it to the
level at which a change is *planned*:

- **Dependencies between modules**, weighted by the number of resolved references, and the
  **layers** they form: a module's layer is one more than the highest layer it depends on,
  so layer 0 depends on nothing inside the repository. Import cycles are reported as
  strongly connected components (one layer for the whole cycle).
- **Which tests exercise which module** (test files with references into it).
- **Components relevant to a goal**: the localizer's evidence (mentions, BM25, personalized
  PageRank) aggregated per module, with the module's own centrality as a tie-break.
- **Interface contracts.** A planned item states what it provides as entries such as
  ``pkg/table.py::Table.create_index(self, field, unique=...)``. ``check_contract`` checks the
  entries against a tree: the symbol exists, has the stated kind, and its parameters bind
  as declared (names in order; a parameter declared optional must not be required).
- **Architectural constraints.** ``new_cycles`` names the module dependency cycles a change
  introduces (cycles that existed before are not the change's fault).

Everything is deterministic and reads the graph only. Aider's repository map (ranked
definitions under a token budget) is the model for ``render``; the layering and contract
checks are written for this platform.
"""

import re
from collections import Counter
from dataclasses import dataclass

from .codegraph import CodeGraph, is_test_path, sid
from .impact import CHECK_CONFIDENCE, callable_params
from .localize import Localizer

MODULE_EDGE_KINDS = ("call", "ref", "base", "import", "deco", "override")
MIN_CONF = 0.5


def _is_source(path):
    return path.endswith(".py") and not is_test_path(path)


def module_edges(graph: CodeGraph, tests=False, min_conf=MIN_CONF) -> Counter:
    """(importer path, imported path) -> number of resolved references, between distinct
    files. Test files are sources only when ``tests`` is true."""
    out = Counter()
    for e in graph.edges:
        if e.kind not in MODULE_EDGE_KINDS or e.conf < min_conf:
            continue
        src, dst = graph.symbols.get(e.src), graph.symbols.get(e.dst)
        if src is None or dst is None or src.path == dst.path:
            continue
        if is_test_path(dst.path) or is_test_path(src.path) != tests:
            continue
        out[(src.path, dst.path)] += 1
    return out


def strongly_connected(nodes, succ):
    """Tarjan's algorithm, iterative. Returns components in reverse topological order
    (a component appears before every component that depends on it)."""
    index, low, on, stack, out, counter = {}, {}, set(), [], [], [0]
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(sorted(succ.get(root, ()))))]
        index[root] = low[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on.add(root)
        while work:
            node, children = work[-1]
            advanced = False
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter[0]
                    counter[0] += 1
                    stack.append(child)
                    on.add(child)
                    work.append((child, iter(sorted(succ.get(child, ())))))
                    advanced = True
                    break
                if child in on:
                    low[node] = min(low[node], index[child])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on.discard(member)
                    component.append(member)
                    if member == node:
                        break
                out.append(tuple(sorted(component)))
    return out


class ArchitectureMap:
    def __init__(self, graph: CodeGraph, files: dict | None = None, min_conf=MIN_CONF):
        self.graph, self.files = graph, files or {}
        self.modules = sorted(p for p in graph.facts if _is_source(p))
        self.weights = module_edges(graph, min_conf=min_conf)
        self.deps = {m: {} for m in self.modules}
        for (src, dst), n in self.weights.items():
            if src in self.deps and dst in self.deps:
                self.deps[src][dst] = n
        self.tests_of = {m: set() for m in self.modules}
        for (src, dst), _ in module_edges(graph, tests=True).items():
            if dst in self.tests_of:
                self.tests_of[dst].add(src)
        self.components = strongly_connected(self.modules, self.deps)
        self.component_of = {m: c for c in self.components for m in c}
        self.layer = {}
        for component in self.components:  # dependencies come first
            below = [self.layer[d] for m in component for d in self.deps[m]
                     if d not in component]  # fmt: skip
            level = 1 + max(below) if below else 0
            for m in component:
                self.layer[m] = level
        self._rank = None

    # ---- queries
    def cycles(self):
        return [c for c in self.components if len(c) > 1]

    def dependents(self, path):
        return sorted(m for m, ds in self.deps.items() if path in ds)

    @property
    def rank(self):
        if self._rank is None:
            scores = Counter()
            for symbol_id, score in self.graph.pagerank().items():
                symbol = self.graph.symbols.get(symbol_id)
                if symbol is not None and symbol.path in self.deps:
                    scores[symbol.path] += score
            self._rank = dict(scores)
        return self._rank

    def public(self, path, limit=40):
        """Public top-level functions and classes of a module, and the public methods of its
        public classes, as (qualified name, kind, signature, first doc line)."""
        out = []
        for symbol in sorted((s for s in self.graph.symbols.values() if s.path == path),
                             key=lambda s: s.line):  # fmt: skip
            parts = symbol.q.split(".") if symbol.q else []
            if not parts or any(p.startswith("_") and p != "__init__" for p in parts):
                continue
            if len(parts) > 2 or symbol.kind not in ("class", "function", "method"):
                continue
            doc = (symbol.doc or "").strip().splitlines()
            out.append((symbol.q, symbol.kind, symbol.sig, doc[0][:100] if doc else ""))
        return out[:limit]

    def relevant(self, text: str, k=8):
        """Modules most relevant to free text (a goal), best first, as (path, score)."""
        localizer = Localizer(self.graph, self.files)
        scores = Counter()
        for location in localizer.rank(text, k=60):
            path = location.path
            if path in self.deps:
                scores[path] += location.score
        if not scores:
            return []
        rank = self.rank
        top = max(rank.values(), default=1.0) or 1.0
        best = max(scores.values())
        for path in list(scores):
            scores[path] = scores[path] / best + 0.1 * rank.get(path, 0.0) / top
        return [(p, round(s, 3)) for p, s in scores.most_common(k)]

    # ---- rendering
    def render(self, focus=(), budget=7000) -> str:
        """A budgeted text map: layers, dependencies, cycles, and the public interface of
        the focus modules (or the most central ones)."""
        lines = [f"REPOSITORY ARCHITECTURE: {len(self.modules)} source modules, "
                 f"{sum(len(d) for d in self.deps.values())} module dependencies"]  # fmt: skip
        by_layer = {}
        for m in self.modules:
            by_layer.setdefault(self.layer[m], []).append(m)
        lines.append("Layers (a module depends only on lower layers, except inside a cycle):")
        for level in sorted(by_layer):
            lines.append(f"  L{level}: " + ", ".join(by_layer[level]))
        for cycle in self.cycles():
            lines.append("  import cycle: " + " <-> ".join(cycle))
        focus = list(dict.fromkeys(focus)) or sorted(
            self.modules, key=lambda m: -self.rank.get(m, 0.0))[:6]  # fmt: skip
        for path in focus:
            if path not in self.deps:
                continue
            deps = ", ".join(f"{d} ({n})" for d, n in sorted(self.deps[path].items(),
                                                             key=lambda x: -x[1]))  # fmt: skip
            users = ", ".join(self.dependents(path)) or "none"
            tests = ", ".join(sorted(self.tests_of[path])) or "none"
            lines.append(f"\nMODULE {path} (layer {self.layer[path]})")
            lines.append(f"  uses: {deps or 'nothing in the repository'}")
            lines.append(f"  used by: {users}")
            lines.append(f"  tests: {tests}")
            for q, kind, sig, doc in self.public(path):
                indent = "    " if "." in q else "  "
                lines.append(f"{indent}{sig or kind + ' ' + q}" + (f"  # {doc}" if doc else ""))
        text = "\n".join(lines)
        return text if len(text) <= budget else text[:budget] + "\n...[map truncated]"


def _path(deps, start, goal):
    """Shortest module path start -> ... -> goal over ``deps``, or None."""
    previous, frontier = {start: None}, [start]
    while frontier:
        nxt = []
        for node in frontier:
            for d in sorted(deps.get(node, ())):
                if d not in previous:
                    previous[d] = node
                    if d == goal:
                        path = [d]
                        while previous[path[-1]] is not None:
                            path.append(previous[path[-1]])
                        return path[::-1]
                    nxt.append(d)
        frontier = nxt
    return None


def new_cycles(base: CodeGraph, new: CodeGraph):
    """Dependency cycles a change closes: for each module dependency of ``new`` that ``base``
    does not have and that lies on a cycle, the cycle as a tuple of modules starting with
    the new dependency's source (``a -> b -> ... -> a``). Cycles that existed before, and
    new dependencies inside them that close nothing new, are not reported."""
    # Findings use only edges resolved through scopes, imports or inferred types (>= 0.8):
    # a method matched by name is a guess, and a guess must not become a finding (D68).
    # Found live 2026-11-13: a file handle's `.truncate()` matched `Table.truncate` by name,
    # and a correct fix was refused five times.
    before = ArchitectureMap(base, min_conf=CHECK_CONFIDENCE)
    after = ArchitectureMap(new, min_conf=CHECK_CONFIDENCE)
    out = []
    for src, targets in after.deps.items():
        for dst in sorted(targets):
            if dst in before.deps.get(src, {}):
                continue
            if before.component_of.get(src) is not None and before.component_of.get(
                    src) == before.component_of.get(dst) and len(before.component_of[src]) > 1:
                continue  # both were already on one cycle
            back = _path(after.deps, dst, src)
            if back:
                out.append(tuple([src] + back))
    return out


# ---- interface contracts

_ENTRY = re.compile(r"^\s*([\w./-]+\.py)::([A-Za-z_][\w.]*)\s*(?:\((.*)\))?\s*$", re.S)


@dataclass(frozen=True)
class Provision:
    path: str
    q: str
    params: tuple | None  # ((name, optional), ...); None: existence only
    raw: str

    @property
    def id(self):
        return sid(self.path, self.q)


def _split_params(text):
    out, depth, current = [], 0, ""
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(current)
            current = ""
        else:
            current += ch
    if current.strip():
        out.append(current)
    return [p.strip() for p in out if p.strip()]


def parse_provision(entry: str) -> Provision:
    """``path.py::Qual.name(a, b=..., *, c)``; the parenthesised part is optional. Raises
    ValueError with a message meant for the planner."""
    match = _ENTRY.match(entry or "")
    if not match:
        raise ValueError(f"contract entry {entry!r} is not of the form "
                         "'path/to/module.py::Name' or 'path/to/module.py::Class.method(a, b=...)'")
    path, q, raw_params = match.groups()
    if raw_params is None:
        return Provision(path, q, None, entry)
    params = []
    for part in _split_params(raw_params):
        if part in ("*", "/"):
            continue
        name = part.split("=", 1)[0].split(":", 1)[0].strip()
        if not re.fullmatch(r"\*{0,2}[A-Za-z_]\w*", name):
            raise ValueError(f"contract entry {entry!r}: parameter {part!r} is not a name")
        params.append((name, "=" in part))
    return Provision(path, q, tuple(params), entry)


def _implemented(params):
    """((name, optional), ...) of a graph ``params`` record, in binding order."""
    pos, required = params.get("pos") or [], params.get("required", 0)
    out = [(n, i >= required) for i, n in enumerate(pos)]
    if params.get("vararg"):
        out.append(("*args", True))
    kwrequired = set(params.get("kwrequired") or [])
    out += [(n, n not in kwrequired) for n in params.get("kwonly") or []]
    if params.get("kwarg"):
        out.append(("**kwargs", True))
    return out


def _star(name):
    """Variadic parameters compare by kind, not name: ``*items`` is ``*args``."""
    if name.startswith("**"):
        return "**kwargs"
    return "*args" if name.startswith("*") else name


def _strip_receiver(params):
    return [p for i, p in enumerate(params) if not (i == 0 and p[0] in ("self", "cls"))]


def _reexported(graph: CodeGraph, provision):
    """The symbol id a module's imported name resolves to (``q`` may continue into a class's
    members), or None."""
    head, *rest = provision.q.split(".")
    try:
        value = graph._module_attr(provision.path, head)
    except (KeyError, AttributeError, TypeError):
        return None
    if value is None or value.kind != "sym" or value.ref not in graph.symbols:
        return None
    target = value.ref
    for part in rest:
        target = graph._class_attr(target, part)
        if target is None:
            return None
    return target


_PROPERTY_BINDING = re.compile(r"^\w+ = (?:[\w.]*\bproperty\(|[\w.]+\(.*\bfget=)")


def _property_binding(symbol) -> bool:
    """D255 (live 11-23: a read-only property bound as ``contract = _ReadOnlyProperty(fget=...,
    fset=...)`` failed a ``ChainLog.contract(self)`` contract after every test passed): a class
    attribute bound to ``property(...)`` or to a call given ``fget=``."""
    return (symbol.kind == "variable" and "." in symbol.q
            and bool(_PROPERTY_BINDING.match(symbol.sig or "")))


def check_contract(graph: CodeGraph, entries) -> list[str]:
    """Problems with a tree against contract entries ([] when every entry is met)."""
    problems = []
    for entry in entries:
        try:
            provision = parse_provision(entry)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        symbol, target = graph.symbols.get(provision.id), provision.id
        if symbol is None:
            # D92: a name the module imports (a package re-export, `from .x import Y` in
            # __init__.py) provides `module::Y` as well as its definition does (found live:
            # a correct tinydb-transactions change was refused for `__init__.py::Transaction`)
            target = _reexported(graph, provision)
            symbol = graph.symbols.get(target) if target else None
        if symbol is None:
            problems.append(f"{entry}: {provision.q} is not defined in {provision.path}")
            continue
        if provision.params is None:
            continue
        if symbol.kind == "class":
            init = graph._class_attr(target, "__init__")
            target = init or target
        params = callable_params(graph, target)
        if params is None and _property_binding(symbol) and not _strip_receiver(
                list(provision.params)):  # fmt: skip
            continue  # D255: `name = property(...)` / `X(fget=...)` meets `name(self)`
        if params is None:
            problems.append(f"{entry}: the parameters of {provision.q} cannot be determined")
            continue
        have = _strip_receiver(_implemented(params))
        want = [(_star(n), o) for n, o in _strip_receiver(list(provision.params))]
        names_have, names_want = [n for n, _ in have], [n for n, _ in want]
        if names_have != names_want:
            problems.append(f"{entry}: {provision.q} has parameters ({', '.join(names_have)}),"
                            f" the contract states ({', '.join(names_want)})")
            continue
        for (name, optional), (_, implemented_optional) in zip(want, have, strict=True):
            if optional and not implemented_optional:
                problems.append(f"{entry}: parameter {name} must be optional")
    return problems
