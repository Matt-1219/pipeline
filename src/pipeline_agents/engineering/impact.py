"""Change impact, test selection and cross-module consistency diagnostics (ADR-044).

Given the code graph before and after a change:

- ``delta`` names the symbols added, removed and modified, and whose signature changed;
- ``impact`` walks the reference graph backwards from them to everything that depends on the
  change, and selects the tests that reach it (symbol-level reach first; the importing test
  modules as the stated fallback);
- ``diagnostics`` finds consistency defects no single-file check can see: a call that no
  longer fits its callee's signature, an import or attribute of something that no longer
  exists, an undefined name, a file that no longer parses.

Diagnostics are reported as the *difference* against the base tree (the rule SWE-agent's
edit command applies to lint output): a finding that already existed is not the change's
fault and is not shown to the model. They are deterministic evidence for the editing agent
and for review; they never replace the tests.
"""

from dataclasses import dataclass, field

from .codegraph import CodeGraph, build, is_test_path, sid

# Confidence an edge needs before a call is checked against its callee's signature. A
# receiver typed by inference (0.8) is included; a by-name match (0.6) never is.
CHECK_CONFIDENCE = 0.8
# Confidence for impact propagation and test selection: by-name matches of a unique method
# (0.6) are included, ambiguous ones (0.3) are not.
IMPACT_CONFIDENCE = 0.5


@dataclass(frozen=True)
class Delta:
    added: tuple = ()
    removed: tuple = ()
    modified: tuple = ()
    signature_changed: tuple = ()
    files: tuple = ()  # paths whose facts differ (including non-symbol module code)

    @property
    def changed(self):
        return tuple(dict.fromkeys(self.added + self.modified + self.removed))

    def __bool__(self):
        return bool(self.changed or self.files)


def _leafmost(ids):
    """Drop a container from a changed set when one of its members is in the set: the member
    is the precise location (a class's hash covers its whole body)."""
    ids = set(ids)
    return {i for i in ids if not any(j != i and j.startswith(i + ".") for j in ids)}


def delta(base: CodeGraph, new: CodeGraph) -> Delta:
    """Symbols that differ between two graphs, by content hash."""
    b = {i: s for i, s in base.symbols.items() if s.kind != "module"}
    n = {i: s for i, s in new.symbols.items() if s.kind != "module"}
    added = _leafmost(set(n) - set(b))
    removed = _leafmost(set(b) - set(n))
    modified = _leafmost(i for i in set(b) & set(n) if b[i].hash != n[i].hash)
    signature = sorted(i for i in set(b) & set(n)
                       if b[i].kind in ("function", "method") and b[i].sig != n[i].sig)  # fmt: skip
    files = sorted(p for p in set(base.facts) | set(new.facts)
                   if base.facts.get(p) != new.facts.get(p))  # fmt: skip
    return Delta(tuple(sorted(added)), tuple(sorted(removed)), tuple(sorted(modified)),
                 tuple(signature), tuple(files))  # fmt: skip


@dataclass
class Impact:
    delta: Delta
    dependents: dict = field(default_factory=dict)  # symbol id -> (distance, confidence)
    tests: list = field(default_factory=list)  # (test symbol id, distance, confidence)
    fallback_tests: list = field(default_factory=list)  # test paths importing changed modules
    callers: dict = field(default_factory=dict)  # changed symbol id -> direct user ids

    def test_files(self, limit=None):
        """Test files to run, most relevant first: symbol-level reach, then the import
        fallback."""
        order = {}
        for test, distance, _conf in self.tests:
            path = test.split("::", 1)[0]
            order[path] = min(order.get(path, 99), distance)
        ranked = sorted(order, key=lambda p: (order[p], p))
        ranked += [p for p in self.fallback_tests if p not in order]
        return ranked[:limit] if limit else ranked

    def summary(self, limit=12) -> str:
        d = self.delta
        lines = [f"changed symbols: {len(d.modified)} modified, {len(d.added)} added, "
                 f"{len(d.removed)} removed; signature changed: {len(d.signature_changed)}"]
        for cid in d.changed[:limit]:
            users = self.callers.get(cid, ())
            where = sorted({u.split("::", 1)[0] for u in users})
            lines.append(f"  {cid}: {len(users)} direct users in {len(where)} files"
                         + (f" ({', '.join(where[:4])}{', ...' if len(where) > 4 else ''})"
                            if where else ""))  # fmt: skip
        production = [i for i in self.dependents if not is_test_path(i.split("::", 1)[0])]
        lines.append(f"transitively affected: {len(production)} production symbols, "
                     f"{len(self.tests)} tests reach the change"
                     + (f"; {len(self.fallback_tests)} more test files import a changed module"
                        if self.fallback_tests else ""))  # fmt: skip
        return "\n".join(lines)


def impact(base: CodeGraph, new: CodeGraph, d: Delta | None = None, max_depth=8) -> Impact:
    """Everything that depends on the change. Users are taken from both graphs: the base
    graph knows who used a removed or rewritten symbol, the new graph who uses an added one."""
    d = d or delta(base, new)
    out = Impact(d)
    roots_new = [i for i in d.added + d.modified if i in new.symbols]
    roots_base = [i for i in d.removed + d.modified if i in base.symbols]
    for graph, roots in ((new, roots_new), (base, roots_base)):
        for node, (distance, conf) in graph.dependents(roots, IMPACT_CONFIDENCE,
                                                       max_depth).items():  # fmt: skip
            best = out.dependents.get(node)
            if best is None or distance < best[0]:
                out.dependents[node] = (distance, conf)
        for r in roots:
            users = {e.src for e in graph.users(r, IMPACT_CONFIDENCE) if e.src != r}
            out.callers[r] = sorted(set(out.callers.get(r, ())) | users)
    tests = {}
    for node, (distance, conf) in out.dependents.items():
        sym = new.symbols.get(node)
        if sym is not None and sym.is_test:
            tests[node] = (distance, conf)
    out.tests = sorted(((t, dist, conf) for t, (dist, conf) in tests.items()),
                       key=lambda x: (x[1], -x[2], x[0]))  # fmt: skip
    reached = {t.split("::", 1)[0] for t in tests}
    changed_paths = {i.split("::", 1)[0] for i in d.changed} | set(d.files)
    fallback = set()
    for path in changed_paths:
        if path not in new.facts:
            continue
        if is_test_path(path):
            fallback.add(path)  # a changed test file always runs
        fallback |= {p for p in new.importers(path) if is_test_path(p)}
    out.fallback_tests = sorted(fallback - reached)
    return out


# --------------------------------------------------------------------------- diagnostics


@dataclass(frozen=True)
class Diagnostic:
    # kind: syntax, call-arity, call-keyword, call-missing, dangling-import,
    # dangling-attribute, undefined-name, incomplete (a new stub body)
    kind: str
    path: str
    line: int
    scope: str  # qualified name of the code containing the problem ("" = module level)
    message: str

    @property
    def key(self):
        """Identity without the line number, so unrelated line shifts do not make an old
        finding look new."""
        return (self.kind, self.path, self.scope, self.message)

    def render(self):
        where = f"{self.path}:{self.line}" + (f" in {self.scope}" if self.scope else "")
        return f"[{self.kind}] {where}: {self.message}"


def callable_params(graph: CodeGraph, symbol_id):
    """Parameters of a function or method, or of a dataclass's generated ``__init__``
    (None when unknown, for example a class whose constructor is inherited from outside)."""
    sym = graph.symbols.get(symbol_id)
    if sym is None:
        return None
    if sym.kind in ("function", "method"):
        return sym.params
    if sym.kind != "class" or graph._class_attr(symbol_id, "__init__"):
        return None
    fields, kw_only, is_dataclass = [], False, False
    for cid in reversed(graph.mro(symbol_id)):
        c = graph.symbols[cid]
        raw = graph._raw.get((c.path, c.q), {})
        if "fields" in raw:
            is_dataclass = True
            kw_only = kw_only or raw.get("kw_only", False)
            for name, has_default in raw["fields"]:
                fields = [f for f in fields if f[0] != name] + [(name, has_default)]
    if not is_dataclass:
        return None
    names = [n for n, _ in fields]
    if kw_only:
        return {"pos": [], "required": 0, "posonly": 0, "kwonly": names,
                "kwrequired": [n for n, has_default in fields if not has_default],
                "vararg": False, "kwarg": False}  # fmt: skip
    # positional parameters are required up to the last field without a default
    last_required = max((i for i, (_, has_default) in enumerate(fields) if not has_default),
                        default=-1)  # fmt: skip
    return {"pos": names, "required": last_required + 1, "posonly": 0, "kwonly": [],
            "kwrequired": [], "vararg": False, "kwarg": False}  # fmt: skip


def check_call(params, nargs, kwargs, bound, name):
    """(kind, message) for each way a call cannot bind to ``params`` (empty when it fits)."""
    pos = list(params["pos"])
    required = params["required"]
    posonly = params["posonly"]
    if bound and pos:
        pos, required, posonly = pos[1:], max(0, required - 1), max(0, posonly - 1)
    problems = []
    if nargs > len(pos) and not params["vararg"]:
        problems.append(("call-arity", f"{name}() takes {len(pos)} positional argument"
                         f"{'s' if len(pos) != 1 else ''} but {nargs} are passed"))  # fmt: skip
    keywordable = set(pos[posonly:]) | set(params["kwonly"])
    unexpected = [k for k in kwargs if k not in keywordable]
    if unexpected and not params["kwarg"]:
        problems.append(("call-keyword", f"{name}() has no parameter "
                         f"{', '.join(repr(k) for k in unexpected)}"))  # fmt: skip
    supplied = set(pos[:nargs]) | set(kwargs)
    missing = [p for p in pos[:required] if p not in supplied]
    missing += [k for k in params["kwrequired"] if k not in kwargs]
    if missing:
        problems.append(("call-missing", f"{name}() is called without required "
                         f"{', '.join(repr(m) for m in missing)}"))  # fmt: skip
    return problems


def diagnostics(graph: CodeGraph, paths=None) -> list[Diagnostic]:
    """Consistency findings of one tree. ``paths`` limits the *sites* examined (callers,
    importers); callees anywhere are considered."""
    found = []
    for path, facts in graph.facts.items():
        if facts.get("error") and (paths is None or path in paths):
            found.append(Diagnostic("syntax", path, 0, "", facts["error"]))
    for e in graph.edges:
        if e.kind != "call" or e.conf < CHECK_CONFIDENCE or e.star or e.nargs is None:
            continue
        src = graph.symbols[e.src]
        if paths is not None and src.path not in paths:
            continue
        dst = graph.symbols[e.dst]
        if dst.kind == "class":
            params, bound = callable_params(graph, e.dst), False
        elif dst.kind in ("function", "method"):
            params, bound = dst.params, e.bound
            if dst.kind == "method" and not e.bound:
                # `Class.method(instance, ...)`: unbound access; only a static method's
                # parameters line up with the arguments as written
                if "staticmethod" not in graph._decorators(e.dst):
                    continue
        else:
            continue
        if params is None:
            continue
        for kind, message in check_call(params, e.nargs, e.kwargs, bound, dst.q):
            found.append(Diagnostic(kind, src.path, e.line, src.q,
                                    f"{message} (defined at {dst.path}:{dst.line}: "
                                    f"{dst.sig[:120]})"))  # fmt: skip
    for path, scope, chain, line, kind in graph.unresolved:
        if paths is not None and path not in paths:
            continue
        if kind == "import":
            message = f"cannot import name {chain[1]!r} from {chain[0]!r}: it is not defined"
            found.append(Diagnostic("dangling-import", path, line, scope, message))
        elif kind == "attribute":
            target = graph._lookup(path, scope, chain[0])
            where = target.ref if target is not None else chain[0]
            message = f"{'.'.join(chain)}: module {where} has no attribute {chain[1]!r}"
            found.append(Diagnostic("dangling-attribute", path, line, scope, message))
        elif kind == "name":
            found.append(Diagnostic("undefined-name", path, line, scope,
                                    f"name {chain[0]!r} is not defined"))  # fmt: skip
    return found


def new_diagnostics(base: CodeGraph, new: CodeGraph) -> list[Diagnostic]:
    """Findings present after the change and absent before it."""
    before = {d.key for d in diagnostics(base)}
    seen, out = set(), []
    for d in diagnostics(new):
        if d.key not in before and d.key not in seen:
            seen.add(d.key)
            out.append(d)
    return sorted(out, key=lambda d: (d.path, d.line, d.kind))


_STUB_EXEMPT_DECORATORS = ("abstractmethod", "overload", "abstractproperty")


def _is_stub(body):
    """A body that does nothing but ``pass``, ``...`` or ``raise NotImplementedError``
    (a docstring before it does not count)."""
    import ast

    stmts = [b for b in body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant)
                                     and isinstance(b.value.value, str))]  # fmt: skip
    if len(stmts) != 1:
        return False
    only = stmts[0]
    if isinstance(only, ast.Pass):
        return True
    if isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and (
            only.value.value is Ellipsis):  # fmt: skip
        return True
    if isinstance(only, ast.Raise) and only.exc is not None:
        exc = only.exc.func if isinstance(only.exc, ast.Call) else only.exc
        return isinstance(exc, ast.Name) and exc.id == "NotImplementedError"
    return False


def stubs(text: str) -> dict:
    """Qualified name -> line of every function or method whose body is a stub, except
    abstract methods, overloads and members of Protocol or ABC classes."""
    import ast

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    out = {}

    def names(nodes):
        return {n.id if isinstance(n, ast.Name) else getattr(n, "attr", "") for n in nodes}

    def walk(nodes, prefix, exempt):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                bases = names(node.bases)
                walk(node.body, prefix + node.name + ".",
                     exempt or bool(bases & {"Protocol", "ABC"}))  # fmt: skip
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decorators = names(d.func if isinstance(d, ast.Call) else d
                                   for d in node.decorator_list)  # fmt: skip
                if not exempt and not decorators & set(_STUB_EXEMPT_DECORATORS) and (
                        _is_stub(node.body)):  # fmt: skip
                    out[prefix + node.name] = node.lineno
                walk(node.body, prefix + node.name + ".", exempt)

    walk(tree.body, "", False)
    return out


def new_stubs(base_files: dict, files: dict, paths) -> list[Diagnostic]:
    """Incomplete implementations a change introduces: stub bodies in ``paths`` that were
    not stubs (or did not exist) in the base tree."""
    found = []
    for path in sorted(paths):
        if not path.endswith(".py") or path not in files or is_test_path(path):
            continue  # test doubles legitimately do nothing
        before = stubs(base_files.get(path, ""))
        for q, line in stubs(files[path]).items():
            if q not in before:
                found.append(Diagnostic("incomplete", path, line, q,
                                        f"{q} has no implementation (its body only passes or "
                                        "raises NotImplementedError)"))  # fmt: skip
    return found


def unit_id(graph: CodeGraph, symbol_id, style="unittest"):
    """The test runner's name for a test symbol.

    unittest: ``package.module.Class.method`` relative to the repository root;
    pytest: ``path::Class::method``."""
    sym = graph.symbols[symbol_id]
    if style == "pytest":
        return sym.path + "::" + sym.q.replace(".", "::")
    return f"{sym.path[:-3].replace('/', '.')}.{sym.q}"


__all__ = ["Delta", "Diagnostic", "Impact", "callable_params", "check_call", "delta",
           "diagnostics", "impact", "new_diagnostics", "new_stubs", "sid", "stubs",
           "unit_id"]  # fmt: skip


def _module_residue(text):
    """Module-level code with every top-level def and class reduced to its name: what a
    change outside all symbols alters."""
    import ast

    tree = ast.parse(text)
    body = [ast.Name(n.name) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                ast.ClassDef)) else n for n in tree.body]
    return ast.dump(ast.Module(body=body, type_ignores=[]))


def changed_units(path, before, after):
    """The code units of ``path`` that differ between two texts: leafmost symbol ids, plus
    ``path::<module>`` when module-level code outside every symbol differs."""
    old, new = build({path: before}), build({path: after})
    units = set(delta(old, new).changed)
    if _module_residue(before) != _module_residue(after):
        units.add(sid(path, "<module>"))
    return units


def _related(a, b):
    return a == b or a.startswith(b + ".") or b.startswith(a + ".")


def overlapping_changes(base: dict, ours: dict, theirs: dict) -> list[str]:
    """Why two changes to the same files may not be merged (D76), or [] when they touch
    disjoint code units. ``base``, ``ours`` and ``theirs`` map each shared path to its text
    (absent when that side deleted it). A unit both sides changed, or a container one side
    changed while the other changed a member, is an overlap; so is any shared file that is
    not Python, was added or deleted, or does not parse. Git's own merge must also be clean;
    this is the stricter, semantic condition on top of it."""
    reasons = []
    for path in sorted(set(base) | set(ours) | set(theirs)):
        texts = [d.get(path) for d in (base, ours, theirs)]
        if not path.endswith(".py"):
            reasons.append(f"{path}: changed by both, not Python")
            continue
        if any(t is None for t in texts):
            reasons.append(f"{path}: added or deleted by one side")
            continue
        try:
            mine = changed_units(path, texts[0], texts[1])
            other = changed_units(path, texts[0], texts[2])
            # D124: units whose final text differs between the two sides; a unit both sides
            # changed to the same text is one change made twice, not an overlap (2026-11-15:
            # an Ornith repair also fixed the defect of another task, line for line, and that
            # task's approved candidate was refused and sent back for another 27B attempt)
            between = changed_units(path, texts[1], texts[2])
        except SyntaxError:
            reasons.append(f"{path}: does not parse")
            continue
        both = sorted({a for a in mine for b in other if _related(a, b)
                       and any(_related(a, c) or _related(b, c) for c in between)})
        if both:
            reasons.append(f"{path}: both changed {', '.join(u.split('::')[1] for u in both)}")
    return reasons
