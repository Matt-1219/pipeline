"""Symbol-level code graph of a Python tree (stdlib ``ast`` only; ADR-044).

``repomap`` knows which module imports which. This module knows which *symbol* uses which:
every function, method, class and module-level variable, and the references between them,
resolved statically through scopes, imports, class hierarchies and a small amount of local
type inference (constructor assignments, annotations, ``self.x = ...``).

Two stages, so that cost follows the change:

1. ``extract(source)`` reduces one file to JSON facts (symbols, imports, reference chains,
   variable types). It depends on that file alone, so it is cached by blob id.
2. ``CodeGraph(facts)`` resolves the chains across files into edges. It is rebuilt whenever
   any file changes; on this repository (about 40k lines) that takes about a second.

Every edge carries a confidence: 1.0 for a reference resolved through scopes and imports,
0.8 through an inferred type, at most 0.6 for a method matched by name alone. Consumers
(impact analysis, call-compatibility diagnostics) state which confidence they require.

Static analysis of Python is necessarily incomplete (dynamic dispatch, ``getattr``,
monkeypatching). The graph is evidence for selection and diagnostics; it never replaces
running the tests.
"""

import ast
import builtins
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

ANALYZER_VERSION = "cg5"  # cg5: D246 (property accessors are symbols of their own)
SOURCE_ROOTS = ("", "src/", "lib/")
CALL = "()"  # chain element: "the result of calling what precedes"
UNKNOWN = "?"  # chain head that is not a name (subscript, literal, ...)

# Attribute names so common on builtins that a by-name match would be noise.
COMMON_ATTRS = frozenset(
    "append extend insert remove pop clear index count sort reverse copy get items keys "
    "values update setdefault add discard union intersection difference join split strip "
    "lstrip rstrip startswith endswith replace format encode decode lower upper title "
    "read write close open seek tell flush readline readlines exists mkdir is_file is_dir "
    "read_text write_text read_bytes write_bytes unlink glob rglob resolve relative_to "
    "with_suffix with_name parent name stem suffix parts group groups match search findall "
    "finditer sub fullmatch start end span acquire release wait set is_set put get_nowait "
    "result done cancel running submit map shutdown fetchone fetchall execute commit "
    "rollback cursor total_seconds isoformat timestamp strftime date time year month day "
    "partition rpartition splitlines zfill center ljust rjust find rfind isdigit isalpha "
    "isupper islower isidentifier popitem fromkeys most_common elements total seconds "
    "exception args kwargs send recv connect bind listen accept shape dtype size tolist "
    "mean sum min max std var any all astype reshape flatten item fill run check poll kill "
    "terminate communicate returncode stdout stderr pid".split()
)
_BUILTINS = frozenset(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__",
                                        "__spec__", "__path__", "__class__", "__builtins__",
                                        "__debug__", "__loader__", "__qualname__",
                                        "__module__", "__annotations__", "__dict__"}
_TEST_FILE = re.compile(r"(^|/)(test_[^/]*|[^/]*_test)\.py$")


def is_test_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return "tests" in parts[:-1] or "test" in parts[:-1] or bool(_TEST_FILE.search(path))


# --------------------------------------------------------------------------- extraction


def chain_of(node):
    """A dotted chain for a name, attribute access or call expression, else None.

    ``a.b(c).d`` is ``["a", "b", "()", "d"]``. An attribute of something that is not a chain
    (a subscript, a literal) starts with ``"?"`` so the attribute name survives for by-name
    matching."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        base = chain_of(node.value)
        return (base if base is not None else [UNKNOWN]) + [node.attr]
    if isinstance(node, ast.Call):
        base = chain_of(node.func)
        return None if base is None else base + [CALL]
    if isinstance(node, ast.Await):
        return chain_of(node.value)
    return None


def annotation_chain(node):
    """The class a type annotation names, as a chain: ``Store``, ``Store | None``,
    ``Optional[Store]``, ``"Store"`` and ``pkg.Store`` all give the chain of ``Store``.
    Containers (``list[Store]``) give None: an element type is not the variable's type."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        for side in (node.left, node.right):
            if not (isinstance(side, ast.Constant) and side.value is None):
                return annotation_chain(side)
        return None
    if isinstance(node, ast.Subscript):
        head = chain_of(node.value)
        if head and head[-1] == "Optional":
            return annotation_chain(node.slice)
        return None
    chain = chain_of(node)
    if chain and CALL not in chain and UNKNOWN not in chain:
        return chain
    return None


def _signature(node):
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {node.name}({ast.unparse(node.args)}){returns}"


def _params(node):
    a = node.args
    pos = [x.arg for x in a.posonlyargs + a.args]
    return {
        "pos": pos,
        "required": len(pos) - len(a.defaults),
        "posonly": len(a.posonlyargs),
        "kwonly": [x.arg for x in a.kwonlyargs],
        "kwrequired": [x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults, strict=True)
                       if d is None],  # fmt: skip
        "vararg": a.vararg is not None,
        "kwarg": a.kwarg is not None,
    }


def _digest(node):
    return hashlib.sha1(ast.dump(node).encode()).hexdigest()[:16]


def _doc(node):
    try:
        text = ast.get_docstring(node) or ""
    except TypeError:
        return ""
    return text.strip().splitlines()[0][:160] if text.strip() else ""



def _property_accessor(node) -> str | None:
    """"setter" or "deleter" for a def decorated ``@<its own name>.setter``/``.deleter``."""
    for d in getattr(node, "decorator_list", ()):
        if (isinstance(d, ast.Attribute) and d.attr in ("setter", "deleter")
                and isinstance(d.value, ast.Name) and d.value.id == node.name):
            return d.attr
    return None

class _Locals(ast.NodeVisitor):
    """Names bound in one function body (not in nested functions or classes)."""

    def __init__(self):
        # names: plain bindings; defs: nested definitions and imports (still resolvable)
        self.names, self.declared, self.defs = set(), set(), set()

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names.add(node.id)

    def visit_Global(self, node):
        self.declared.update(node.names)

    visit_Nonlocal = visit_Global

    def visit_FunctionDef(self, node):
        self.defs.add(node.name)

    visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef

    def visit_Lambda(self, node):
        pass

    def visit_ExceptHandler(self, node):
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)

    def visit_alias(self, node):
        self.defs.add((node.asname or node.name).split(".")[0])


def _function_locals(node):
    v = _Locals()
    for stmt in [*node.body, *node.decorator_list]:  # a decorator may hold a comprehension
        v.visit(stmt)
    a = node.args
    params = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    params += [x.arg for x in (a.vararg, a.kwarg) if x is not None]
    return (v.names | set(params)) - v.declared - v.defs


class _Extractor(ast.NodeVisitor):
    def __init__(self):
        self.symbols, self.imports, self.refs = [], [], []
        self.vars, self.attrs = {}, {}
        self.stack = []  # (kind, name, locals)
        self._seen_loads = set()

    # ---- scope helpers
    @property
    def scope(self):
        return ".".join(name for _, name, _ in self.stack)

    def _function(self):
        for kind, name, local in reversed(self.stack):
            if kind == "func":
                return name, local
        return None, None

    def _class(self):
        """Qualified name of the class whose method body we are in, or None."""
        if len(self.stack) >= 2 and self.stack[-1][0] == "func" and self.stack[-2][0] == "class":
            return ".".join(n for _, n, _ in self.stack[:-1])
        return None

    def _is_local(self, name):
        """Bound in this function or an enclosing one (closures), so not a module name."""
        return any(local is not None and name in local for _, _, local in self.stack)

    # ---- recording
    def _ref(self, chain, node, kind, call=None):
        if not chain or chain == [UNKNOWN]:
            return
        if len(chain) == 1 and self._is_local(chain[0]):
            return  # a local callable or closure variable: not a module-level name
        entry = {"s": self.scope, "c": chain, "l": node.lineno, "k": kind}
        if call is not None:
            entry["n"] = len([a for a in call.args if not isinstance(a, ast.Starred)])
            entry["kw"] = [k.arg for k in call.keywords if k.arg]
            entry["st"] = any(isinstance(a, ast.Starred) for a in call.args) or any(
                k.arg is None for k in call.keywords
            )
        elif kind == "load":
            key = (self.scope, tuple(chain))
            if key in self._seen_loads:
                return
            self._seen_loads.add(key)
        self.refs.append(entry)

    def _type(self, name, chain):
        if chain:
            self.vars.setdefault(self.scope, {}).setdefault(name, chain)

    def _attr_type(self, attr, chain):
        cls = self._class()
        if cls and chain:
            self.attrs.setdefault(cls, {}).setdefault(attr, chain)

    def _descend(self, node):
        """Visit what lies inside a chain expression: inner calls and non-chain parts."""
        while isinstance(node, (ast.Attribute, ast.Await)):
            node = node.value
        if isinstance(node, ast.Call):
            self.visit(node)
        elif not isinstance(node, ast.Name):
            self.visit(node)

    # ---- definitions
    def _symbol(self, node, kind, **extra):
        name = node.name
        accessor = _property_accessor(node)
        if accessor:
            # D246 (live 11-22): a `@x.setter`/`@x.deleter` def must not replace the property `x`
            # (ChainLog.table read as (self, value) failed a correct objective's contract check)
            name = f"{node.name}.{accessor}"
        q = f"{self.scope}.{name}" if self.scope else name
        start = min([d.lineno for d in node.decorator_list] + [node.lineno])
        self.symbols.append({"q": q, "kind": kind, "line": node.lineno, "start": start,
                             "end": node.end_lineno, "doc": _doc(node), "hash": _digest(node),
                             "decorators": [ast.unparse(d)[:80] for d in node.decorator_list],
                             **extra})  # fmt: skip
        return q

    def visit_FunctionDef(self, node):
        in_class = bool(self.stack) and self.stack[-1][0] == "class"
        kind = "method" if in_class else "function"
        self._symbol(node, kind, sig=_signature(node), params=_params(node),
                     returns=annotation_chain(node.returns))  # fmt: skip
        self.stack.append(("func", node.name, _function_locals(node)))
        # Decorators, defaults and annotations belong to the function for impact purposes.
        for d in node.decorator_list:
            chain = chain_of(d.func if isinstance(d, ast.Call) else d)
            self._ref(chain, d, "deco")
            self._descend(d.func if isinstance(d, ast.Call) else d)
            if isinstance(d, ast.Call):
                for part in [*d.args, *[k.value for k in d.keywords]]:
                    self.visit(part)
        a = node.args
        for arg in a.posonlyargs + a.args + a.kwonlyargs:
            chain = annotation_chain(arg.annotation)
            if chain:
                self._type(arg.arg, chain)
                self._ref(chain, arg, "load")
        for default in [*a.defaults, *[d for d in a.kw_defaults if d is not None]]:
            self.visit(default)
        if node.returns is not None:
            chain = annotation_chain(node.returns)
            if chain:
                self._ref(chain, node, "load")
        for stmt in node.body:
            self.visit(stmt)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        bases = [c for c in (chain_of(b) for b in node.bases) if c and CALL not in c]
        text = ", ".join(ast.unparse(b) for b in node.bases)
        extra = {}
        if any("dataclass" in ast.unparse(d) for d in node.decorator_list):
            # the generated __init__: annotated class-body names in order (ClassVar excluded)
            extra["fields"] = [
                [stmt.target.id, stmt.value is not None]
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
                and "ClassVar" not in ast.unparse(stmt.annotation)
            ]
            extra["kw_only"] = any("kw_only=True" in ast.unparse(d).replace(" ", "")
                                   for d in node.decorator_list)  # fmt: skip
        self._symbol(node, "class", sig=f"class {node.name}({text})" if text
                     else f"class {node.name}", bases=bases, **extra)  # fmt: skip
        self.stack.append(("class", node.name, None))
        for b in node.bases:
            self._ref(chain_of(b), b, "base")
        for d in node.decorator_list:
            self._ref(chain_of(d.func if isinstance(d, ast.Call) else d), d, "deco")
        for stmt in node.body:
            self.visit(stmt)
        self.stack.pop()

    def visit_Lambda(self, node):
        a = node.args
        names = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
        names |= {x.arg for x in (a.vararg, a.kwarg) if x is not None}
        for default in [*a.defaults, *[d for d in a.kw_defaults if d is not None]]:
            self.visit(default)
        inner = _Locals()
        inner.visit(node.body)  # comprehension variables inside the lambda body
        self.stack.append(("func", "<lambda>", names | inner.names))
        self.visit(node.body)
        self.stack.pop()

    # ---- imports
    def visit_Import(self, node):
        for a in node.names:
            if a.asname:
                alias, module = a.asname, a.name
            else:
                alias = module = a.name.split(".")[0]
            self.imports.append({"s": self.scope, "alias": alias, "module": module,
                                 "name": None, "level": 0, "l": node.lineno})  # fmt: skip

    def visit_ImportFrom(self, node):
        for a in node.names:
            if a.name == "*":
                continue
            self.imports.append({"s": self.scope, "alias": a.asname or a.name,
                                 "module": node.module or "", "name": a.name,
                                 "level": node.level, "l": node.lineno})  # fmt: skip

    # ---- assignments (variables and types)
    def _bind(self, target, value, annotation=None):
        chain = annotation_chain(annotation) if annotation is not None else None
        if chain is None and value is not None:
            vc = chain_of(value)
            if vc and UNKNOWN not in vc:
                if vc[-1] == CALL:
                    chain = vc
                elif len(vc) == 1 and self._function()[0]:
                    # `self.store = store`: the attribute has the parameter's type
                    chain = self.vars.get(self.scope, {}).get(vc[0])
        if isinstance(target, ast.Name):
            if not self.stack or self.stack[-1][0] == "class":
                q = f"{self.scope}.{target.id}" if self.scope else target.id
                if not any(s["q"] == q for s in self.symbols):
                    text = ast.unparse(value) if value is not None else ""
                    self.symbols.append({
                        "q": q, "kind": "variable", "line": target.lineno,
                        "end": getattr(value, "end_lineno", None) or target.lineno, "doc": "",
                        "hash": _digest(value) if value is not None else "",
                        "decorators": [],
                        "sig": f"{target.id} = {text[:90]}{'...' if len(text) > 90 else ''}"})
                if self.stack and chain:  # class attribute
                    self.attrs.setdefault(self.scope, {}).setdefault(target.id, chain)
            self._type(target.id, chain)
        elif (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
              and target.value.id == "self"):  # fmt: skip
            self._attr_type(target.attr, chain)

    def visit_Assign(self, node):
        for target in node.targets:
            if isinstance(target, (ast.Tuple, ast.List)):
                for element in target.elts:
                    self._bind(element, None)
            else:
                self._bind(target, node.value)
            self.visit(target)
        self.visit(node.value)

    def visit_AnnAssign(self, node):
        self._bind(node.target, node.value, node.annotation)
        chain = annotation_chain(node.annotation)
        if chain:
            self._ref(chain, node, "load")
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)

    def visit_With(self, node):
        for item in node.items:
            if item.optional_vars is not None:
                self._bind(item.optional_vars, item.context_expr)
                self.visit(item.optional_vars)
            self.visit(item.context_expr)
        for stmt in node.body:
            self.visit(stmt)

    visit_AsyncWith = visit_With

    # ---- references
    def visit_Call(self, node):
        chain = chain_of(node.func)
        if chain is not None:
            self._ref(chain, node, "call", call=node)
            self._descend(node.func)
        else:
            self.visit(node.func)
        for arg in node.args:
            self.visit(arg)
        for keyword in node.keywords:
            self.visit(keyword.value)

    def visit_Attribute(self, node):
        chain = chain_of(node)
        if chain is not None and isinstance(node.ctx, ast.Load):
            self._ref(chain, node, "load")
        self._descend(node)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and not self._is_local(node.id):
            self._ref([node.id], node, "load")


def extract(source: str) -> dict:
    """Facts of one Python source file. JSON-serializable and independent of other files."""
    lines = source.count("\n") + (0 if source.endswith("\n") or not source else 1)
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        message = getattr(exc, "msg", None) or str(exc)
        return {"lines": lines, "error": f"{message} (line {getattr(exc, 'lineno', 0)})",
                "doc": "", "symbols": [], "imports": [], "refs": [], "vars": {}, "attrs": {},
                "bound": [], "star": False}
    x = _Extractor()
    for stmt in tree.body:
        x.visit(stmt)
    bound = _Locals()
    for stmt in tree.body:
        bound.visit(stmt)
    declared = {n for node in ast.walk(tree) if isinstance(node, ast.Global) for n in node.names}
    star = any(isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names)
               for node in ast.walk(tree))  # fmt: skip
    return {"lines": lines, "error": None, "doc": _doc(tree), "symbols": x.symbols,
            "imports": x.imports, "refs": x.refs, "vars": x.vars, "attrs": x.attrs,
            "bound": sorted(bound.names | bound.defs | bound.declared | declared),
            "star": star}


# --------------------------------------------------------------------------- resolution


def module_names(path: str, roots=SOURCE_ROOTS) -> list[str]:
    if not path.endswith(".py"):
        return []
    names = []
    for root in roots:
        if root and not path.startswith(root):
            continue
        parts = list(PurePosixPath(path[len(root):]).with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        if parts and all(p.isidentifier() for p in parts):
            names.append(".".join(parts))
    return names


@dataclass(frozen=True)
class Symbol:
    id: str  # "<path>::<qualified name>"; the module itself is "<path>::"
    path: str
    q: str
    kind: str  # module, class, function, method, variable
    line: int
    end: int
    sig: str
    doc: str
    hash: str
    is_test: bool = False
    params: dict | None = None
    start: int = 0  # first line including decorators (0: same as ``line``)

    @property
    def first(self):
        return self.start or self.line

    @property
    def name(self):
        return self.q.rsplit(".", 1)[-1] if self.q else PurePosixPath(self.path).stem

    @property
    def parent(self):
        return self.q.rsplit(".", 1)[0] if "." in self.q else ""


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    kind: str  # call, ref, base, deco, import, implicit, override
    line: int
    conf: float
    nargs: int | None = None
    kwargs: tuple = ()
    star: bool = False
    bound: bool = False  # the callee's first parameter is supplied by the receiver


@dataclass
class _Value:
    kind: str  # "mod", "sym", "inst"
    ref: str  # path for a module, symbol id otherwise
    conf: float = 1.0
    bound: bool = False
    var: str | None = None  # the module variable this value was read through


def sid(path, q=""):
    return f"{path}::{q}"


@dataclass
class CodeGraph:
    """Resolved symbols and reference edges of one tree. ``facts`` maps path to ``extract``
    output; non-Python files are simply absent."""

    facts: dict
    roots: tuple = SOURCE_ROOTS
    symbols: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)
    # (path, scope, chain, line, kind): references into the repository that do not resolve
    unresolved: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def __post_init__(self):
        started = time.monotonic()
        self._modules, self._by_name, self._children = {}, {}, {}
        self._mro_cache, self._imports = {}, {}
        for path in sorted(self.facts):
            for name in module_names(path, self.roots):
                self._modules.setdefault(name, path)
        for path, f in self.facts.items():
            test_file = is_test_path(path)
            self.symbols[sid(path)] = Symbol(sid(path), path, "", "module", 1,
                                             max(1, f.get("lines", 1)), f"module {path}",
                                             f.get("doc", ""), "", test_file)  # fmt: skip
            for s in f["symbols"]:
                leaf = s["q"].rsplit(".", 1)[-1]
                is_test = test_file and s["kind"] in ("function", "method") and (
                    leaf.startswith("test"))  # fmt: skip
                sym = Symbol(sid(path, s["q"]), path, s["q"], s["kind"], s["line"],
                             s["end"] or s["line"], s.get("sig", ""), s.get("doc", ""),
                             s.get("hash", ""), is_test, s.get("params"),
                             s.get("start", 0))  # fmt: skip
                self.symbols[sym.id] = sym
                self._by_name.setdefault(leaf, []).append(sym.id)
                self._children.setdefault(sid(path, sym.parent), []).append(sym.id)
            for imp in f["imports"]:
                self._imports.setdefault((path, imp["s"]), {})[imp["alias"]] = imp
        self._raw = {(path, s["q"]): s for path, f in self.facts.items() for s in f["symbols"]}
        self.out, self.inn = {}, {}
        resolved = total = 0
        for path, f in self.facts.items():
            for imp in f["imports"]:
                self._import_edge(path, imp)
            for ref in f["refs"]:
                total += 1
                resolved += self._resolve_ref(path, ref)
        self._implicit_edges()
        for e in self.edges:
            self.out.setdefault(e.src, []).append(e)
            self.inn.setdefault(e.dst, []).append(e)
        self.stats = {"files": len(self.facts), "symbols": len(self.symbols),
                      "edges": len(self.edges), "refs": total, "resolved_refs": resolved,
                      "seconds": round(time.monotonic() - started, 3)}  # fmt: skip

    # ---- lookups
    def module_path(self, name):
        return self._modules.get(name)

    def _import_base(self, importer, imp):
        if not imp["level"]:
            return imp["module"]
        names = module_names(importer, self.roots)
        package = names[0].split(".") if names else list(
            PurePosixPath(importer).with_suffix("").parts)  # fmt: skip
        if not importer.endswith("__init__.py"):
            package = package[:-1]
        if imp["level"] > 1:
            package = package[: len(package) - (imp["level"] - 1)]
        return ".".join(package + ([imp["module"]] if imp["module"] else []))

    def _import_value(self, importer, imp, depth=0):
        """What an import alias is bound to: a module, a symbol, or None (external)."""
        base = self._import_base(importer, imp)
        if imp["name"] is None:
            path = self._modules.get(base)
            return _Value("mod", path) if path else None
        sub = self._modules.get(f"{base}.{imp['name']}" if base else imp["name"])
        module = self._modules.get(base)
        if module is not None:
            got = self._module_attr(module, imp["name"], depth + 1)
            if got is not None:
                return got
        return _Value("mod", sub) if sub else None

    def _module_attr(self, path, name, depth=0):
        if sid(path, name) in self.symbols:
            return _Value("sym", sid(path, name))
        imp = self._imports.get((path, ""), {}).get(name)
        if imp is not None and depth < 6:  # a re-export
            return self._import_value(path, imp, depth)
        names = module_names(path, self.roots)
        if names and path.endswith("__init__.py"):
            sub = self._modules.get(f"{names[0]}.{name}")
            if sub:
                return _Value("mod", sub)
        return None

    def mro(self, class_id):
        """The class and its repository-defined bases, depth first."""
        if class_id in self._mro_cache:
            return self._mro_cache[class_id]
        self._mro_cache[class_id] = [class_id]  # guards against cycles
        order = [class_id]
        sym = self.symbols.get(class_id)
        raw = self._raw.get((sym.path, sym.q)) if sym else None
        for chain in (raw or {}).get("bases", ()):
            value = self._resolve_chain(sym.path, sym.parent, chain)
            if value is not None and value.kind == "sym" and (
                    self.symbols[value.ref].kind == "class"):  # fmt: skip
                for c in self.mro(value.ref):
                    if c not in order:
                        order.append(c)
        self._mro_cache[class_id] = order
        return order

    def _decorators(self, symbol_id):
        sym = self.symbols[symbol_id]
        return self._raw.get((sym.path, sym.q), {}).get("decorators", ())

    def _class_attr(self, class_id, attr):
        for c in self.mro(class_id):
            sym = self.symbols[c]
            candidate = sid(sym.path, f"{sym.q}.{attr}")
            if candidate in self.symbols:
                return candidate
        return None

    def _instance_attr_type(self, class_id, attr, depth=0):
        for c in self.mro(class_id):
            sym = self.symbols[c]
            chain = self.facts[sym.path]["attrs"].get(sym.q, {}).get(attr)
            if chain:
                value = self._resolve_type(sym.path, f"{sym.q}.__init__", chain, depth + 1)
                if value is not None:
                    return value
        return None

    def _resolve_type(self, path, scope, chain, depth=0):
        """The instance a type chain denotes (``Store`` or ``make_store()``), or None."""
        if depth > 6:
            return None
        value = self._resolve_chain(path, scope, chain, depth + 1)
        if value is None:
            return None
        if chain[-1] == CALL:
            return value if value.kind == "inst" else None
        if value.kind == "sym" and self.symbols[value.ref].kind == "class":
            return _Value("inst", value.ref, value.conf)
        return None

    def _lookup(self, path, scope, name, depth=0):
        """Resolve a bare name as seen from ``scope`` (a qualified name) in ``path``."""
        facts = self.facts[path]
        parts = scope.split(".") if scope else []
        for i in range(len(parts), -1, -1):
            s = ".".join(parts[:i])
            sym = self.symbols.get(sid(path, s)) if s else None
            is_class = sym is not None and sym.kind == "class"
            if is_class and i != len(parts):
                continue  # class scopes are invisible from nested functions
            if sym is not None and sym.kind in ("function", "method"):
                if name in ("self", "cls") and sym.kind == "method":
                    raw = self._raw.get((path, s), {})
                    static = any(d.startswith("staticmethod") for d in raw.get("decorators", ()))
                    first = (raw.get("params", {}).get("pos") or [None])[0]
                    if not static and first == name:
                        return _Value("inst" if name == "self" else "sym", sid(path, sym.parent))
                chain = facts["vars"].get(s, {}).get(name)
                if chain and depth < 6:
                    outer = sym.parent if sym.kind == "method" else s
                    if chain[0] == name:  # `store = store or Store()`: look outside
                        outer = s.rsplit(".", 1)[0] if "." in s else ""
                    value = self._resolve_type(path, outer, chain, depth + 1)
                    if value is not None:
                        return _Value(value.kind, value.ref, min(value.conf, 0.8))
            target = sid(path, f"{s}.{name}" if s else name)
            if target in self.symbols:
                found = self.symbols[target]
                if found.kind == "variable" and s == "":
                    chain = facts["vars"].get("", {}).get(name)
                    if chain and depth < 6 and chain[0] != name:
                        value = self._resolve_type(path, "", chain, depth + 1)
                        if value is not None:
                            return _Value("inst", value.ref, min(value.conf, 0.8), var=target)
                return _Value("sym", target)
            imp = self._imports.get((path, s), {}).get(name)
            if imp is not None:
                return self._import_value(path, imp)
        return None

    def _resolve_chain(self, path, scope, chain, depth=0, trail=None):
        """The value a chain denotes, or None. ``trail`` collects (symbol id, position) for
        every symbol the chain passes through."""
        if not chain or chain[0] in (UNKNOWN, CALL) or depth > 8:
            return None
        value = self._lookup(path, scope, chain[0], depth)
        if value is not None and trail is not None:
            if value.var:
                trail.append((value.var, 0))
            elif value.kind == "sym":
                trail.append((value.ref, 0))
        if value is not None and value.var and len(chain) == 1:
            value = _Value("sym", value.var)
        for i, step in enumerate(chain[1:], start=1):
            if value is None:
                return None
            if step == CALL:
                value = self._call_result(value, depth)
                continue
            if value.kind == "mod":
                value = self._module_attr(value.ref, step)
            elif value.kind == "inst":
                method = self._class_attr(value.ref, step)
                if method is not None:
                    value = _Value("sym", method, value.conf,
                                   bound="staticmethod" not in self._decorators(method))
                else:
                    value = self._instance_attr_type(value.ref, step, depth)
            elif value.kind == "sym" and self.symbols[value.ref].kind == "class":
                member = self._class_attr(value.ref, step)
                if member is None:
                    value = None
                else:
                    value = _Value("sym", member, value.conf,
                                   bound="classmethod" in self._decorators(member))
            else:
                value = None
            if value is not None and value.kind == "sym" and trail is not None:
                trail.append((value.ref, i))
        return value

    def _call_result(self, value, depth):
        if value.kind != "sym":
            return None
        sym = self.symbols[value.ref]
        if sym.kind == "class":
            return _Value("inst", value.ref, value.conf)
        if sym.kind in ("function", "method"):
            returns = self._raw.get((sym.path, sym.q), {}).get("returns")
            if returns:
                scope = sym.parent if sym.kind == "method" else sym.q
                got = self._resolve_type(sym.path, scope, returns, depth + 1)
                if got is not None:
                    return _Value("inst", got.ref, min(value.conf, got.conf, 0.8))
        return None

    def _bound_in_scope(self, path, scope, name):
        """True if ``name`` is an import alias of an enclosing scope (possibly external)."""
        parts = scope.split(".") if scope else []
        return any(name in self._imports.get((path, ".".join(parts[:i])), {})
                   for i in range(len(parts), -1, -1))  # fmt: skip

    # ---- edge construction
    def _scope_id(self, path, scope):
        """The symbol that owns code in ``scope`` (falls back to enclosing scopes)."""
        while scope and sid(path, scope) not in self.symbols:
            scope = scope.rsplit(".", 1)[0] if "." in scope else ""
        return sid(path, scope)

    def _import_edge(self, path, imp):
        value = self._import_value(path, imp)
        src = self._scope_id(path, imp["s"])
        if value is None:
            base = self._import_base(path, imp)
            if imp["name"] is not None and base in self._modules:
                # `from repo_module import missing`: a dangling import (diagnosed in impact)
                self.unresolved.append((path, imp["s"], [base, imp["name"]], imp["l"], "import"))
            return
        dst = sid(value.ref) if value.kind == "mod" else value.ref
        self.edges.append(Edge(src, dst, "import", imp["l"], 1.0))
        module = sid(self.symbols[dst].path)
        if module != sid(path) and (dst != module or src != sid(path)):
            self.edges.append(Edge(sid(path), module, "import", imp["l"], 1.0))

    def _resolve_ref(self, path, ref):
        chain, scope = ref["c"], ref["s"]
        src = self._scope_id(path, scope)
        is_call = ref["k"] == "call"
        kind = {"call": "call", "base": "base", "deco": "deco"}.get(ref["k"], "ref")
        call = dict(nargs=ref.get("n"), kwargs=tuple(ref.get("kw", ())),
                    star=bool(ref.get("st"))) if is_call else {}  # fmt: skip
        trail = []
        value = self._resolve_chain(path, scope, chain, trail=trail)
        last = len(chain) - 1
        for target, position in trail:
            final = (position == last and value is not None and value.kind == "sym"
                     and value.ref == target)  # fmt: skip
            if target == src and not final:
                continue
            if final and is_call:
                sym = self.symbols[target]
                self.edges.append(Edge(src, target, "call", ref["l"], value.conf,
                                       bound=value.bound, **call))  # fmt: skip
                if sym.kind == "class":  # instantiation also calls __init__
                    init = self._class_attr(target, "__init__")
                    if init:
                        self.edges.append(Edge(src, init, "call", ref["l"], value.conf,
                                               bound=True, **call))  # fmt: skip
            else:
                self.edges.append(Edge(src, target, kind if final else "ref", ref["l"],
                                       value.conf if final else 1.0))  # fmt: skip
        if value is not None:
            return 1
        facts = self.facts[path]
        if len(chain) == 1:
            name = chain[0]
            if (name not in _BUILTINS and name not in facts.get("bound", ())
                    and not facts.get("star") and not self._bound_in_scope(path, scope, name)):
                self.unresolved.append((path, scope, chain, ref["l"], "name"))
            return 0
        # By-name fallback for an attribute whose receiver could not be typed.
        attr = chain[-1]
        if attr == CALL or attr.startswith("__"):
            return 0
        head = self._lookup(path, scope, chain[0]) if chain[0] != UNKNOWN else None
        if head is not None and head.kind == "mod" and len(chain) == 2:
            if attr not in self._imports.get((head.ref, ""), {}) and (
                    attr not in self.facts[head.ref].get("bound", ())
                    and not self.facts[head.ref].get("star")):  # fmt: skip
                # `module.missing`: a repository module without that attribute
                self.unresolved.append((path, scope, chain, ref["l"], "attribute"))
            return 0
        if attr in COMMON_ATTRS:
            return 0
        candidates = [c for c in self._by_name.get(attr, ())
                      if self.symbols[c].kind == "method"]  # fmt: skip
        if 1 <= len(candidates) <= 3:
            conf = 0.6 if len(candidates) == 1 else 0.3
            for c in candidates:
                self.edges.append(Edge(src, c, "call" if is_call else "ref", ref["l"], conf,
                                       bound=True, **call))  # fmt: skip
            return 1
        return 0

    def _implicit_edges(self):
        """Edges Python makes without a reference: test fixtures and overrides."""
        fixtures = {}
        for (path, q), raw in self._raw.items():
            if any("fixture" in d for d in raw.get("decorators", ())):
                fixtures.setdefault(q.rsplit(".", 1)[-1], []).append(sid(path, q))
        for sym in list(self.symbols.values()):
            if sym.kind == "method":
                cls = sid(sym.path, sym.parent)
                if sym.is_test:
                    for hook in ("setUp", "tearDown", "setUpClass", "tearDownClass",
                                 "setup_method", "teardown_method"):  # fmt: skip
                        target = self._class_attr(cls, hook)
                        if target:
                            self.edges.append(Edge(sym.id, target, "implicit", sym.line, 1.0))
                # a call to Base.m may run Sub.m: the override depends on the base contract
                for base in self.mro(cls)[1:]:
                    b = self.symbols[base]
                    target = sid(b.path, f"{b.q}.{sym.name}")
                    if target in self.symbols:
                        self.edges.append(Edge(sym.id, target, "override", sym.line, 1.0))
                        break
            if sym.is_test and sym.params:
                for p in sym.params["pos"]:
                    for target in fixtures.get(p, ()):
                        same = self.symbols[target].path == sym.path
                        conftest = self.symbols[target].path.endswith("conftest.py")
                        if same or conftest:
                            self.edges.append(Edge(sym.id, target, "implicit", sym.line, 1.0))

    # ---- queries
    def find(self, name: str) -> list[Symbol]:
        """Symbols matching ``path::qual``, ``path:qual``, a path, a dotted module path, a
        qualified suffix (``Class.method``) or a bare name. Exact forms first; non-test
        code before tests."""
        name = name.strip().strip("`").removesuffix("()")
        if "::" in name and name in self.symbols:
            return [self.symbols[name]]
        if ":" in name and "::" not in name:
            path, _, q = name.partition(":")
            if sid(path, q) in self.symbols:
                return [self.symbols[sid(path, q)]]
        if name in self.facts:
            return [self.symbols[sid(name)]]
        q = name.rsplit("::", 1)[-1].rsplit(":", 1)[-1].strip(".")
        if not q:
            return []
        dotted = q.split(".")
        for i in range(len(dotted) - 1, 0, -1):  # pkg.module.Class.method
            module = self._modules.get(".".join(dotted[:i]))
            if module and sid(module, ".".join(dotted[i:])) in self.symbols:
                return [self.symbols[sid(module, ".".join(dotted[i:]))]]
            if module:  # a name the module re-exports (`from .impl import name`)
                value = self._resolve_chain(module, "", dotted[i:])
                if value is not None and value.kind == "sym":
                    return [self.symbols[value.ref]]
        if q in self._modules:
            return [self.symbols[sid(self._modules[q])]]
        hits = [self.symbols[i] for i in self._by_name.get(dotted[-1], ())
                if self.symbols[i].q == q or self.symbols[i].q.endswith("." + q)]  # fmt: skip
        hits.sort(key=lambda s: (is_test_path(s.path), s.q != q, s.path, s.line))
        return hits

    def children(self, symbol_id) -> list[Symbol]:
        return sorted((self.symbols[c] for c in self._children.get(symbol_id, ())),
                      key=lambda s: s.line)  # fmt: skip

    def enclosing(self, path, line) -> Symbol | None:
        """The innermost symbol whose span contains ``line``."""
        best = None
        for s in self.facts.get(path, {}).get("symbols", ()):
            if s["kind"] != "variable" and s["line"] <= line <= (s["end"] or s["line"]):
                if best is None or s["line"] >= best["line"]:
                    best = s
        return self.symbols[sid(path, best["q"])] if best else None

    USE_KINDS = ("call", "ref", "base", "deco", "override", "implicit")

    def users(self, symbol_id, min_conf=0.0, kinds=USE_KINDS):
        return [e for e in self.inn.get(symbol_id, ()) if e.conf >= min_conf and e.kind in kinds]

    def uses(self, symbol_id, min_conf=0.0, kinds=USE_KINDS):
        return [e for e in self.out.get(symbol_id, ()) if e.conf >= min_conf and e.kind in kinds]

    def tests(self) -> list[Symbol]:
        return [s for s in self.symbols.values() if s.is_test]

    def dependents(self, roots, min_conf=0.5, max_depth=8) -> dict[str, tuple[int, float]]:
        """Reverse reachability: every symbol that (transitively) uses one of ``roots``, with
        its distance and the weakest edge confidence on the path that reached it first."""
        seen = {r: (0, 1.0) for r in roots if r in self.symbols}
        frontier, depth = list(seen), 0
        while frontier and depth < max_depth:
            depth += 1
            nxt = []
            for node in frontier:
                here = seen[node][1]
                for e in self.users(node, min_conf):
                    if e.src not in seen:
                        seen[e.src] = (depth, min(e.conf, here))
                        nxt.append(e.src)
            frontier = nxt
        return seen

    def dependencies(self, roots, min_conf=0.5, max_depth=6) -> dict[str, int]:
        """Forward reachability: what ``roots`` (transitively) use."""
        seen = {r: 0 for r in roots if r in self.symbols}
        frontier, depth = list(seen), 0
        while frontier and depth < max_depth:
            depth += 1
            nxt = []
            for node in frontier:
                for e in self.uses(node, min_conf):
                    if e.dst not in seen:
                        seen[e.dst] = depth
                        nxt.append(e.dst)
            frontier = nxt
        return seen

    def importers(self, path, transitive=True) -> set[str]:
        """Paths whose import closure includes ``path`` (module-level fallback for impact)."""
        target, seen, frontier = sid(path), set(), [sid(path)]
        while frontier:
            node = frontier.pop()
            for e in self.inn.get(node, ()):
                if e.kind == "import" and self.symbols[e.src].kind == "module":
                    if e.src not in seen and e.src != target:
                        seen.add(e.src)
                        if transitive:
                            frontier.append(e.src)
        return {self.symbols[s].path for s in seen}

    def pagerank(self, personalization=None, damping=0.85, iterations=40) -> dict[str, float]:
        """Personalized PageRank over the reference graph (power iteration; no dependency).

        Rank flows from a user to what it uses, so heavily used definitions rank high, and a
        personalization vector concentrates the walk around the symbols a task mentions (the
        technique of Aider's repository map, applied to symbols instead of files)."""
        nodes = list(self.symbols)
        if not nodes:
            return {}
        weights = {}
        for e in self.edges:
            if e.kind == "import" or e.src == e.dst:
                continue
            name = self.symbols[e.dst].name
            w = e.conf * (0.3 if name.startswith("_") else 1.0)
            row = weights.setdefault(e.src, {})
            row[e.dst] = row.get(e.dst, 0.0) + w
        for sym in self.symbols.values():  # containment: a class leads to its members
            if sym.q:
                row = weights.setdefault(sid(sym.path, sym.parent), {})
                row[sym.id] = row.get(sym.id, 0.0) + 0.5
        total_p = sum((personalization or {}).values())
        if total_p > 0:
            base = {n: personalization.get(n, 0.0) / total_p for n in nodes}
        else:
            base = dict.fromkeys(nodes, 1.0 / len(nodes))
        rank = dict(base)
        sums = {n: sum(w.values()) for n, w in weights.items()}
        for _ in range(iterations):
            nxt = dict.fromkeys(nodes, 0.0)
            dangling = 0.0
            for n in nodes:
                out = weights.get(n)
                if not out:
                    dangling += rank[n]
                    continue
                share = rank[n] / sums[n]
                for dst, w in out.items():
                    nxt[dst] += share * w
            for n in nodes:
                nxt[n] = (1 - damping) * base[n] + damping * (nxt[n] + dangling * base[n])
            rank = nxt
        return rank

    # ---- rendering
    def skeleton(self, path, max_bytes=4000) -> str:
        """Signatures of a file without bodies (Agentless' "compressed file")."""
        lines = []
        for s in sorted(self.facts.get(path, {}).get("symbols", ()), key=lambda s: s["line"]):
            depth = s["q"].count(".")
            if s["kind"] == "variable" and depth:
                continue
            doc = f"  # {s['doc']}" if s.get("doc") else ""
            lines.append(f"{s['line']:>5} {'    ' * depth}{s.get('sig', s['q'])}{doc}")
        text = "\n".join(lines)
        if len(text) > max_bytes:
            text = text[:max_bytes].rsplit("\n", 1)[0] + "\n      ... (truncated)"
        return text


# --------------------------------------------------------------------------- building

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts(sha TEXT PRIMARY KEY, analyzer TEXT NOT NULL,
 facts TEXT NOT NULL);
"""


def blob_sha(text: str) -> str:
    data = text.encode("utf-8", errors="replace")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class GraphCache:
    """Content-addressed store of per-file facts (git blob ids), so a new commit or an edited
    working tree re-extracts only the files that changed."""

    def __init__(self, path: Path | None = None):
        self._memory = {}
        self.db = None
        self.extracted = 0
        if path is not None:
            import apsw

            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = apsw.Connection(str(path))
            self.db.set_busy_timeout(10000)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute(SCHEMA)

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None

    def facts(self, text: str, sha: str | None = None) -> dict:
        sha = sha or blob_sha(text)
        if sha in self._memory:
            return self._memory[sha]
        if self.db is not None:
            row = self.db.execute("SELECT facts FROM facts WHERE sha=? AND analyzer=?",
                                  (sha, ANALYZER_VERSION)).fetchone()  # fmt: skip
            if row:
                self._memory[sha] = json.loads(row[0])
                return self._memory[sha]
        value = extract(text)
        self.extracted += 1
        self._memory[sha] = value
        if self.db is not None:
            self.db.execute("INSERT OR REPLACE INTO facts VALUES(?,?,?)",
                            (sha, ANALYZER_VERSION, json.dumps(value)))  # fmt: skip
        return value

    def graph(self, files: dict[str, str], roots=SOURCE_ROOTS) -> CodeGraph:
        """The graph of a tree given as path -> text (Python files only are analyzed)."""
        return CodeGraph({p: self.facts(t) for p, t in files.items() if p.endswith(".py")},
                         roots)  # fmt: skip


def build(files: dict[str, str], cache: GraphCache | None = None) -> CodeGraph:
    return (cache or GraphCache()).graph(files)
