"""Can the faulted call fail? A static classification of fault-probe findings (D106).

A fault probe (D84) raises an exception at a call line of a changed function and reports
what the function then leaves behind: a SWALLOWED failure (handled, returned as if it had
worked) or a PARTIAL state change. Whether that is a defect depends on one question the
probe cannot answer by itself: *can that call raise in real use?*

On November 13 and 14 the 27B reviewer was asked that question and answered it wrongly in
two of three samples for TinyDB's ``truncate`` (a listener called through ``_emit`` before
``_next_id`` was reset), excusing the half-state because the plan's step order prescribed
it. Every correct control's findings, in contrast, sat on calls that cannot fail in
practice (``list.append`` behind an internal helper; ``list.remove`` inside the narrow
``except ValueError`` that implements its documented "absent" case). The question is
decidable from the code in those cases, so the platform decides it there and leaves only
the rest to the model:

- ``raises``: the line calls a *callable value* (a parameter, a loop or ``with`` variable, an
  instance attribute or container element that holds a function: callbacks, listeners,
  user hooks), performs I/O or starts a process, or calls a function of the repository that
  can itself raise (transitively: a ``raise`` statement or one of these calls not contained
  by a broad handler).
- ``total``: every call on the line is a container operation that does not raise
  (``append``, ``add``, ``setdefault`` ...) or a function of the repository whose body,
  transitively, only makes such calls.
- ``unknown``: anything else (third-party calls, unresolvable receivers).

Verdicts: a PARTIAL at a ``raises`` line, or a SWALLOWED at a ``raises`` line whose state
differs from both the old state and the unfaulted result (a substituted success: fail open),
is a ``defect``: the failure is reachable and the caller observes a state that is neither
the old one nor the complete new one. A finding at a ``total`` line, and a SWALLOWED that
catches exactly the exception a built-in raises by contract (``remove``/``index`` ->
ValueError, ``pop`` -> KeyError, ``next`` -> StopIteration ...) and leaves the state
unchanged, is ``benign``. Everything else is ``open``: the reviewer decides it as before.

Only the operator can accept a defect-verdict half-state (a waiver naming the function);
a plan written by a model cannot (ADR-048 D106).
"""

import ast
import builtins
import re
from dataclasses import dataclass

MAX_DEPTH = 4

# Container and value methods that do not raise for any argument.
TOTAL_METHODS = {
    "append", "extend", "add", "discard", "clear", "copy", "setdefault", "items", "keys",
    "values", "get", "startswith", "endswith", "strip", "rstrip", "lstrip", "split",
    "rsplit", "join", "lower", "upper", "replace", "format", "count", "appendleft",
    "extendleft", "most_common", "isdigit", "isalpha", "isspace", "splitlines",
    "partition", "rpartition", "casefold", "title", "zfill", "center", "ljust", "rjust",
    "union", "intersection", "difference", "symmetric_difference", "issubset", "issuperset",
    "isdisjoint", "difference_update", "intersection_update", "move_to_end",
}  # fmt: skip
# Built-in and container calls that raise a documented exception as their normal "absent"
# or "invalid" signal (the exception a narrow handler around them is meant to catch).
CONTRACT_RAISES = {
    "remove": {"ValueError", "KeyError"}, "index": {"ValueError"},
    "pop": {"KeyError", "IndexError"},
    "popleft": {"IndexError"}, "popitem": {"KeyError"}, "next": {"StopIteration"},
    "int": {"ValueError", "TypeError"}, "float": {"ValueError", "TypeError"},
    "getattr": {"AttributeError"}, "__getitem__": {"KeyError", "IndexError"},
    "import_module": {"ImportError", "ModuleNotFoundError"}, "fromisoformat": {"ValueError"},
    "loads": {"ValueError", "JSONDecodeError", "json.JSONDecodeError"},
}  # fmt: skip
TOTAL_BUILTINS = {
    "len", "isinstance", "issubclass", "str", "repr", "bool", "dict", "list", "set", "tuple",
    "frozenset", "sorted", "reversed", "min", "max", "sum", "any", "all", "range", "enumerate",
    "zip", "map", "filter", "abs", "round", "hasattr", "id", "type", "super", "iter", "print",
    "hash", "callable", "vars", "object", "property", "staticmethod", "classmethod",
}  # fmt: skip
# Built-in containers a repository class may derive from (D143).
CONTAINER_BASES = {"list", "dict", "set", "deque", "OrderedDict", "defaultdict", "UserList",
                   "UserDict"}
# Calls that perform I/O, start processes or talk to the outside world: they can fail
# whatever the program does.
IO_CALLS = {
    "open", "read", "write", "readline", "readlines", "writelines", "flush", "fsync", "close",
    "read_text", "write_text", "read_bytes", "write_bytes", "mkdir", "makedirs", "rename",
    "unlink", "rmdir", "remove_file", "rmtree", "copyfile", "copy2", "move", "chmod", "stat",
    "dump", "load", "run", "Popen", "check_output", "check_call", "call", "communicate",
    "send", "sendall", "recv", "connect", "request", "urlopen", "get_json", "fetch",
    "execute", "executemany", "commit", "seek", "truncate", "lock", "flock", "lockf",
    "input", "sleep", "wait", "acquire", "subprocess", "system", "spawn", "fork",
}  # fmt: skip
BROAD = {"Exception", "BaseException"}


@dataclass(frozen=True)
class Reach:
    kind: str  # raises | total | unknown
    why: str


def _own(func):
    nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
    stack = [n for n in func.body if not isinstance(n, nested)]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(c for c in ast.iter_child_nodes(node) if not isinstance(c, nested))


def _bound_names(func):
    """Names bound inside a function: parameters, loop/with/comprehension/except targets,
    assignment targets."""
    names = set()
    a = func.args
    for arg in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]:
        if arg is not None:
            names.add(arg.arg)
    for node in ast.walk(func):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
    return names


def _annotation_class(node):
    """The class name an annotation names (``Foo``, ``mod.Foo``, ``"Foo"``, ``Optional[Foo]``,
    ``Foo | None``), or None."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return None
    if isinstance(node, ast.Subscript):
        inner = node.slice
        if isinstance(inner, ast.Tuple):
            return None
        return _annotation_class(inner) if _base_name(node.value) in ("Optional", "Type") else (
            None)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left, right = _annotation_class(node.left), _annotation_class(node.right)
        return left if right in (None, "None") else (right if left in (None, "None") else None)
    if isinstance(node, (ast.Name, ast.Attribute)):
        return ast.unparse(node).rsplit(".", 1)[-1]
    return None


def _constructed(value):
    """The class a value expression constructs (``Foo(...)``), or None."""
    if isinstance(value, ast.Call) and isinstance(value.func, (ast.Name, ast.Attribute)):
        name = ast.unparse(value.func).rsplit(".", 1)[-1]
        return name if name[:1].isupper() else None
    return None


def _local_types(func) -> dict:
    """Names whose class a function states: annotated parameters, ``x = Foo(...)``."""
    out = {}
    a = func.args
    for arg in a.posonlyargs + a.args + a.kwonlyargs:
        cls = _annotation_class(arg.annotation)
        if cls:
            out[arg.arg] = cls
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
                node.targets[0], ast.Name) and _constructed(node.value):  # fmt: skip
            out[node.targets[0].id] = _constructed(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            cls = _annotation_class(node.annotation)
            if cls:
                out[node.target.id] = cls
    return out


def _contains_broadly(func):
    """Line numbers of the function inside a ``try`` whose handlers catch everything and do
    not re-raise (a failure there does not leave the function)."""
    lines = set()
    for node in _own(func):
        if not isinstance(node, ast.Try):
            continue
        broad = False
        for h in node.handlers:
            names = []
            if h.type is None:
                broad = True
            else:
                names = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
                broad |= any(ast.unparse(n) in BROAD for n in names)
            if broad and any(isinstance(x, ast.Raise) for x in ast.walk(h)):
                broad = False
        if broad:
            for stmt in node.body:
                lines.update(range(stmt.lineno, (stmt.end_lineno or stmt.lineno) + 1))
    return lines


class Index:
    """The repository's functions and classes, enough to resolve the calls a probed line
    makes: methods of the enclosing class and its bases (by name), module-level functions
    and classes, and private method names that exist once."""

    def __init__(self, files: dict):
        self.funcs = {}  # (path, qualname) -> FunctionDef
        self.by_name = {}  # bare name -> [(path, qualname)]
        self.classes = {}  # class name -> [(path, ClassDef)]
        self.module_names = {}  # path -> names defined or imported at module level
        self.containers = {}  # (path, class) -> attribute names assigned a container literal
        self.attr_types = {}  # (path, class) -> {attribute: class name it is constructed as}
        for path, text in files.items():
            if not path.endswith(".py"):
                continue
            try:
                tree = ast.parse(text)
            except (SyntaxError, ValueError):
                continue
            defined = set()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defined.add(node.name)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    for alias in node.names:
                        defined.add((alias.asname or alias.name).split(".")[0])
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for t in targets:
                        if isinstance(t, ast.Name):
                            defined.add(t.id)
            self.module_names[path] = defined
            self._walk(path, tree.body, "")

    def _walk(self, path, nodes, prefix):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                self.classes.setdefault(node.name, []).append((path, node))
                attrs = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign) and _is_container(sub.value):
                        for t in sub.targets:
                            if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                                    and t.value.id == "self"):  # fmt: skip
                                attrs.add(t.attr)
                self.containers[(path, prefix + node.name)] = attrs
                types = {}
                for sub in ast.walk(node):
                    target = value = None
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                        target, value = sub.targets[0], _constructed(sub.value)
                    elif isinstance(sub, ast.AnnAssign):
                        target, value = sub.target, _annotation_class(sub.annotation)
                    if (value and isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == "self"):  # fmt: skip
                        types.setdefault(target.attr, value)
                self.attr_types[(path, prefix + node.name)] = types
                self._walk(path, node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + node.name
                self.funcs[(path, q)] = node
                self.by_name.setdefault(node.name, []).append((path, q))

    def method(self, path, cls, name, seen=None):
        """(path, qualname) of ``cls.name`` looking through bases defined in the repository."""
        if (path, f"{cls}.{name}") in self.funcs:
            return (path, f"{cls}.{name}")
        seen = seen or set()
        for p, node in self.classes.get(cls.rsplit(".", 1)[-1], []):
            if (p, node.name) in seen:
                continue
            seen.add((p, node.name))
            for base in node.bases:
                bname = _base_name(base)
                for bp, bnode in self.classes.get(bname, []):
                    found = self.method(bp, bnode.name, name, seen)
                    if found:
                        return found
        return None

    def class_method(self, cls_name, name):
        """(path, qualname) of ``cls_name.name`` for a class defined once in the repository."""
        found = self.classes.get(cls_name, [])
        if len(found) != 1:
            return None
        path, node = found[0]
        return self.method(path, node.name, name)

    def unique(self, name):
        hits = self.by_name.get(name, [])
        return hits[0] if len(hits) == 1 else None


def _base_name(base):
    """The class name of a base expression: ``Parser[InlineState]`` and ``mod.Parser`` are
    ``Parser``."""
    while isinstance(base, ast.Subscript):
        base = base.value
    return ast.unparse(base).rsplit(".", 1)[-1]


def _is_container(node):
    if isinstance(node, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
        return True
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in {"list", "dict", "set", "deque", "OrderedDict",
                                 "defaultdict", "Counter"})  # fmt: skip


class Classifier:
    def __init__(self, files: dict):
        self.files = files
        self.index = Index(files)
        self.memo = {}

    # -- functions

    def function_reach(self, key, depth=0) -> Reach:
        """Can calling the repository function ``key`` raise?"""
        if key in self.memo:
            return self.memo[key]
        if depth > MAX_DEPTH:
            return Reach("unknown", "call chain too deep to follow")
        self.memo[key] = Reach("unknown", "recursive call")
        func = self.index.funcs[key]
        path, qual = key
        cls = qual.rsplit(".", 1)[0] if "." in qual else None
        contained = _contains_broadly(func)
        bound = _bound_names(func)
        types = _local_types(func)
        result = Reach("total", "only calls that cannot raise")
        unknown = None
        for node in _own(func):
            if getattr(node, "lineno", None) in contained:
                continue
            if isinstance(node, ast.Raise):
                result = Reach("raises", f"{qual} raises ({ast.unparse(node)[:60]})")
                break
            if isinstance(node, ast.Call):
                r = self.call_reach(node, path, cls, bound, depth + 1, types)
                if r.kind == "raises":
                    result = Reach("raises", f"{qual} -> {r.why}")
                    break
                if r.kind == "unknown" and unknown is None:
                    unknown = r
        if result.kind == "total" and unknown is not None:
            result = Reach("unknown", f"{qual} -> {unknown.why}")
        self.memo[key] = result
        return result

    # -- calls

    def call_reach(self, call, path, cls, bound, depth=0, types=None) -> Reach:
        f = call.func
        text = ast.unparse(f)[:60]
        if isinstance(f, ast.Name):
            name = f.id
            if name in self.index.module_names.get(path, set()):
                key = (path, name) if (path, name) in self.index.funcs else None
                if key is None:
                    key = self._imported(name)
                if key is not None:
                    return self.function_reach(key, depth)
                if name in self.index.classes:
                    return self._constructor(name, depth)
                if name in IO_CALLS:
                    return Reach("raises", f"`{text}` performs I/O")
                return Reach("unknown", f"`{text}` is defined outside the repository")
            if name in bound:
                return Reach("raises", f"`{text}` is a callable value (callback, listener or "
                                       "hook supplied at run time): user code can raise")
            if name in IO_CALLS:
                return Reach("raises", f"`{text}` performs I/O")
            if name in TOTAL_BUILTINS:
                return Reach("total", f"`{text}` is a built-in that does not raise here")
            if name in CONTRACT_RAISES:
                return self._contract(call, name, text, depth)
            if hasattr(builtins, name):
                return Reach("unknown", f"built-in `{text}`")
            return Reach("unknown", f"`{text}` is not resolved")
        if isinstance(f, ast.Attribute):
            name = f.attr
            recv = f.value
            if isinstance(recv, ast.Name) and recv.id in ("self", "cls") and cls and (
                    name == "__class__"):  # fmt: skip
                return self._constructor(cls.rsplit(".", 1)[-1], depth)  # its own class
            if isinstance(recv, ast.Name) and recv.id in ("self", "cls") and cls:
                key = self.index.method(path, cls, name)
                if key is not None:
                    return self.function_reach(key, depth)
                return Reach("raises", f"`{text}` calls an attribute that holds a callable "
                                       "value (not a method of the class): it can raise")
            if (isinstance(recv, ast.Attribute) and isinstance(recv.value, ast.Name)
                    and recv.value.id == "self" and cls
                    and recv.attr in self.index.containers.get((path, cls), set())):
                return self._builtin_method(call, name, text, depth)
            if isinstance(recv, ast.Call) and isinstance(recv.func, ast.Name) and (
                    recv.func.id == "super") and cls:  # fmt: skip
                key = self.index.method(path, cls, name)
                if key is not None and key[1] != f"{cls}.{name}":
                    return self.function_reach(key, depth)
                if self._container_class(cls):  # D143: the built-in container's own method
                    if name == "__init__":
                        return Reach("total", f"`{text}` initialises a built-in container")
                    return self._builtin_method(call, name, text, depth)
            typed = None
            if isinstance(recv, ast.Name) and types and recv.id in types:
                typed = types[recv.id]
            elif (isinstance(recv, ast.Attribute) and isinstance(recv.value, ast.Name)
                  and recv.value.id == "self" and cls):  # fmt: skip
                typed = self.index.attr_types.get((path, cls), {}).get(recv.attr)
            if typed:
                key = self.index.class_method(typed, name)
                if key is not None:  # the receiver's class is stated: resolve exactly
                    return self.function_reach(key, depth)
            if name in TOTAL_METHODS:
                return Reach("total", f"`{text}` is a container operation that does not raise")
            if name in IO_CALLS:
                return Reach("raises", f"`{text}` performs I/O")
            key = self.index.unique(name)
            if key is not None:
                return self.function_reach(key, depth)
            if name in CONTRACT_RAISES:
                return self._contract(call, name, text, depth)
            if isinstance(recv, ast.Name) and recv.id in bound:
                return Reach("unknown", f"`{text}` is a method of a run-time value")
            return Reach("unknown", f"`{text}` is not resolved")
        if (isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id == "type"
                and len(f.args) == 1 and isinstance(f.args[0], ast.Name)
                and f.args[0].id == "self" and cls):  # fmt: skip
            return self._constructor(cls.rsplit(".", 1)[-1], depth)  # type(self)(...)
        if isinstance(f, (ast.Subscript, ast.Call, ast.Lambda)):
            return Reach("raises", f"`{text}` calls a callable value taken from a container "
                                   "or returned by a call: it can raise")
        return Reach("unknown", f"`{text}` is not resolved")

    def _builtin_method(self, call, name, text, depth):
        if name in TOTAL_METHODS or name in {"insert", "update", "sort", "reverse"}:
            return Reach("total", f"`{text}` is a container operation that does not raise")
        if name in CONTRACT_RAISES:
            return self._contract(call, name, text, depth)
        return Reach("unknown", f"`{text}` on a container")

    @staticmethod
    def _contract(call, name, text, depth):
        """A built-in that raises a documented exception for some arguments. On the probed
        line itself that is a reachable failure; inside a function it calls, it is reachable
        only if that function's own invariants are broken (a bug elsewhere, not a failure
        the caller must survive), so it is not counted there."""
        if name == "pop" and (len(call.args) >= 2 or call.keywords):
            return Reach("total", f"`{text}` has a default and does not raise")
        if name == "next" and len(call.args) >= 2:
            return Reach("total", f"`{text}` has a default and does not raise")
        if depth > 0:
            return Reach("unknown", f"`{text}` raises only if an invariant is broken")
        return Reach("raises", f"`{text}` raises {'/'.join(sorted(CONTRACT_RAISES[name]))} "
                               "by contract")

    def _container_class(self, cls) -> bool:
        """D143: ``cls`` derives only from built-in containers (``class _DeferredList(list)``)."""
        found = self.index.classes.get(cls.rsplit(".", 1)[-1], [])
        return len(found) == 1 and bool(found[0][1].bases) and all(
            _base_name(b) in CONTAINER_BASES for b in found[0][1].bases)

    def _imported(self, name):
        key = self.index.unique(name)
        return key if key is not None and "." not in key[1] else None

    def _constructor(self, name, depth):
        found = self.index.classes.get(name, [])
        if len(found) != 1:
            return Reach("unknown", f"`{name}(...)` is not resolved")
        path, node = found[0]
        for special in ("__init__", "__new__", "__post_init__"):
            key = self.index.method(path, node.name, special)
            if key is not None:
                r = self.function_reach(key, depth)
                if r.kind != "total":
                    return r
        if node.bases and not all(_base_name(b) in {"object", "NamedTuple", "Enum", "Exception"}
                                  | CONTAINER_BASES
                                  or _base_name(b) in self.index.classes
                                  for b in node.bases):  # fmt: skip
            return Reach("unknown", f"`{name}(...)` has a base outside the repository")
        return Reach("total", f"`{name}(...)` builds a value")

    # -- a probed line

    def line_reach(self, path, qualname, line) -> Reach:
        func = self.index.funcs.get((path, qualname))
        if func is None:
            return Reach("unknown", "function not found in the candidate tree")
        cls = qualname.rsplit(".", 1)[0] if "." in qualname else None
        bound = _bound_names(func)
        calls = [n for n in _own(func) if isinstance(n, ast.Call) and n.lineno == line]
        if not calls:
            return Reach("unknown", f"no call on line {line}")
        types = _local_types(func)
        results = [self.call_reach(c, path, cls, bound, 0, types) for c in calls]
        for r in results:
            if r.kind == "raises":
                return r
        for r in results:
            if r.kind == "unknown":
                return r
        return Reach("total", "; ".join(r.why for r in results))

    def handled_by_contract(self, path, qualname, line, exc) -> str:
        """Why a handled ``exc`` at ``line`` is the documented signal of a built-in call
        there (empty if it is not)."""
        func = self.index.funcs.get((path, qualname))
        if func is None or not exc or exc in BROAD:
            return ""
        short = exc.rsplit(".", 1)[-1]
        for node in _own(func):
            if isinstance(node, ast.Call) and node.lineno == line:
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                if short in {e.rsplit(".", 1)[-1] for e in CONTRACT_RAISES.get(name, ())}:
                    return (f"`{ast.unparse(f)[:60]}` raises {short} as its documented "
                            f"'absent/invalid' signal and the handler catches exactly {short}")
        return ""


# Exceptions that report a failure of the environment (I/O, a process, a timeout, an
# internal error), not an expected alternative outcome of the call. A handler that catches
# one of these (or everything) and substitutes a different success hides a real failure;
# a handler for a lookup or value error (``except KeyError: insert instead``) implements a
# branch of the function's own logic and is left to the reviewer.
FAILURE_EXCEPTIONS = {
    "", "Exception", "BaseException", "RuntimeError", "OSError", "IOError", "EnvironmentError",
    "TimeoutError", "ConnectionError", "BrokenPipeError", "PermissionError", "SubprocessError",
    "CalledProcessError", "TimeoutExpired", "InfrastructureFailure", "sqlite3.Error",
    "sqlite3.OperationalError", "PipelineProbeFault",
}  # fmt: skip


def _masks_failure(exc: str) -> bool:
    return exc in FAILURE_EXCEPTIONS or exc.rsplit(".", 1)[-1] in FAILURE_EXCEPTIONS


def _roots_of(detail: str) -> set:
    """Parameters named in a finding's detail (records made before ``roots`` existed)."""
    import re

    return set(re.findall(r"(?:^|: |; )([A-Za-z_]\w*)(?=[.\[][^:;]*: )", detail))


def _state_kind(detail: str) -> str:
    if "state differs from an unfaulted call" in detail:
        return "substituted"
    if "left unchanged although" in detail:
        return "unchanged"
    return "return-only"


def assess(findings, files: dict, waivers=(), probed=None, accepted=()) -> list:
    """Annotate probe findings (``faultprobe.ProbeFinding``) of the candidate tree ``files``
    with ``reach``, ``why`` and ``verdict``; returns them. ``waivers`` are operator-named
    functions (``path::qualname`` or ``qualname``) whose half-states the operator accepts.
    ``probed``: the target keys the probe report covered completely (not truncated), for
    D132; None skips that rule. ``accepted``: signatures of open findings an approving
    review judged acceptable (D98); for D132 such a finding no longer leaves its function
    undecided."""
    if not findings:
        return list(findings)
    out = _assess(findings, files, waivers)
    if probed:
        _covered_by_callee(out, files, set(probed), set(accepted or ()))
    return out


def _covered_by_callee(findings, files, probed, accepted=frozenset()):
    """D132: a PARTIAL at a call ``self.m(...)`` where ``m`` is another probed method of the
    same class simulates ``m`` failing before any of its own handling. An exception can only
    leave ``m`` from one of its own lines: its call lines were each faulted by the same
    probes, and when none of them left a defect or an open finding, and ``m`` raises nothing
    itself outside an exception handler, the call-site half-state cannot happen (live
    2026-11-15: a tx-core draft passing all 16 planned tests was refused at submit for
    `self._commit()` in `__exit__`, whose callbacks run only after its restore; faulting them
    inside `_commit` left a consistent state). Such a finding is benign."""
    import ast

    from .faultprobe import signature

    # 2026-11-16 (TinyDB verification): `_commit`'s only open finding (its storage write,
    # handled by rollback and re-raise) had been judged acceptable by the approving review,
    # yet it kept the call-site finding at `self._commit()` in `__exit__` a defect
    flagged = {f.target for f in findings if f.verdict == "defect"
               or (f.verdict == "open" and signature(f) not in accepted)}
    call = re.compile(r"self\.([A-Za-z_]\w*)\(")
    for f in findings:
        if f.kind != "partial" or f.verdict != "defect":
            continue
        path, _, qual = f.target.partition("::")
        lines = (files.get(path) or "").split("\n")
        text = lines[f.line - 1] if 0 < f.line <= len(lines) else ""
        names = call.findall(text)
        if len(names) != 1 or "." not in qual:
            continue
        callee = f"{path}::{qual.rsplit('.', 1)[0]}.{names[0]}"
        if callee == f.target or callee not in probed or callee in flagged:
            continue
        try:
            tree = ast.parse(files[path])
        except (SyntaxError, KeyError):
            continue
        cls_name, meth = qual.rsplit(".", 1)[0], names[0]
        node = next((m for c in ast.walk(tree) if isinstance(c, ast.ClassDef)
                     and c.name == cls_name.split(".")[-1] for m in c.body
                     if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and m.name == meth), None)  # fmt: skip
        if node is None or _raises_outside_handlers(node):
            continue
        f.verdict = "benign"
        f.why = (f"covered by the callee's own probes: {names[0]} was probed at each of its "
                 "call lines with the same tests and none left a broken or undecided state, "
                 "and it raises nothing itself, so a failure cannot leave it before its own "
                 "handling (D132)")


BROAD_HANDLERS = {"Exception", "BaseException", "RuntimeError"}


def _function_node(source: str, qual: str):
    try:
        node = ast.parse(source)
    except SyntaxError:
        return None
    for part in qual.split("."):
        node = next((n for n in getattr(node, "body", ())
                     if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                     and n.name == part), None)  # fmt: skip
        if node is None:
            return None
    return node


def _handled_and_reraised(source: str, qual: str, line: int) -> str:
    """D142: the faulted line sits in a ``try`` body whose broad handler makes a recovery call
    and then re-raises. The function handles the failure deliberately and propagates it; the
    resulting state is the handler's (live 2026-11-16: TinyDB `Transaction._commit`,
    `except BaseException: self._rollback(); raise` around the storage write, restores the
    pre-transaction state, which passes every operator test, and was rejected without review
    as a half-state). Returns a short description of the handler, or ""."""
    func = _function_node(source, qual)
    if func is None:
        return ""
    for node in ast.walk(func):
        if not isinstance(node, ast.Try) or not node.body:
            continue
        if not (node.body[0].lineno <= line <= (node.body[-1].end_lineno or 0)):
            continue
        for h in node.handlers:
            names = ({h.type.id} if isinstance(h.type, ast.Name) else
                     {e.id for e in h.type.elts if isinstance(e, ast.Name)}
                     if isinstance(h.type, ast.Tuple) else set())  # fmt: skip
            if h.type is not None and not names & BROAD_HANDLERS:
                continue
            last = h.body[-1] if h.body else None
            calls = [n for stmt in h.body[:-1] for n in ast.walk(stmt) if isinstance(n, ast.Call)]
            if isinstance(last, ast.Raise) and last.exc is None and calls:
                caught = ", ".join(sorted(names)) or "everything"
                return (f"except {caught}: {ast.unparse(calls[0].func)}(...); raise, "
                        f"line {h.lineno}")
    return ""


def _raises_outside_handlers(func) -> bool:
    """True when ``func`` has a ``raise`` other than a bare re-raise inside an except block."""
    import ast

    handlers = set()
    for node in ast.walk(func):
        if isinstance(node, ast.ExceptHandler):
            handlers.update(id(n) for n in ast.walk(node))
    return any(isinstance(n, ast.Raise) and not (n.exc is None and id(n) in handlers)
               for n in ast.walk(func))  # fmt: skip


def _assess(findings, files: dict, waivers=()) -> list:
    classifier = Classifier(files)
    out = []
    for f in findings:
        path, _, qual = f.target.partition("::")
        try:
            reach = classifier.line_reach(path, qual, f.line)
        except (RecursionError, KeyError, ValueError) as exc:
            reach = Reach("unknown", f"classification failed: {type(exc).__name__}")
        verdict, why = "open", reach.why
        roots = set(f.roots) or _roots_of(f.detail)
        if f.kind == "partial":
            handler = (_handled_and_reraised(files.get(path) or "", qual, f.line)
                       if reach.kind == "raises" and "self" in roots else "")  # fmt: skip
            if handler:
                why = (f"{reach.why}; the failure is handled explicitly ({handler}): the state "
                       "after the failure is what that handler establishes (for example a "
                       "rollback to a state from before the operation began), which a probe "
                       "comparing the function's entry and exit cannot judge. Whether it is the "
                       "intended failure state is the reviewer's decision (D142)")
            elif reach.kind == "raises" and "self" in roots:
                verdict = "defect"
                why = (f"{reach.why}. The probe shows that when it does, the object is left "
                       "in a state that is neither the old one nor the complete new one, and "
                       "it outlives the failed call")
            elif reach.kind == "raises":
                why = (f"{reach.why}; the half-applied state is only in the arguments "
                       f"({', '.join(sorted(roots)) or 'unknown'}): whether a caller keeps and "
                       "uses them after the failure decides whether it matters")
            elif reach.kind == "total":
                verdict = "benign"
                why = f"the faulted call cannot raise in practice: {reach.why}"
        elif f.kind == "swallowed":
            shape = _state_kind(f.detail)
            contract = classifier.handled_by_contract(path, qual, f.line, f.exc)
            if contract and shape != "substituted":
                verdict, why = "benign", contract + "; the state is left as it was"
            elif reach.kind == "raises" and shape == "substituted" and _masks_failure(f.exc):
                verdict = "defect"
                why = (f"{reach.why}. When it does, the handler substitutes a result that "
                       "differs from both the old state and the unfaulted result: a real "
                       "failure is reported as a different success (fail open)")
            elif reach.kind == "total":
                verdict = "benign"
                why = f"the faulted call cannot raise in practice: {reach.why}"
        if verdict == "defect" and any(w in (f.target, qual) for w in waivers):
            verdict, why = "waived", why + " (accepted by an operator waiver for this function)"
        f.reach, f.why, f.verdict = reach.kind, why, verdict
        out.append(f)
    return out


# ----------------------------------------------------------------------------- verdicts

# What a review established (D106). Only verified_correct approves; verified_defective and
# inconclusive (a model rejection without executed evidence) reject; insufficient_evidence
# and timed_out decide nothing (the coordinator retries the review, bounded, then rejects).
STATUSES = ("verified_correct", "verified_defective", "inconclusive", "insufficient_evidence",
            "timed_out")  # fmt: skip


@dataclass
class ReviewOutcome:
    status: str
    approved: bool | None  # None: no decision
    findings: list  # dicts with category, location, evidence
    basis: list

    def as_record(self) -> dict:
        return {"status": self.status, "approved": self.approved, "findings": self.findings,
                "basis": self.basis}  # fmt: skip


def defect_findings(probes) -> list:
    """Review findings for the probe findings the platform classified as defects."""
    out = []
    for f in (probes.findings if probes is not None else ()):
        if f.verdict == "defect":
            out.append({"category": "bug", "location": f"{f.target} line {f.line}",
                        "evidence": f"Failure path (executed fault probe {f.id}, "
                                    f"{f.kind.upper()}, test {f.test}): {f.detail} "
                                    f"Platform analysis: {f.why}. Complete the state change "
                                    "before the call that can fail, or restore the previous "
                                    "state when it fails (and check that every path out of "
                                    "the function, including a second failure, leaves a "
                                    "consistent state)."})  # fmt: skip
    return out


def probes_missing(probes) -> str:
    """Why the probe evidence for this candidate is missing because of an infrastructure
    failure (empty when the probes ran, had nothing to probe, or cannot run on this kind of
    suite by design)."""
    if probes is None or probes.ran or not probes.targets:
        return ""
    if "are not probed" in (probes.note or ""):
        return ""
    return probes.note or "the probe run did not report"


def precheck(probes, gate_present=True) -> "ReviewOutcome | None":
    """What the deterministic evidence alone establishes, before any model session: a
    classified failure-path defect (rejected), missing evidence (no decision), or None
    (the model review is needed)."""
    if not gate_present:
        return ReviewOutcome("insufficient_evidence", None, [],
                             ["no gate record for this exact tree"])  # fmt: skip
    defects = defect_findings(probes)
    if defects:
        return ReviewOutcome("verified_defective", False, defects,
                             ["executed fault probe at a call that can raise"])  # fmt: skip
    gap = probes_missing(probes)
    if gap:
        return ReviewOutcome("insufficient_evidence", None, [], [f"fault probes: {gap}"])
    return None


def decide(probes, model_status=None, review=None, reviewer_tests=(),
           gate_present=True) -> ReviewOutcome:
    """The review's outcome from the deterministic evidence and the model's verdict.

    ``probes``: the gate's ProbeReport (classified), ``model_status``: the review session's
    status (None: no model review ran), ``review``: its verdict dict (approved, findings,
    probe_answers), ``reviewer_tests``: ok flags of the reviewer's own test runs."""
    early = precheck(probes, gate_present)
    if early is not None:
        if (early.status == "verified_defective" and model_status == "submitted"
                and isinstance(review, dict) and not review["approved"]):  # fmt: skip
            early.findings += [f for f in review["findings"] if f not in early.findings]
        return early
    if model_status is None:
        return ReviewOutcome("insufficient_evidence", None, [], ["no review ran"])
    if model_status != "submitted" or not isinstance(review, dict):
        return ReviewOutcome("timed_out", None, [], [f"review session ended {model_status}"])
    if review["approved"]:
        basis = ["gate passed", "model review approved"]
        if probes is not None and probes.findings:
            basis.append("every probe finding classified benign or answered acceptable")
        if probes is not None and not probes.ran:
            basis.append(f"no fault probes ({probes.note})")
        return ReviewOutcome("verified_correct", True, [], basis)
    executed = [a["id"] for a in review.get("probe_answers", []) if a["assessment"] == "defect"]
    basis = []
    if executed:
        basis.append(f"probe(s) {', '.join(executed)} assessed as defects")
    if any(ok is False for ok in reviewer_tests):
        basis.append("a test the reviewer wrote failed on the change")
    status = "verified_defective" if basis else "inconclusive"
    return ReviewOutcome(status, False, list(review["findings"]),
                         basis or ["model rejection without an executed reproduction"])
