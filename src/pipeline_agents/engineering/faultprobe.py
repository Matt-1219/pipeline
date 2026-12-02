"""Fault probes: the exception paths of a change, executed (ADR-046 D84).

Two defects reached integration on 2026-11-13 although tests, the gate and an independent
27B review had all passed them:

- a gate change caught ``RuntimeError``/``OSError`` from a test rerun and then excused every
  broken test (fail open): nothing in any test made a rerun fail;
- ``Table.truncate`` notified listeners before resetting ``_next_id``, so a raising listener
  left the table emptied with the old id counter (a half-applied state transition).

Both are invisible on the happy path and obvious once the failure path *runs*. A probe runs
the tests that reach each changed function and, per test, re-runs the test once for each
line of the function that makes a call, with an exception raised at that line (before it
executes; ``sys.monitoring`` LINE events, armed only on the changed functions' code objects,
so the rest of the suite runs at full speed). The exception type is the one the enclosing
handler catches when the line is inside a ``try`` of the function, otherwise
``PipelineProbeFault`` (a ``RuntimeError``). For the first call of the function in each run it
records which lines ran, whether the function returned or raised, the returned value, and
a bounded snapshot of every parameter's state (``self`` included) at entry and exit.

Findings (deterministic, from the comparison of the faulted run with the unfaulted one):

- ``swallowed``: the injected exception was handled and the function *returned normally*
  with a different value or different parameter state than without the fault. This is the
  shape of fail-open code: a failure turns into a quieter success.
- ``partial``: the function let the exception escape (or swallowed it) after some of the
  state a normal call changes was changed and some was not: neither all nor nothing.

Swallowed faults that change nothing (best-effort cleanup) are counted, not reported.
Findings are evidence for the reviewer, who must answer each one (defect, or acceptable with
a reason); they never replace tests and never pass a change by themselves. Probes run in the
same sandbox as the gate's tests (no network, read-only tree, bounded resources), for pytest
and (D95) unittest suites.
"""

import ast
import json
from dataclasses import asdict, dataclass, field

MAX_TARGETS = 10
MAX_POINTS = 8
MAX_RERUNS = 120
PER_POINT = 2  # faulted runs per (function, line): different tests, not every test
CONSTRUCTORS = {"__init__", "__new__", "__post_init__", "__init_subclass__"}
PROBE_SECONDS = 240
MAX_TEST_FILES = 12
TRIVIAL_CALLS = {
    "len", "isinstance", "issubclass", "str", "repr", "int", "float", "bool", "dict", "list",
    "set", "tuple", "frozenset", "sorted", "reversed", "min", "max", "sum", "any", "all",
    "range", "enumerate", "zip", "map", "filter", "abs", "round", "hasattr", "getattr", "id",
    "type", "super", "iter", "next", "print", "format", "hash", "callable", "vars", "divmod",
    "log", "debug", "info", "warning", "append", "get", "items", "keys", "values", "startswith",
    "endswith", "strip", "rstrip", "lstrip", "split", "join", "lower", "upper", "replace",
}  # fmt: skip
BROAD = {"Exception", "BaseException"}


@dataclass(frozen=True)
class ProbePoint:
    line: int
    text: str
    exc: str  # exception to raise: a (dotted) name resolved in the function's globals, or ""
    in_try: bool


@dataclass(frozen=True)
class ProbeTarget:
    path: str
    qualname: str
    line: int
    points: tuple = ()

    @property
    def key(self):
        return f"{self.path}::{self.qualname}"

    def as_spec(self):
        return {"path": self.path, "qualname": self.qualname,
                "points": [asdict(p) for p in self.points]}  # fmt: skip


# ----------------------------------------------------------------------------- targets


def _functions(tree):
    """(qualname, node) of module functions and methods of (nested) classes; nested
    functions are skipped (they are probed through the function that defines them)."""
    out = []

    def walk(nodes, prefix):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                walk(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append((prefix + node.name, node))

    walk(tree.body, "")
    return out


def _own_nodes(func):
    """Nodes of a function body, not descending into nested functions, lambdas or classes."""
    nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
    stack = [n for n in func.body if not isinstance(n, nested)]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(c for c in ast.iter_child_nodes(node) if not isinstance(c, nested))


def _call_name(call):
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return ""


def _handler_exc(try_node):
    """The exception a probe raises inside this try: the first named type of its first
    handler ("" for a bare or broad handler: the probe's own RuntimeError reaches it)."""
    for handler in try_node.handlers:
        types = handler.type
        if types is None:
            return ""
        names = types.elts if isinstance(types, ast.Tuple) else [types]
        for n in names:
            text = ast.unparse(n)
            if text in BROAD:
                return ""
            if isinstance(n, (ast.Name, ast.Attribute)):
                return text
    return ""


def _norm(text):
    return " ".join(text.split())


def function_lines(source: str, qualname: str) -> set:
    """The normalized source lines of a function (empty if it does not exist)."""
    try:
        func = dict(_functions(ast.parse(source))).get(qualname)
    except SyntaxError:
        return set()
    if func is None:
        return set()
    lines = source.splitlines()
    return {_norm(t) for t in lines[func.lineno - 1:func.end_lineno]}


def points_of(source: str, qualname: str, max_points=MAX_POINTS, old_lines=None
              ) -> list[ProbePoint]:  # fmt: skip
    """Lines of the function where an exception could plausibly arise (a non-trivial call):
    lines the change added first (``old_lines``: the base version's lines), then lines inside
    a ``try`` (they exercise the handlers), then in source order."""
    tree = ast.parse(source)
    func = dict(_functions(tree)).get(qualname)
    if func is None or isinstance(func, ast.AsyncFunctionDef):
        return []
    if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await)) for n in _own_nodes(func)):
        return []  # generators and coroutines: the first-call record does not fit them
    lines = source.splitlines()
    # line -> innermost enclosing try (of this function) whose *body* contains the line
    in_try = {}
    for node in _own_nodes(func):
        if isinstance(node, ast.Try) and node.handlers:
            exc = _handler_exc(node)
            for stmt in node.body:
                for line in range(stmt.lineno, (stmt.end_lineno or stmt.lineno) + 1):
                    current = in_try.get(line)
                    if current is None or current[0] < node.lineno:
                        in_try[line] = (node.lineno, exc)
    handler_lines = set()
    for node in _own_nodes(func):
        if isinstance(node, ast.ExceptHandler):
            handler_lines.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    raised = {id(n.exc) for n in _own_nodes(func) if isinstance(n, ast.Raise) and n.exc}
    found = {}
    for node in _own_nodes(func):
        if not isinstance(node, ast.Call) or _call_name(node) in TRIVIAL_CALLS:
            continue
        if id(node) in raised:  # `raise X(...)`: the exception is the statement's purpose
            continue
        line = node.lineno
        if line in handler_lines or line == func.lineno:
            continue
        if line not in found:
            exc = in_try[line][1] if line in in_try else ""
            text = lines[line - 1].strip() if line - 1 < len(lines) else ""
            found[line] = ProbePoint(line, text[:160], exc, line in in_try)
    old = old_lines or set()
    ordered = sorted(found.values(),
                     key=lambda p: (_norm(lines[p.line - 1]) in old, not p.in_try, p.line))
    return sorted(ordered[:max_points], key=lambda p: p.line)


def targets_of(base_files: dict, files: dict, changed_ids, is_test=None,
               max_targets=MAX_TARGETS) -> list[ProbeTarget]:  # fmt: skip
    """Probe targets for changed symbol ids (``path::qualname``) of a candidate tree:
    functions and methods with at least one probe point; those where the change added call
    lines (new ways to fail) first, by how many."""
    out = []
    for sid in changed_ids:
        path, _, q = sid.partition("::")
        if not path.endswith(".py") or not q or (is_test and is_test(path)):
            continue
        text = files.get(path)
        if text is None:
            continue
        old = function_lines(base_files.get(path, ""), q) if base_files is not files else None
        try:
            pts = points_of(text, q, old_lines=old)
        except SyntaxError:
            continue
        if not pts:
            continue
        lines = text.splitlines()
        new = sum(_norm(lines[p.line - 1]) not in (old or set()) for p in pts)
        line = next((n.lineno for qn, n in _functions(ast.parse(text)) if qn == q), 0)
        out.append((-new, ProbeTarget(path, q, line, tuple(pts))))
    out.sort(key=lambda x: (x[0], x[1].path, x[1].line))
    return [t for _, t in out[:max_targets]]


# ----------------------------------------------------------------------------- harness

# Inserted into testrun.HARNESS at "# PIPELINE_PROBE_SETUP" when a run carries spec["probe"].
# Defines probe_plugins (pytest plugins) and probe_finish (prints the probe marker).
PROBE_SETUP = r'''
import collections as _co, types as _ty, builtins as _bi, re as _re
_P = spec["probe"]
_M = sys.monitoring
_TOOL = 3
_M.use_tool_id(_TOOL, "pipeline-probe")
_TARGETS = {(t["path"], t["qualname"]): t for t in _P["targets"]}
_ROOT = spec["root"].rstrip("/") + "/"
_DEADLINE = time.time() + _P.get("seconds", 240)
_ADDR = _re.compile(r" (at|object at) 0x[0-9a-fA-F]+")
_STDLIB = set(sys.stdlib_module_names) - {"__main__"}
_S = {"test": None, "mode": None, "arm": None, "recs": {}}
_CODES = {}
_DONE = {}
_OUT = {"observed": [], "faults": [], "reruns": 0, "truncated": False, "errors": []}


class PipelineProbeFault(RuntimeError):
    pass


def _r(x, n=160):
    try:
        s = repr(x)
    except Exception as e:
        s = "<repr failed: %s>" % type(e).__name__
    s = _ADDR.sub("", s)
    return s if len(s) <= n else s[:n] + "..."


def _snap(roots, limit=300, depth=4):
    out, seen = {}, set()

    def walk(x, path, d):
        if len(out) >= limit:
            return
        if x is None or isinstance(x, (bool, int, float, complex, str, bytes)):
            out[path] = _r(x)
            return
        if isinstance(x, (type, _ty.ModuleType, _ty.FunctionType, _ty.MethodType,
                          _ty.BuiltinFunctionType)):
            out[path] = "<callable>"
            return
        if id(x) in seen:
            out[path] = "<shared>"
            return
        seen.add(id(x))
        if d <= 0:
            out[path] = "<" + type(x).__name__ + ">"
            return
        if isinstance(x, dict):
            out[path + ".len"] = str(len(x))
            for k in list(x)[:40]:
                walk(x[k], "%s[%s]" % (path, _r(k, 40)), d - 1)
        elif isinstance(x, (list, tuple, _co.deque)):
            out[path + ".len"] = str(len(x))
            for i, v in enumerate(list(x)[:40]):
                walk(v, "%s[%d]" % (path, i), d - 1)
        elif isinstance(x, (set, frozenset)):
            out[path] = _r(sorted(_r(v, 40) for v in x)[:40], 400)
        elif (type(x).__module__ or "").split(".")[0] in _STDLIB:
            out[path] = _r(x)  # a library value (path, date, decimal...): compared as a value
        else:
            attrs = getattr(x, "__dict__", None)
            if not isinstance(attrs, dict):
                attrs = {}
                for c in type(x).__mro__:
                    for s in getattr(c, "__slots__", ()) or ():
                        try:
                            attrs[s] = object.__getattribute__(x, s)
                        except Exception:
                            pass
            if not attrs:
                out[path] = _r(x)
                return
            for k, v in list(attrs.items())[:60]:
                walk(v, path + "." + k, d - 1)

    for name, value in roots:
        try:
            walk(value, name, depth)
        except Exception as e:
            out[name + ".<error>"] = type(e).__name__
    return out


def _params(frame, code):
    n = code.co_argcount + code.co_kwonlyargcount
    n += bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
    return [(v, frame.f_locals.get(v)) for v in code.co_varnames[:n]]


def _key(code):
    f = code.co_filename
    if not f.startswith(_ROOT):
        return None
    return (f[len(_ROOT):], code.co_qualname)


def _make(name, frame):
    cls = None
    if name:
        head, *rest = name.split(".")
        obj = frame.f_globals.get(head, getattr(_bi, head, None))
        for part in rest:
            obj = getattr(obj, part, None)
        if isinstance(obj, type) and issubclass(obj, Exception):
            cls = obj
    if cls is None or cls is Exception:
        cls = PipelineProbeFault
    try:
        return cls("pipeline fault probe")
    except Exception:
        try:
            e = cls.__new__(cls)
            e.args = ("pipeline fault probe",)
            return e
        except Exception:
            return PipelineProbeFault("pipeline fault probe")


def _on_start(code, offset):
    key = _key(code)
    if key is None or key not in _TARGETS:
        return _M.DISABLE
    if code not in _CODES:
        _CODES[code] = key
        _M.set_local_events(_TOOL, code, _M.events.LINE | _M.events.PY_RETURN)
    if _S["mode"] is None or key in _S["recs"]:
        return None
    frame = sys._getframe(1)
    params = _params(frame, code)
    _S["recs"][key] = {"frame": frame, "params": params, "pre": _snap(params), "lines": [],
                       "fault": None, "handled": None, "exit": None}
    return None


def _rec(code):
    key = _CODES.get(code)
    rec = _S["recs"].get(key) if key else None
    if rec is None or rec["exit"] is not None or sys._getframe(2) is not rec["frame"]:
        return None, None
    return key, rec


def _on_line(code, line):
    key, rec = _rec(code)
    if rec is None:
        return None
    if rec["fault"] is not None and rec["handled"] is None:
        rec["handled"] = line
    if line not in rec["lines"] and len(rec["lines"]) < 400:
        rec["lines"].append(line)
    arm = _S["arm"]
    if arm and rec["fault"] is None and arm["key"] == key and arm["line"] == line:
        rec["fault"] = line
        raise _make(arm["exc"], rec["frame"])
    return None


def _close(rec, kind, value):
    rec["exit"] = [kind, value]
    rec["post"] = _snap(rec.pop("params"))
    rec.pop("frame", None)


def _on_return(code, offset, value):
    key, rec = _rec(code)
    if rec is not None:
        _close(rec, "return", _r(value, 300))
    return None


def _on_unwind(code, offset, exc):
    if code not in _CODES:
        return None
    key, rec = _rec(code)
    if rec is not None:
        _close(rec, "raise", type(exc).__name__ + ": " + _r(str(exc), 120))
    return None


_M.register_callback(_TOOL, _M.events.PY_START, _on_start)
_M.register_callback(_TOOL, _M.events.LINE, _on_line)
_M.register_callback(_TOOL, _M.events.PY_RETURN, _on_return)
_M.register_callback(_TOOL, _M.events.PY_UNWIND, _on_unwind)
_M.set_events(_TOOL, _M.events.PY_START | _M.events.PY_UNWIND)


def _begin(test, mode, arm):
    _S.update(test=test, mode=mode, arm=arm, recs={})


def _end():
    recs = _S["recs"]
    _S.update(test=None, mode=None, arm=None, recs={})
    for rec in recs.values():
        rec.pop("frame", None)
        if "params" in rec:  # never returned (still running when the test ended)
            rec.pop("params")
            rec["post"] = None
    return recs


def _diff(obs, rec):
    pn, qn = obs.get("pre") or {}, obs.get("post") or {}
    pf, qf = rec.get("pre") or {}, rec.get("post") or {}
    unstable = {p for p in set(pn) | set(pf) if pn.get(p) != pf.get(p)}
    out = {"committed": [], "uncommitted": [], "diverged": [], "unstable": len(unstable)}
    for p in sorted(set(pn) | set(qn) | set(qf)):
        if p in unstable or rec.get("post") is None:
            continue
        if pn.get(p) == qn.get(p):
            if qf.get(p) != pf.get(p):
                out["diverged"].append([p, pf.get(p), qf.get(p), qn.get(p)])
        elif qf.get(p) == qn.get(p):
            out["committed"].append([p, pn.get(p), qn.get(p)])
        elif qf.get(p) == pf.get(p):
            out["uncommitted"].append([p, pn.get(p), qn.get(p)])
        else:
            out["diverged"].append([p, pf.get(p), qf.get(p), qn.get(p)])
    for k in ("committed", "uncommitted", "diverged"):
        out[k + "_count"] = len(out[k])
        out[k] = out[k][:10]
    return out


def _probe_test(test, run_observed, rerun):
    # One test under probes, independent of the runner: the observed (unfaulted) run, then
    # for each probe point the test reached, up to per_point faulted reruns. ``rerun()``
    # runs a fresh copy of the test and returns True when it failed.
    _begin(test, "observe", None)
    run_observed()
    observed = _end()
    for key, obs in observed.items():
        _OUT["observed"].append({"test": test, "target": "::".join(key),
                                 "lines": obs["lines"], "exit": obs["exit"]})
        for point in _TARGETS[key]["points"]:
            if point["line"] not in obs["lines"]:
                continue
            done = _DONE.get((key, point["line"]), 0)
            if done >= _P.get("per_point", 2):
                continue
            _DONE[(key, point["line"])] = done + 1
            if _OUT["reruns"] >= _P.get("max_reruns", 48) or time.time() > _DEADLINE:
                _OUT["truncated"] = True
                break
            _OUT["reruns"] += 1
            _begin(test, "fault", {"key": key, "line": point["line"], "exc": point["exc"]})
            try:
                failed = rerun()
            except Exception as e:
                _OUT["errors"].append("%s: %s" % (test, type(e).__name__))
                failed = True
            rec = _end().get(key)
            if rec is None:
                continue
            _OUT["faults"].append({
                "test": test, "target": "::".join(key), "line": point["line"],
                "exc": point["exc"], "fired": rec["fault"] is not None,
                "handled": rec["handled"], "exit": rec["exit"],
                "normal_exit": obs["exit"], "state": _diff(obs, rec),
                "test_failed": failed})


if spec["style"] == "pytest":
    import pytest as _pytest
    from _pytest.runner import runtestprotocol as _rtp

    def _reset_item(item):
        # Before re-running an item: forget fixture setups that failed under a fault (their
        # cached error would fail every later run), drop the item's leftover setup state, and
        # discard the cached test-class instance (state on ``self`` must not leak between
        # runs). The hazards were found by reading pytest-rerunfailures 16.7 (MPL-2.0); this
        # is our own code.
        info = getattr(item, "_fixtureinfo", None)
        for defs in getattr(info, "name2fixturedefs", {}).values():
            for fd in defs:
                cached = getattr(fd, "cached_result", None)
                if cached is not None and len(cached) > 2 and cached[2] is not None:
                    fd.cached_result = None
                    if hasattr(fd, "_finalizers"):
                        fd._finalizers.clear()
        stack = getattr(getattr(item.session, "_setupstate", None), "stack", None)
        if stack is not None and item in stack:
            del stack[item]
        if getattr(item, "_instance", None) is not None:
            del item._instance
            item._obj = None
        if hasattr(item, "_initrequest"):
            item._initrequest()

    class _ProbePlugin:
        @_pytest.hookimpl(tryfirst=True)
        def pytest_runtest_protocol(self, item, nextitem):
            item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)

            def rerun():
                _reset_item(item)
                return any(r.failed for r in _rtp(item, nextitem=nextitem, log=False))

            _probe_test(normal(item.nodeid), lambda: _rtp(item, nextitem=nextitem, log=True),
                        rerun)
            item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
            return True

    probe_plugins = [_ProbePlugin()]
else:
    import unittest as _ut

    def probe_wrap(case, test_id):
        # unittest (D95): the case's own run reports to the real result; each faulted rerun
        # is a fresh instance of the same test method with a throwaway result. The suite
        # still handles class and module fixtures (they stay set up around the reruns).
        original = case.run

        def run(result=None):
            def rerun():
                fresh = type(case)(case._testMethodName)
                scratch = _ut.TestResult()
                fresh.run(scratch)
                return not scratch.wasSuccessful()

            _probe_test(test_id, lambda: original(result), rerun)

        case.run = run


def probe_finish():
    _M.set_events(_TOOL, 0)
    print("\nPIPELINE_PROBE_" + spec["nonce"] + "=" + json.dumps(_OUT), flush=True)
'''


# ----------------------------------------------------------------------------- findings


@dataclass
class ProbeFinding:
    id: str
    kind: str  # swallowed | partial
    target: str
    line: int
    text: str
    exc: str
    test: str
    detail: str
    # D106 (failurepath.assess): can the faulted call raise (raises/total/unknown), why, and
    # the platform's verdict (defect/benign/open/waived); empty on records made before it
    reach: str = ""
    why: str = ""
    verdict: str = ""
    # the parameters (``self`` included) whose state the finding is about
    roots: tuple = ()

    def render(self) -> str:
        text = (f"[{self.id}] {self.kind.upper()} in {self.target} (line {self.line}: "
                f"`{self.text}`), raising {self.exc or 'RuntimeError'} there, test {self.test}: "
                f"{self.detail}")  # fmt: skip
        if self.verdict:
            text += f" PLATFORM ANALYSIS ({self.verdict}): {self.why}."
        return text


@dataclass
class ProbeReport:
    ran: bool
    targets: list = field(default_factory=list)  # target keys
    points: int = 0
    reruns: int = 0
    findings: list = field(default_factory=list)
    swallowed_unchanged: int = 0
    truncated: bool = False
    note: str = ""
    preexisting: list = field(default_factory=list)  # signatures also found on the base tree

    def without(self, base: "ProbeReport | None") -> "ProbeReport":
        """This report minus the findings the base tree already has (the change did not
        introduce them), renumbered."""
        if base is None or not base.ran:
            return self
        known = {signature(f) for f in base.findings}
        kept, old = [], []
        for f in self.findings:
            (old if signature(f) in known else kept).append(f)
        for i, f in enumerate(kept, 1):
            f.id = f"P{i}"
        self.findings = kept
        self.preexisting = [list(signature(f)) for f in old]
        return self

    def summary(self) -> str:
        if not self.ran:
            return f"Fault probes did not run: {self.note}"
        head = (f"Fault probes: {len(self.targets)} changed functions, {self.points} call "
                f"lines, {self.reruns} faulted test runs"
                + (" (budget reached)" if self.truncated else "")
                + f"; {len(self.findings)} findings"
                + (f"; {self.swallowed_unchanged} handled faults changed nothing"
                   if self.swallowed_unchanged else "")
                + (f"; {len(self.preexisting)} more also occur on the base tree (not shown)"
                   if self.preexisting else ""))  # fmt: skip
        if self.note:
            head += f" ({self.note})"
        return "\n".join([head, *(f.render() for f in self.findings)])

    def as_record(self) -> dict:
        return {**asdict(self), "summary": self.summary()}

    @classmethod
    def from_record(cls, data: dict | None):
        if not isinstance(data, dict):
            return None
        data = {k: v for k, v in data.items() if k != "summary"}
        data["findings"] = [ProbeFinding(**{**f, "roots": tuple(f.get("roots", ()))})
                            for f in data.get("findings", [])]  # fmt: skip
        data["preexisting"] = [list(x) for x in data.get("preexisting", [])]
        return cls(**data)


def _readable(rows):
    return [r for r in rows if not any(isinstance(v, str) and v.startswith("<repr failed")
                                       for v in r[1:])]  # fmt: skip


def signature(finding) -> tuple:
    """What makes two findings the same across trees: kind, function and the faulted line's
    text (line numbers move when code above changes)."""
    return (finding.kind, finding.target, " ".join(finding.text.split()))


def _root(path: str) -> str:
    """The parameter a snapshot path starts from (``self._db._storage.writes`` -> self)."""
    import re

    return re.split(r"[.\[]", path, maxsplit=1)[0]


def _paths(rows, limit=3):
    """``path: before -> after`` for state rows. A snapshot has no entry for a path that held
    an object (its attributes are listed instead) or did not exist: shown as ``<object>`` or
    ``<absent>``, not as None (2026-11-16: "self._working_storage: None -> None" was shown
    to an implementer for an attribute that became a MemoryStorage)."""
    paths = [r[0] for r in rows]

    def shown(path, value):
        if value is not None:
            return value
        nested = any(q.startswith(path + ".") or q.startswith(path + "[") for q in paths)
        return "<object>" if nested else "<absent>"

    return "; ".join(f"{r[0]}: {shown(r[0], r[1])} -> {shown(r[0], r[2])}"
                     for r in rows[:limit])


def analyze(raw: dict | None, targets: list[ProbeTarget], note="") -> ProbeReport:
    """Findings from a probe run's raw marker data (see PROBE_SETUP)."""
    keys = [t.key for t in targets]
    points = sum(len(t.points) for t in targets)
    if not isinstance(raw, dict):
        return ProbeReport(False, keys, points, note=note or "no probe output")
    text = {(t.key, p.line): p.text for t in targets for p in t.points}
    seen, findings, unchanged, merged = set(), [], 0, {}
    for f in raw.get("faults", []):
        if not f.get("fired") or not f.get("exit"):
            continue
        st = f.get("state") or {}
        kind_exit, value = f["exit"]
        normal = f.get("normal_exit") or [None, None]
        committed = _readable(st.get("committed", []))
        uncommitted = _readable(st.get("uncommitted", []))
        diverged = _readable(st.get("diverged", []))
        constructor = f["target"].rsplit(".", 1)[-1].rsplit("::", 1)[-1] in CONSTRUCTORS
        detail, kind = "", None
        if kind_exit == "return":
            changed = normal[0] != "return" or normal[1] != value
            if changed or diverged or uncommitted:
                kind = "swallowed"
                parts = [f"the exception was handled (next line {f.get('handled')}) and the "
                         f"function returned {value}"]
                if normal[0] == "return":
                    parts.append(f"without the fault it returns {normal[1]}")
                elif normal[0] == "raise":
                    parts.append(f"without the fault it raises {normal[1]}")
                if diverged:
                    parts.append("state differs from an unfaulted call: " + "; ".join(
                        f"{r[0]}: {r[1]} -> {r[2]} (unfaulted: {r[3]})" for r in diverged[:3]))
                if uncommitted:
                    parts.append("left unchanged although an unfaulted call changes it: "
                                 + _paths(uncommitted))  # fmt: skip
                detail = "; ".join(parts) + "."
            else:
                unchanged += 1
        elif committed and uncommitted and not constructor:
            kind = "partial"
            detail = (f"the function raised {value} after part of its state change was "
                      f"applied. Applied as in an unfaulted call: {_paths(committed)}"
                      f"{' (+%d more)' % (st.get('committed_count', 0) - 3) if st.get('committed_count', 0) > 3 else ''}. "  # noqa: E501
                      f"Not applied (an unfaulted call changes it): {_paths(uncommitted)}.")
        if kind is None:
            continue
        sig = (kind, f["target"], f["line"])
        if sig in seen:
            continue
        seen.add(sig)
        if kind == "partial":
            # one finding per distinct half-applied state of a function: faults on several
            # lines between the same two state changes are the same defect
            shape = (f["target"], tuple(r[0] for r in committed), tuple(r[0] for r in uncommitted))
            if shape in merged:
                first = merged[shape]
                first.detail = first.detail.replace(" Applied as", f" (also when line {f['line']} "
                                                    "raises.) Applied as", 1)  # fmt: skip
                continue
        roots = sorted({_root(r[0]) for r in committed + uncommitted + diverged})
        findings.append(ProbeFinding(
            f"P{len(findings) + 1}", kind, f["target"], f["line"],
            text.get((f["target"], f["line"]), ""), f.get("exc") or "", f["test"], detail,
            roots=tuple(roots)))
        if kind == "partial":
            merged[shape] = findings[-1]
    return ProbeReport(True, keys, points, int(raw.get("reruns", 0)), findings, unchanged,
                       bool(raw.get("truncated")), note)  # fmt: skip


def probe_change(tests, base_commit, base_files, files, base_graph, graph, checks=None,
                 overlay=None, commit=None, is_test=None) -> "ProbeReport":  # fmt: skip
    """Probe a change (the gate's committed candidate, or a session's uncommitted overlay on
    ``base_commit``): its changed functions through the tests that reach them, minus the
    findings the same probes give on the base tree."""
    from .impact import delta, impact

    d = delta(base_graph, graph)
    ids = [i for i in d.added + d.modified if graph.symbols.get(i) is not None
           and graph.symbols[i].kind in ("function", "method")]  # fmt: skip
    targets = targets_of(base_files, files, ids, is_test)
    selected = impact(base_graph, graph, d).test_files(limit=MAX_TEST_FILES) if targets else []
    report = tests.probe(commit or base_commit, targets, selected, checks, overlay=overlay)
    before = targets_of(base_files, base_files, [t.key for t in targets if t.path in base_files],
                        is_test)  # fmt: skip
    if report.ran and report.findings and before:
        old_tests = [t for t in selected if t in base_files]
        report = report.without(tests.probe(base_commit, before, old_tests))
    return report


def probe_spec(targets: list[ProbeTarget], seconds=PROBE_SECONDS, max_reruns=MAX_RERUNS,
               per_point=PER_POINT):  # fmt: skip
    return {"targets": [t.as_spec() for t in targets], "seconds": seconds,
            "max_reruns": max_reruns, "per_point": per_point}  # fmt: skip


def parse_marker(output: str, nonce: str):
    """The probe marker's data, or None (absent, duplicated or malformed)."""
    import re

    found = re.findall(r"^PIPELINE_PROBE_" + nonce + r"=(\{.*\})$", output, re.M)
    if len(found) != 1:
        return None
    try:
        data = json.loads(found[0])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None
