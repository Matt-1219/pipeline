"""Deterministic specification validation for manager-written checks (T5 audit, 2026-11-03).

hier-demo-1 T5 was dispatched with checks that no implementation could pass: the
expected numbers were wrong under every reading of the objective. The referee gate
built to catch this was bypassed after a referee *timeout*. The repairs:

1. **Fail closed.** Checks enter the DAG only with satisfiability ``verified``: they
   passed against an independent reference implementation. A referee infrastructure
   failure (timeout, crash) is retried within the attempt budget and otherwise
   blocks the task as ``unverifiable``. It is never admitted.
2. **Literal contradictions** (this module, no model): the same call with the same
   literal arguments asserted to two different results, or to both a result and an
   exception. These are caught before any referee or worker time is spent.
3. **Repeated identical referee failures.** When independent referee runs fail the
   *same* assertion with the *same* computed value, the checks rather than the
   implementations are suspect. They get one revision with that counterexample; a
   recurrence ends the task as ``contradictory`` and is never re-dispatched.

Everything here is pure and deterministic. Callers write the incident records.
"""

import ast
import builtins
import math
import re

ADMISSIBLE = ("verified", "operator")


class _Not:
    pass


_NOT = _Not()


def _literal(node):
    """The Python value of a literal expression, or _NOT when not literal."""
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        pass
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
        if len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            try:
                return float(node.args[0].value)
            except (TypeError, ValueError):
                pass
    return _NOT


def _call_key(call):
    """A stable key for a call whose arguments are all literals, else None."""
    if not isinstance(call, ast.Call) or not isinstance(call.func, (ast.Name, ast.Attribute)):
        return None
    if any(_literal(a) is _NOT for a in call.args):
        return None
    if any(_literal(k.value) is _NOT for k in call.keywords):
        return None
    return ast.unparse(call)


def _accessor(node, bound):
    """(call_key, accessor) for `call`, `var`, `var[i]`, `len(var)`, `call[i]`, `len(call)`."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len":
        if len(node.args) == 1:
            base = _accessor(node.args[0], bound)
            if base and base[1] == "":
                return base[0], "len"
        return None
    if isinstance(node, ast.Subscript):
        base = _accessor(node.value, bound)
        idx = _literal(node.slice)
        if base and base[1] == "" and idx is not _NOT:
            return base[0], f"[{idx!r}]"
        return None
    if isinstance(node, ast.Name) and node.id in bound:
        return bound[node.id], ""
    key = _call_key(node)
    return (key, "") if key else None


def _differs(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool):
        return a != b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return not (math.isnan(a) and math.isnan(b))
        return abs(a - b) > max(tol, 1e-9 * max(1.0, abs(a), abs(b)))
    return a != b


def _exc_compatible(a, b):
    ea, eb = getattr(builtins, a, None), getattr(builtins, b, None)
    if isinstance(ea, type) and isinstance(eb, type):
        return issubclass(ea, eb) or issubclass(eb, ea)
    return a == b


def _is_raises_ctx(item):
    ctx = item.context_expr
    return (isinstance(ctx, ast.Call) and isinstance(ctx.func, ast.Attribute)
            and ctx.func.attr in ("assertRaises", "assertRaisesRegex"))  # fmt: skip


def _ordered(body):
    """Statements in source order, descending into for/if/while/with blocks (not into
    assertRaises blocks, which are handled as exception expectations)."""
    for node in body:
        yield node
        if isinstance(node, (ast.For, ast.If, ast.While)):
            yield from _ordered(node.body)
            yield from _ordered(node.orelse)
        elif isinstance(node, ast.With) and not any(_is_raises_ctx(i) for i in node.items):
            yield from _ordered(node.body)


def _assert_call(call, bound):
    f = call.func
    if not isinstance(f, ast.Attribute):
        return
    name, args = f.attr, call.args
    kw = {k.arg: k.value for k in call.keywords}
    if name in ("assertEqual", "assertAlmostEqual", "assertEquals") and len(args) >= 2:
        tol = 0.0
        if name == "assertAlmostEqual":
            d = kw.get("delta")
            places = kw.get("places", args[2] if len(args) > 2 else None)
            if d is not None and _literal(d) is not _NOT:
                tol = float(_literal(d))
            elif places is not None and _literal(places) is not _NOT:
                tol = 0.5 * 10 ** (-int(_literal(places)))
            else:
                tol = 0.5e-7
        for left, right in ((args[0], args[1]), (args[1], args[0])):
            acc, val = _accessor(left, bound), _literal(right)
            if acc and val is not _NOT:
                yield acc[0], acc[1], "value", val, tol, call.lineno
                return
    elif name == "assertIsNone" and args:
        acc = _accessor(args[0], bound)
        if acc:
            yield acc[0], acc[1], "value", None, 0.0, call.lineno
    elif name == "assertRaises" and len(args) >= 2 and isinstance(args[0], ast.Name):
        fn, rest = args[1], args[2:]
        if isinstance(fn, (ast.Name, ast.Attribute)) and all(_literal(a) is not _NOT for a in rest):
            key = ast.unparse(ast.Call(func=fn, args=list(rest), keywords=[]))
            yield key, "", "raises", args[0].id, 0.0, call.lineno


def _observations(code):
    """Yield (key, accessor, kind, value, tolerance, line) for each literal assertion."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        bound = {}
        for node in _ordered(fn.body):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    key = _call_key(node.value)
                    if key:
                        bound[target.id] = key
                    else:
                        bound.pop(target.id, None)
            elif isinstance(node, ast.With) and any(_is_raises_ctx(i) for i in node.items):
                item = next(i for i in node.items if _is_raises_ctx(i))
                exc = item.context_expr.args[0] if item.context_expr.args else None
                if not isinstance(exc, ast.Name):
                    continue
                for stmt in node.body:
                    call = stmt.value if isinstance(stmt, (ast.Expr, ast.Assign)) else None
                    key = _call_key(call)
                    if key:
                        yield key, "", "raises", exc.id, 0.0, stmt.lineno
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                yield from _assert_call(node.value, bound)
            elif isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
                t = node.test
                if len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
                    acc, val = _accessor(t.left, bound), _literal(t.comparators[0])
                    if acc and val is not _NOT:
                        yield acc[0], acc[1], "value", val, 0.0, node.lineno


def literal_contradictions(code: str) -> list[str]:
    """Assertions in `code` that no implementation can satisfy simultaneously."""
    seen, raises, errors = {}, {}, []
    for key, acc, kind, value, tol, line in _observations(code):
        if kind == "raises":
            prior = raises.get(key)
            if prior and not _exc_compatible(prior[0], value):
                errors.append(f"line {line}: `{key}` must raise {value} but line {prior[1]} "
                              f"requires {prior[0]}")  # fmt: skip
            raises.setdefault(key, (value, line))
            continue
        slot = (key, acc)
        if slot in seen:
            pv, ptol, pline = seen[slot]
            if _differs(pv, value, max(tol, ptol)):
                where = f"len({key})" if acc == "len" else f"{key}{acc}"
                errors.append(f"line {line}: `{where}` is asserted to equal {value!r}, but "
                              f"line {pline} asserts {pv!r}")  # fmt: skip
        else:
            seen[slot] = (value, tol, line)
    for (key, _acc), (value, _tol, line) in seen.items():
        if key in raises:
            exc, at = raises[key]
            errors.append(f"line {line}: `{key}` is asserted to return a value ({value!r}) but "
                          f"line {at} requires it to raise {exc}")  # fmt: skip
    return sorted(set(errors))


_FRAME = re.compile(r'File "[^"]*test_acceptance\.py", line (\d+), in (\w+)')
_ASSERT = re.compile(r"^(AssertionError|\w+Error): (.+)$", re.M)


def failure_signatures(output: str) -> set[str]:
    """`test:line:message` for every failing assertion in unittest output."""
    sigs = set()
    for block in re.split(r"^={20,}$", output, flags=re.M):
        frames = _FRAME.findall(block)
        msg = _ASSERT.search(block)
        if frames and msg:
            line, test = frames[-1]
            sigs.add(f"{test}:{line}:{msg.group(2).strip()[:200]}")
    return sigs


def suspect_assertions(runs) -> set[str]:
    """Failure signatures shared by at least two *independent* referee runs.

    `runs` is a list of (referee_identity, signatures). Two runs by the same referee
    identity are not independent and count once.
    """
    by_ref = {}
    for ref, sigs in runs:
        by_ref.setdefault(ref, set()).update(sigs)
    counts = {}
    for sigs in by_ref.values():
        for s in sigs:
            counts[s] = counts.get(s, 0) + 1
    return {s for s, c in counts.items() if c >= 2}


def admissible(record) -> bool:
    """A check record may enter the task DAG only if its satisfiability is verified.

    Legacy records (before 2026-11-03) carry no `satisfiability` key; they count as
    verified only when they hold a referee reference implementation.
    """
    if not record or not record.get("checks"):
        return False
    status = record.get("satisfiability")
    if status is None:
        return bool(record.get("reference"))
    return status == "verified"
