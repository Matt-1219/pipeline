"""One owner for inherited work (D144).

A replan's items inherit the work of blocked items (D97): the best-ranked predecessor's
version of a file is applied *whole* to the first item whose scope contains the file; later
items that share the file see it only through main. A planner may still split that work
between items by function. Then the first item carries all of it, and its own text reserves
part of it for a later item.

Found live on 2026-11-16 (TinyDB replan 2): ``tx-deferred-list`` and ``tx-commit-restore``
both inherited ``tx-events``' candidate (one file, every visible operator test passing). The
first item's text said "Do not modify ``_commit``, ``_rollback`` or ``_restore`` in this item";
its implementer submitted the inherited change (gate 10/10) and the review rejected it for
exactly those methods; a later attempt that removed them broke two operator tests passing on
main (D136). The two items' texts and the platform's inheritance could not both be honoured.

The fix here is in the plan, before the premise adjudication and the plan review: when an
item would receive inherited work (it owns the file) and that work already makes some of a
*later* item's planned tests pass that fail on the unchanged repository, the later item is
merged into the owner. The merged item states that the reservations between the two parts
no longer apply, carries both items' tests, scope, contracts and dependencies, and is
reviewed as one item. Nothing widens beyond the two planned items: the merged scope is the
union of scopes the planner chose and the plan review approves. When the inherited work does
not touch a later item's tests (an unrelated feature in the same file), nothing is merged.
"""

import ast
import io
import re
import tokenize

MERGE_NOTE = (
    "THIS ITEM MERGES THE PLANNED ITEMS {keys} (D144). They inherit the same earlier work, "
    "which the platform applies whole to this item's workspace, and that work already does "
    "part of {later} ({gain}). One item owns that work now: where a part's text below reserves "
    "changes for the other part or for a follow-up or prerequisite item (for example 'do not "
    "modify X in this item' or 'implemented in a follow-up item'), that reservation no longer "
    "applies. Both parts are this item's work; its tests are both parts' tests.")


def _sanitize(key: str) -> str:
    return re.sub(r"\W", "_", key).strip("_") or "item"


def _top_level(source: str) -> dict:
    """{name: source segment} of the top-level definitions (functions, classes, assigned
    names) of a test module; {} when it does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    out = {}
    for node in tree.body:
        names = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
        for name in names:
            out[name] = ast.get_source_segment(source, node) or ""
    return out


def _rename(source: str, renames: dict) -> str:
    """Rename NAME tokens (not attributes after a dot, not text inside strings)."""
    if not renames:
        return source
    edits = []
    prev = None
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if (tok.type == tokenize.NAME and tok.string in renames
                and not (prev is not None and prev.type == tokenize.OP and prev.string == ".")):
            edits.append((tok.start, tok.end, renames[tok.string]))
        if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT,
                            tokenize.DEDENT):
            prev = tok
    lines = source.splitlines(True)
    for (row, col), (_erow, ecol), new in reversed(edits):
        line = lines[row - 1]
        lines[row - 1] = line[:col] + new + line[ecol:]
    return "".join(lines)


def _drop(source: str, names: set) -> str:
    """Remove the top-level definitions ``names`` (identical copies of the other part's)."""
    if not names:
        return source
    tree = ast.parse(source)
    lines = source.splitlines(True)
    spans = []
    for node in tree.body:
        name = getattr(node, "name", None)
        if name is None and isinstance(node, ast.Assign) and len(node.targets) == 1 and (
                isinstance(node.targets[0], ast.Name)):
            name = node.targets[0].id
        if name in names:
            first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            spans.append((first, node.end_lineno))
    for first, last in sorted(spans, reverse=True):
        del lines[first - 1:last]
    return "".join(lines)


def merge_test_sources(first: str, second: str, suffix: str) -> tuple[str, dict]:
    """One test module from two: identical top-level definitions once, colliding different
    ones renamed in ``second`` (``name`` -> ``name_<suffix>``). Returns (source, renames)."""
    if not second.strip():
        return first, {}
    if not first.strip():
        return second, {}
    a, b = _top_level(first), _top_level(second)
    same = {n for n in b if n in a and a[n].strip() == b[n].strip()}
    renamed = {n for n in b if n in a and n not in same}
    # an identical definition that uses a renamed one is not the same in both parts
    changed = True
    while changed:
        changed = False
        for n in sorted(same):
            used = set(re.findall(r"\b\w+\b", b[n])) - {n}
            if used & renamed:
                same.discard(n)
                renamed.add(n)
                changed = True
    renames = {n: f"{n}_{suffix}" for n in sorted(renamed)}
    body = _rename(_drop(second, same), renames)
    return first.rstrip() + "\n\n\n" + body.lstrip("\n"), renames


def _union(*lists):
    out = []
    for seq in lists:
        for x in seq or ():
            if x not in out:
                out.append(x)
    return out


def merge_items(a: dict, b: dict, gain: str) -> tuple[dict, dict]:
    """Item ``b`` merged into ``a`` (``a`` keeps its key). Returns (item, test renames)."""
    suffix = _sanitize(b["key"])
    tests, renames = merge_test_sources(a.get("tests", ""), b.get("tests", ""), suffix)
    holdout, more = merge_test_sources(a.get("holdout", ""), b.get("holdout", ""), suffix)
    renames.update(more)
    note = MERGE_NOTE.format(keys=f"{a['key']} and {b['key']}", later=b["key"], gain=gain)
    objective = (f"{note}\n\nPART 1 (planned as {a['key']}: {a.get('title', '')}):\n"
                 f"{a.get('objective', '').strip()}\n\nPART 2 (planned as {b['key']}: "
                 f"{b.get('title', '')}):\n{b.get('objective', '').strip()}")
    provides = _union(a.get("provides"), b.get("provides"))
    merged = {**a,
              "title": f"{a.get('title', '')} + {b.get('title', '')}",
              "kind": a.get("kind") if a.get("kind") == b.get("kind") else "feature",
              "objective": objective,
              "scope": _union(a.get("scope"), b.get("scope")),
              "claims": _union(a.get("claims"), b.get("claims")),
              "depends_on": [d for d in _union(a.get("depends_on"), b.get("depends_on"))
                             if d not in (a["key"], b["key"])],
              "provides": provides,
              "uses": [u for u in _union(a.get("uses"), b.get("uses")) if u not in provides],
              "tests": tests, "holdout": holdout,
              "tier": "manager" if "manager" in (a.get("tier"), b.get("tier")) else a.get("tier"),
              "indivisible": "; ".join(x for x in (a.get("indivisible"), b.get("indivisible"))
                                       if x),
              "merged_from": _union(a.get("merged_from") or [a["key"]],
                                    b.get("merged_from") or [b["key"]])}  # fmt: skip
    return merged, renames


def _order(items: dict) -> list | None:
    done, out, pending = set(), [], dict.fromkeys(items)
    while pending:
        ready = [k for k in pending if all(d in done or d not in items
                                           for d in items[k].get("depends_on") or ())]
        if not ready:
            return None
        for k in sorted(ready):
            done.add(k)
            out.append(k)
            del pending[k]
    return out


def _ancestors(items: dict, key) -> set:
    seen, todo = set(), [key]
    while todo:
        for dep in items.get(todo.pop(), {}).get("depends_on") or ():
            if dep not in seen and dep in items:
                seen.add(dep)
                todo.append(dep)
    return seen


def gained(item: dict, items: dict, files: dict, tests, commit) -> tuple[int, int]:
    """(tests that fail on ``commit`` and pass with the inherited ``files`` of this item's
    scope and its prerequisites' scopes applied, tests run). (0, 0) when nothing runs."""
    from .workspace import in_scope

    scope = list(item.get("scope") or ())
    for dep in _ancestors(items, item["key"]):
        scope += list(items[dep].get("scope") or ())
    overlay = {p: t for p, t in files.items() if in_scope(p, tuple(scope))}
    if not overlay:
        return 0, 0
    source = item.get("tests", "") + (
        "\n\n" + item["holdout"] if str(item.get("holdout", "")).strip() else "")
    try:
        base = tests.run(commit, {}, [], {"test_plan_item.py": source})
        work = tests.run(commit, overlay, [], {"test_plan_item.py": source})
    except (RuntimeError, OSError, ValueError):
        return 0, 0
    if not base.reported or not work.reported:
        return 0, 0
    gain = sum(1 for t, o in work.outcomes.items()
               if o == "pass" and base.outcomes.get(t) != "pass")
    return gain, len(work.outcomes)


def merge_inherited(plan: dict, files: dict, tests, commit) -> dict:
    """D144: ``plan`` with every later item whose planned tests the inherited ``files`` already
    advance merged into the item that owns those files (the first in dependency order whose
    scope contains one). Records ``plan["merges"]`` and report lines. Unchanged (the same
    dict) when nothing merges, when there are no inherited files or no sandbox, or when a
    merge would create a dependency cycle."""
    if not files or tests is None or not plan.get("items"):
        return plan
    items = {i["key"]: dict(i) for i in plan["items"]}
    keys = _order(items)
    if keys is None:
        return plan
    owner = {}
    for key in keys:
        for path in items[key].get("scope") or ():
            if path in files and path not in owner:
                owner[path] = key
    merges, renamed = [], {}
    for key in keys:
        if key not in items:
            continue
        owners = []
        for path in items[key].get("scope") or ():
            o = owner.get(path)
            while o is not None and o not in items:  # merged away: follow to its owner
                o = renamed.get(o)
            if o is not None and o != key and o not in owners:
                owners.append(o)
        if not owners:
            continue
        gain, of = gained(items[key], items, files, tests, commit)
        if gain <= 0:
            continue
        target = owners[0]
        # a merge must not close a cycle: no prerequisite of ``key`` may itself come after
        # ``target`` (target -> X -> key would become target -> X -> target)
        if any(target in _ancestors(items, dep) for dep in items[key].get("depends_on") or ()
               if dep != target):
            merges.append({"merged": key, "into": target, "applied": False,
                           "reason": "a merge would create a dependency cycle"})
            continue
        text = (f"the inherited work passes {gain} of its {of} planned tests that fail on the "
                "unchanged repository" if of else "")
        merged, test_renames = merge_items(items[target], items[key], text)
        items[target] = merged
        del items[key]
        renamed[key] = target
        for other in items.values():
            deps = [target if d == key else d for d in other.get("depends_on") or ()]
            other["depends_on"] = [d for d in _union(deps) if d != other["key"]]
        merges.append({"merged": key, "into": target, "applied": True, "gain": gain, "of": of,
                       "renames": test_renames})  # fmt: skip
    if not merges:
        return plan
    out = dict(plan)
    final = _order(items) or list(items)
    out["items"] = [items[k] for k in final]
    out["merges"] = merges
    out["report"] = list(plan.get("report") or []) + [
        (f"D144: item {m['merged']} merged into {m['into']}: they inherit the same work, which "
         f"already passes {m['gain']} of {m['merged']}'s {m['of']} planned tests")
        if m["applied"] else f"D144: item {m['merged']} not merged into {m['into']}: "
        f"{m['reason']}" for m in merges]  # fmt: skip
    # premise signals follow their test into the merged item (renamed where it collided)
    premises = []
    for p in plan.get("premises") or ():
        item = p.get("item")
        changes = {}
        while item in renamed:
            changes.update(next((m["renames"] for m in merges
                                 if m["applied"] and m["merged"] == item), {}))
            item = renamed[item]
        test = p.get("test", "")
        name = test.rsplit("::", 1)[-1]
        if name in changes:
            test = test[: len(test) - len(name)] + changes[name]
        premises.append({**p, "item": item, "test": test})
    if plan.get("premises") is not None:
        out["premises"] = premises
    return out
