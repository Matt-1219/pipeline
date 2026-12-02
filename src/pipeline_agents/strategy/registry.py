"""The architecture registry and plan status, written only from evidence (2026-11-19).

``snapshot(store, root)`` records a root's main as the registry sees it: one component per
library module (its docstring's first line, the in-repository modules it imports and those that
import it, its layer, the test files that mention it, its size) and every public class,
function and method with its signature and docstring line. It is incremental: a commit already
recorded is not read again, so calling it after every verified integration costs one
``rev-parse`` when nothing changed. Modules that disappear are kept as ``removed``.

``capabilities(store, root)`` records each goal of the root with the state its own records give
(queue view: verified, parked, running, ...), the verifying commit and the public symbols its
description names.

``sync_plans(store, main, roots)`` moves each work package to the state the pipeline shows (goal
pipeline record, reserve, root queue), then each milestone (done when every package is
verified; blocked when one is rejected, parked, failed or abandoned and none is in flight) and
each initiative (done when every milestone is done). It returns what changed, which is what
the supervisor's strategic trigger looks at.
"""

import ast
import json
import re
from pathlib import Path

from .store import IN_FLIGHT, SETTLED_BAD, StrategyStore

DETAIL_MAX = 20  # roots with more modules are listed by name only (by layer)
QUEUE_STATE = {"queued": "admitted", "waiting": "admitted", "planning": "running",
               "running": "running", "replanning": "running", "parked": "parked",
               "verified": "verified", "done": "running", "failed": "failed",
               "abandoned": "abandoned"}  # fmt: skip


def main_commit(root: Path) -> str:
    from ..engineering.driver import git

    return git(Path(root) / "repo.git", "rev-parse", "refs/heads/main")


def _module_name(path: str) -> str:
    name = path.removesuffix(".py").replace("/", ".")
    return name.removesuffix(".__init__")


def _first_line(text) -> str:
    return (str(text or "").strip().splitlines() or [""])[0][:200]


def _signature(node) -> str:
    try:
        args = ast.unparse(node.args)
    except Exception:  # noqa: BLE001 - a signature is informative only
        args = "..."
    return f"{node.name}({args})"


def analyse(sources: dict, tests: dict) -> tuple[list[dict], list[dict]]:
    """(modules, symbols) of a library's sources; ``tests`` are the test files' texts."""
    from ..engineering.architecture import strongly_connected

    names = {_module_name(p): p for p in sources}
    deps, symbols, summaries, lines = {}, [], {}, {}
    for path, text in sorted(sources.items()):
        lines[path] = text.count("\n") + 1
        try:
            tree = ast.parse(text)
        except SyntaxError:
            deps[path], summaries[path] = set(), "(does not parse)"
            continue
        summaries[path] = _first_line(ast.get_docstring(tree))
        found = set()
        package = _module_name(path).split(".")
        if not path.endswith("__init__.py"):
            package = package[:-1]
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    stem = package[:len(package) - node.level + 1] if node.level > 1 else package
                    base = ".".join([*stem, *([base] if base else [])])
                targets = [base] + [f"{base}.{a.name}" for a in node.names]
            for t in targets:
                while t:
                    if t in names and names[t] != path:
                        found.add(names[t])
                        break
                    t = t.rpartition(".")[0]
        deps[path] = found
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("_"):
                    symbols.append({"path": path, "name": node.name, "kind": "function",
                                    "signature": _signature(node),
                                    "doc": _first_line(ast.get_docstring(node))})
            elif isinstance(node, ast.ClassDef):
                public = not node.name.startswith("_")
                if public:
                    symbols.append({"path": path, "name": node.name, "kind": "class",
                                    "signature": f"class {node.name}",
                                    "doc": _first_line(ast.get_docstring(node))})
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                            not sub.name.startswith("_") or sub.name == "__init__"):
                        if not public and sub.name == "__init__":
                            continue
                        symbols.append({"path": path, "name": f"{node.name}.{sub.name}",
                                        "kind": "method", "signature": _signature(sub),
                                        "doc": _first_line(ast.get_docstring(sub))})
    layer = {}
    for component in strongly_connected(sorted(sources), deps):
        below = [layer[d] for m in component for d in deps[m] if d not in component]
        for m in component:
            layer[m] = 1 + max(below) if below else 0
    dependents = {p: sorted(q for q, ds in deps.items() if p in ds) for p in sources}
    modules = []
    for path in sorted(sources):
        mod = _module_name(path)
        leaf = mod.rsplit(".", 1)[-1]
        mentions = sorted(t for t, text in tests.items()
                          if mod in text or (leaf != "__init__" and f"import {leaf}" in text))
        modules.append({"path": path, "layer": layer.get(path, 0), "summary": summaries[path],
                        "depends": sorted(deps[path]), "dependents": dependents[path],
                        "tests": mentions[:20], "lines": lines[path]})  # fmt: skip
    return modules, symbols


def snapshot(store: StrategyStore, root: Path, commit=None) -> dict:
    """Record the root's main (or ``commit``) unless it is already recorded."""
    from ..engineering.driver import config, layout_of
    from ..engineering.goalgen import _main_sources
    from ..engineering.workspace import load_tree

    root = Path(root)
    commit = commit or main_commit(root)
    if store.has_snapshot(root.name, commit):
        return {"root": root.name, "commit": commit, "recorded": False}
    sources = _main_sources(root, commit)
    tree = load_tree(root / "repo.git", commit, layout_of(config(root)))
    tests = {p: t for p, t in tree.items() if p.endswith(".py") and p not in sources
             and ("test" in p.split("/")[0] or "/tests/" in p or p.split("/")[-1]
                  .startswith("test_"))}  # fmt: skip
    modules, symbols = analyse(sources, tests)
    changed = store.record_snapshot(root.name, commit, modules, symbols)
    return {"root": root.name, "commit": commit, "recorded": True, "modules": len(modules),
            "symbols": len(symbols), **changed}


def capabilities(store: StrategyStore, root: Path) -> list[str]:
    """Record every goal of the root as a capability with its state; returns the keys whose
    state changed."""
    from ..engineering.driver import load_goal, objectives
    from ..engineering.parking import queue_view
    from ..engineering.supply import provenance

    root = Path(root)
    names = {s["name"].split(".")[-1]: s["name"] for s in store.symbols(root.name)}
    changed = []
    obj = objectives(root) if (root / "objectives.db").exists() else None
    try:
        for view in queue_view(root):
            key = view["key"]
            try:
                goal = load_goal(root, key)
                title, text = goal.title, goal.description
            except (OSError, KeyError, ValueError):
                title, text = key, ""
            raw = {}
            path = root / "goals" / f"{key}.json"
            if path.exists():
                try:
                    raw = json.loads(path.read_text())
                except ValueError:
                    raw = {}
            commit, evidence = None, {"queue_state": view["state"]}
            if obj is not None:
                last = obj.verification(key) if obj.objective(key, missing_ok=True) else None
                if last is not None:
                    commit = last["commit_id"]
                    evidence["verification"] = {"commit": commit,
                                                "verified": bool(last["verified"]),
                                                "time": last["created"]}  # fmt: skip
            named = sorted({names[w] for w in _identifiers(text) if w in names})
            summary = text.split("\n\nConventions")[0].split("\n\nResearch background")[0]
            if store.set_capability(root.name, key, title, summary, view["state"],
                                    provenance(raw) if raw else "human", commit, named,
                                    evidence):  # fmt: skip
                changed.append(key)
    finally:
        if obj is not None:
            obj.close()
    return changed


def _identifiers(text) -> set:
    import re

    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", str(text or "")))


def package_state(main: Path, root: Path, package: dict) -> tuple[str, str]:
    """(state, detail) of a work package from the pipeline's own records."""
    from ..engineering.parking import queue_view

    key = package["key"]
    for view in queue_view(root):
        if view["key"] == key:
            return QUEUE_STATE.get(view["state"], "running"), view.get("detail", "")
    if (Path(main) / "runs" / "goalgen" / "reserve" / root.name / f"{key}.json").exists():
        return "reserved", "validated; waiting for admission"
    run = package.get("goalgen_run")
    if run:
        folder = Path(main) / "runs" / "goalgen" / run
        record = folder / "record.json"
        if record.exists():
            entry = json.loads(record.read_text()).get(key)
            if entry is not None:
                if entry.get("stage") == "staged":
                    return ("reserved" if entry.get("reserved") else "evaluating",
                            entry.get("reserve_refused", "validated"))
                reasons = entry.get("reasons") or entry.get("problems") or []
                return "rejected", f"{entry.get('stage')}: " + "; ".join(
                    str(r) for r in reasons)[:400]
        waiting = folder / "waiting.json"  # D206
        if waiting.exists():
            try:
                after = json.loads(waiting.read_text()).get(key)
            except (OSError, ValueError):
                after = None
            if after:
                return "evaluating", "waiting for prerequisite(s) to be verified: " + ", ".join(
                    map(str, after))
        if (folder / "evaluate.pending").exists() or (folder / "evaluate.lock").exists():
            return "evaluating", "in the goal pipeline"
    return package["status"], package.get("detail") or ""



_VERSIONED = re.compile(r"^(?P<base>.+)-v(?P<n>[2-9]|[1-9][0-9])$")


def _infer_superseded(store, pkgs):
    """D248 (live 11-22: window 5 re-specified hash-chain-log as hash-chain-log-v2 without
    `supersedes`; v2 verified, v1 stayed `rejected` and kept m-immutable-log blocked): in one
    milestone and root, a rejected, failed or parked package K is superseded once K-vN (N >= 2)
    is verified. Recorded as abandoned with the inference in its detail."""
    verified = {(p["root"], p["key"]) for p in pkgs if p["status"] == "verified"}
    for p in pkgs:
        if p["status"] not in ("rejected", "failed", "parked"):
            continue
        for root, key in sorted(verified):
            m = _VERSIONED.match(key)
            if root == p["root"] and m and m.group("base") == p["key"]:
                why = (f"superseded by {root}/{key} (inferred: a verified -v{m.group('n')} "
                       "re-specification of the same key, D248)")
                store.set_state("packages", p["id"], "abandoned", why, by="platform (sync)")
                break

def sync_plans(store: StrategyStore, main: Path, roots) -> dict:
    """Package, milestone and initiative states from the pipeline's records."""
    by_name = {Path(r).name: Path(r) for r in roots}
    out = {"packages": [], "milestones_done": [], "milestones_blocked": [],
           "initiatives_done": []}  # fmt: skip
    for p in store.packages():
        root = by_name.get(p["root"])
        if root is None or p["status"] in ("verified", "abandoned"):
            continue
        state, detail = package_state(main, root, p)
        if store.set_state("packages", p["id"], state, detail):
            out["packages"].append({"id": p["id"], "before": p["status"], "after": state})
            if state in ("rejected", "failed", "parked"):
                _report(store, p, state, detail)
    for m in store.milestones():
        if m["status"] in ("done", "abandoned", "deferred"):
            continue
        pkgs = store.packages(m["id"])
        if not pkgs:
            continue
        _infer_superseded(store, pkgs)
        pkgs = store.packages(m["id"])
        states = [p["status"] for p in pkgs]
        # done: every package verified or abandoned (superseded by a re-specification, or
        # dropped by a recorded decision), at least one verified
        if all(s in ("verified", "abandoned") for s in states) and "verified" in states:
            evidence = {p["id"]: "verified" for p in pkgs}
            if store.set_state("milestones", m["id"], "done", by="platform (sync)",
                               evidence=evidence):  # fmt: skip
                out["milestones_done"].append(m["id"])
        elif any(s in SETTLED_BAD for s in states) and not any(s in IN_FLIGHT for s in states):
            if store.set_state("milestones", m["id"], "blocked", by="platform (sync)",
                               evidence={p["id"]: p["status"] for p in pkgs}):  # fmt: skip
                out["milestones_blocked"].append(m["id"])
        elif m["status"] == "blocked" and any(s in IN_FLIGHT for s in states):
            store.set_state("milestones", m["id"], "active", by="platform (sync)")
    for ini in store.rows("initiatives"):
        if ini["status"] in ("done", "abandoned", "deferred"):
            continue
        ms = store.milestones(ini["id"])
        if ms and all(m["status"] == "done" for m in ms):
            if store.set_state("initiatives", ini["id"], "done", by="platform (sync)"):
                out["initiatives_done"].append(ini["id"])
    return out


def _report(store: StrategyStore, p: dict, state: str, detail: str):
    """XIX.2: the pipeline found a problem with one of Flash's packages: a failure report in
    Flash's inbox, not only a state in its plans (2026-11-19). Once per package and state."""
    try:
        store.post("failure", "platform", "goal pipeline (review, author, validation)", "flash",
                   f"package {p['id']} {state}",
                   f"Work package {p['id']} ({p['title']}) of milestone {p['milestone_id']} ended "
                   f"{state} in the pipeline: {detail}", root=p["root"], objective=p["key"],
                   evidence={"package": p["id"], "goalgen_run": p["goalgen_run"]},
                   requested="decide: re-specify (package_detail shows the findings), attach a "
                             "tested reference (try_code), defer or abandon",
                   source=f"package:{p['id']}:{state}")  # fmt: skip
    except PermissionError:
        pass  # the open-message bound: the state is in the plans either way


def sync(store: StrategyStore, main: Path, roots) -> dict:
    """Snapshot every root (incremental), record capabilities, then plan states."""
    out = {"snapshots": [], "capabilities": {}}
    for root in roots:
        try:
            s = snapshot(store, root)
        except Exception as exc:  # noqa: BLE001 - one unreadable root must not stop the rest
            s = {"root": Path(root).name, "error": f"{type(exc).__name__}: {exc}"[:300]}
        if s.get("recorded") or s.get("error"):
            out["snapshots"].append(s)
        changed = capabilities(store, root)
        if changed:
            out["capabilities"][Path(root).name] = changed
    out.update(sync_plans(store, main, roots))
    return out


def overview(store: StrategyStore, roots, limit=5000) -> str:
    """The registry as a strategic model sees it first: per root its commit, modules by layer
    with their summaries, and its capabilities by state."""
    parts = []
    for root in roots:
        name = Path(root).name
        snaps = store.rows("snapshots", "root=?", (name,))
        head = max(snaps, key=lambda s: s["at"])["commit_id"][:10] if snaps else "?"
        comps = sorted(store.components(name), key=lambda c: (c["layer"], c["path"]))
        caps = store.capabilities(name)
        by_state = {}
        for c in caps:
            by_state.setdefault(c["status"], []).append(c["key"])
        lines = [f"## {name} (main {head}; {len(comps)} modules, "
                 f"{len(store.symbols(name))} public symbols)"]
        if len(comps) <= DETAIL_MAX:
            for c in comps:
                lines.append(f"- L{c['layer']} {c['path']} ({c['lines']} lines): "
                             f"{c['summary'][:110]}")
        else:  # a large root: names by layer (module_detail gives one module in full)
            layers = {}
            for c in comps:
                layers.setdefault(c["layer"], []).append(c["path"].rsplit("/", 1)[-1]
                                                         .removesuffix(".py"))
            for layer, names in sorted(layers.items()):
                lines.append(f"- L{layer} ({len(names)}): " + ", ".join(names))
        for state in ("verified", "running", "planning", "queued", "parked", "failed"):
            if by_state.get(state):
                lines.append(f"  {state}: " + ", ".join(sorted(by_state[state])))
        parts.append("\n".join(lines))
    text = "\n\n".join(parts)
    return text if len(text) <= limit else text[:limit] + "\n...[truncated: ask module_detail]"
