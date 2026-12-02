"""What happened to planned items of a given shape before (D109, task sizing).

D96's size rule is a heuristic and the recorded items do not support a fitted model (14
items on 2026-11-14; no static feature separated the stalled ones). What the platform can
do honestly is show the record: when the planner adds an item, it is told how earlier
planned items of the same shape (source files touched, whether a new module is created)
ended across the recorded run roots -- integrated after one implementation session, after
several, or stalled/blocked -- with their keys, so planner and plan reviewer decide on
evidence instead of on the rule alone. Records are read from the run roots' stores (read
only); nothing is learned implicitly.
"""

import json
from pathlib import Path

import apsw

from ..storage import readonly


def _shape(spec: dict, files: set) -> dict:
    from .codegraph import is_test_path

    scope = [p for p in spec.get("scope") or [] if p.endswith(".py") and not is_test_path(p)]
    return {"source_files": len(scope),
            "new_module": any(p not in files and not p.endswith("__init__.py") for p in scope)}


def _files(repo: Path, commit: str) -> set:
    import subprocess

    out = subprocess.run(["git", "--git-dir", str(repo), "ls-tree", "-r", "--name-only",
                          commit], capture_output=True, text=True)  # fmt: skip
    return set(out.stdout.split()) if out.returncode == 0 else set()


def collect(roots) -> list[dict]:
    """One record per planned item of the given run roots that reached an end state."""
    out = []
    for root in roots:
        root = Path(root)
        objectives, state = root / "objectives.db", root / "runtime" / "state.db"
        if not objectives.exists() or not state.exists():
            continue
        try:
            odb = readonly(objectives)  # D267: never sqlite3 beside the driver's apsw stores
            sdb = readonly(state)
            bases = {r[0]: r[1] for r in odb.execute("SELECT objective, base FROM acceptance")}
            items = [tuple(r) for r in odb.execute(
                "SELECT key, objective, spec, state, task_key FROM items")]
        except apsw.Error:
            continue
        trees = {}
        for key, objective, spec_text, _item_state, task_key in items:
            spec = json.loads(spec_text)
            if (spec.get("record") or {}).get("provenance") != "planned":
                continue
            base = bases.get(objective)
            if base is None:
                continue
            row = sdb.execute("SELECT id, state FROM tasks WHERE key=?",
                              (task_key or key,)).fetchone()  # fmt: skip
            if row is None:
                continue
            sessions = sdb.execute("SELECT count(*) FROM events WHERE task_id=? AND "
                                   "kind='claimed'", (row[0],)).fetchone()[0]  # fmt: skip
            if row[1] == "integrated":
                outcome = "one session" if sessions <= 1 else "several sessions"
            elif row[1] == "blocked":
                outcome = "stalled"
            else:
                continue
            if base not in trees:
                trees[base] = _files(root / "repo.git", base)
            out.append({"root": root.name, "item": key, "outcome": outcome,
                        "sessions": sessions, "shape": _shape(spec, trees[base])})
        odb.close()
        sdb.close()
    return out


def similar(item: dict, files: set, records: list) -> str:
    """A note on how earlier items of this item's shape ended ('' when there are none)."""
    shape = _shape(item, files)
    same = [r for r in records if r["shape"] == shape]
    if not same:
        return ""
    counts = {}
    for r in same:
        counts.setdefault(r["outcome"], []).append(r["item"])
    parts = [f"{len(keys)} {outcome} ({', '.join(sorted(keys)[:4])})"
             for outcome, keys in sorted(counts.items())]
    what = f"{shape['source_files']} source file(s)" + (
        " including a new module" if shape["new_module"] else "")
    return (f"history: earlier planned items touching {what} ended: " + "; ".join(parts)
            + " (recorded runs; one session is about 40 tool calls)")
