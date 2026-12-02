"""Dependency-aware goal evaluation (D206, 2026-11-21).

Live 2026-11-20: of nine Flash packages, four were rejected at review, every one of them a package
whose prerequisites (``after``: sibling packages or goals of the same root) were not on main yet.
The goal review reads main; a specification that builds on code that does not exist cannot pass
it, so evaluating such a package spends 27B time to produce a certain rejection.

Here a proposal is evaluated only when every prerequisite it names is **verified** (its objective
in the root is done and verified against its acceptance tests). Until then it **waits**: nothing
is recorded for it in ``record.json``, it is listed in the run's ``waiting.json``, and the run is
not offered for evaluation (``autogen.pending``) until a prerequisite changes state. It ends
without a model call, as stage ``dependency``, when a prerequisite is unknown, has failed, or the
proposals form a cycle.
"""

import json
import re
from pathlib import Path

from ..durable import atomic_json

WAITING = "waiting.json"
TERMINAL_STAGES = ("screen", "review", "validation", "dependency")


def _objective_state(root: Path, key: str) -> str | None:
    db = Path(root) / "objectives.db"
    if not db.exists():
        return None
    from .objectives import Objectives
    from .parking import objective_verified

    obj = Objectives(db)
    try:
        row = obj.objective(key, missing_ok=True)
        if row is None:
            return None
        if objective_verified(obj, key):
            return "verified"
        return "failed" if row["state"] == "abandoned" else "waiting"
    finally:
        obj.close()


def prerequisite_state(root: Path, key: str, siblings: dict, record: dict,
                       reserved=()) -> str:
    """``verified`` | ``waiting`` | ``failed`` | ``unknown`` for prerequisite ``key`` of
    ``root``. ``siblings``: the proposals of the same run by key; ``record``: its record."""
    state = _objective_state(root, key)
    if state is not None:
        return state
    plans = Path(root) / "plans" / key
    if (plans / "queue-failed.json").exists() or (plans / "withdrawn.json").exists():
        return "failed"
    outcome = plans / "outcome.json"
    if outcome.exists():
        try:
            if not json.loads(outcome.read_text()).get("approved"):
                return "failed"
        except (OSError, ValueError):
            pass
        return "waiting"
    if (Path(root) / "goals" / f"{key}.json").exists() or key in reserved:
        return "waiting"
    reserve = Path(root).parent / "goalgen" / "reserve" / Path(root).name / f"{key}.json"
    if reserve.exists():
        return "waiting"  # validated, not admitted yet
    if key in siblings:
        entry = record.get(key)
        if entry is not None and entry.get("stage") in TERMINAL_STAGES:
            return "failed"
        return "waiting"
    return _elsewhere(root, key)


def _elsewhere(root: Path, key: str) -> str:
    """A prerequisite proposed in another goal-pipeline run (Flash may delegate a dependent in a
    later window than the package it builds on)."""
    base = Path(root).parent / "goalgen"
    found = "unknown"
    for path in sorted(base.glob("**/proposals.json")) if base.is_dir() else ():
        try:
            proposals = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not any(p.get("key") == key and p.get("root") == Path(root).name for p in proposals):
            continue
        record = path.parent / "record.json"
        try:
            entry = json.loads(record.read_text()).get(key) if record.exists() else None
        except (OSError, ValueError):
            entry = None
        if entry is None or entry.get("stage") not in TERMINAL_STAGES:
            return "waiting"  # being (or to be) evaluated; a later version may supersede
        found = "failed"
    return found


# "Module X exports ..." or "New module X" (window 6 wrote the latter) create X
_CREATES = re.compile(r"\b(?:Module `?([\w./-]+\.py)`? exports|[Nn]ew module `?([\w./-]+\.py)`?)")
_DOTTED = re.compile(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)")
_PATH = re.compile(r"(?<![\w/.])([A-Za-z_]\w*(?:/[A-Za-z_]\w*)+\.py)\b")


def _created(text: str) -> set:
    return {a or b for a, b in _CREATES.findall(text)}


def _named(text: str) -> set:
    """Module paths a description names: file paths, and the module prefixes of dotted names
    (``tinydb.contract.RecordContract`` names tinydb/contract.py; live 11-22)."""
    out = set(_PATH.findall(text))
    for dotted in _DOTTED.findall(text):
        parts = dotted.split(".")
        out |= {"/".join(parts[:n]) + ".py" for n in range(2, len(parts) + 1)}
    return out


def implied_after(proposal: dict, proposals: list[dict]) -> list[str]:
    """D234: siblings of the same root whose description creates a module ("Module X exports")
    that this proposal names without creating it (live 11-21: Flash delegated hash-chain-log,
    whose id function is canonical-digest's tinydb/canonical.py, with ``after`` empty). Package
    keys named in a description are not used: a prerequisite also names its consumer."""
    mine = str(proposal.get("description") or "")
    named = _named(mine) - _created(mine)
    out = []
    for other in proposals:
        if other is proposal or not other.get("key") or other.get("root") != proposal.get("root"):
            continue
        if other.get("key") == proposal.get("key"):
            continue
        if named & _created(str(other.get("description") or "")):
            out.append(str(other["key"]))
    return out


def implied_by_goals(proposal: dict, root: Path | None) -> list[str]:
    """D234 across runs (live 11-21, window 5: hash-chain-log-v2 names tinydb/canonical.py,
    which the already admitted goal canonical-digest creates): recorded goals of the root whose
    description creates a module this proposal names without creating it."""
    if root is None or not (Path(root) / "goals").is_dir():
        return []
    mine = str(proposal.get("description") or "")
    named = _named(mine) - _created(mine)
    if not named:
        return []
    out = []
    for path in sorted((Path(root) / "goals").glob("*.json")):
        if path.stem == proposal.get("key"):
            continue
        try:
            goal = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if named & _created(str(goal.get("description") or "")):
            out.append(path.stem)
    return out


def effective_after(proposal: dict, proposals: list[dict], root: Path | None = None) -> list[str]:
    """The proposal's own ``after`` plus the edges D234 implies (siblings of the run, and with
    ``root`` the root's recorded goals), in order, without repeats."""
    out = []
    for a in [*(proposal.get("after") or []), *implied_after(proposal, proposals),
              *implied_by_goals(proposal, root)]:
        if str(a) not in out:
            out.append(str(a))
    return out


def cycles(proposals: list[dict]) -> dict:
    """{key: "a -> b -> a"} for every proposal on an ``after`` cycle among the run's proposals."""
    after = {p["key"]: effective_after(p, proposals) for p in proposals if p.get("key")}
    out = {}
    for start in after:
        stack, seen = [(start, [start])], set()
        while stack:
            node, path = stack.pop()
            for nxt in after.get(node, ()):
                if nxt == start:
                    out[start] = " -> ".join([*path, start])
                    stack = []
                    break
                if nxt in after and nxt not in seen:
                    seen.add(nxt)
                    stack.append((nxt, [*path, nxt]))
    return out


def check(root: Path, proposal: dict, proposals: list[dict], record: dict,
          reserved=()) -> dict:
    """{"state": "ready"} | {"state": "waiting", "waiting": [...]} |
    {"state": "blocked", "problems": [...]} for one proposal."""
    after = effective_after(proposal, proposals, root)
    if not after:
        return {"state": "ready"}
    cycle = cycles(proposals).get(proposal.get("key"))
    if cycle:
        return {"state": "blocked", "problems": [f"dependency cycle: {cycle}"]}
    siblings = {p.get("key"): p for p in proposals}
    states = {a: prerequisite_state(root, a, siblings, record, reserved) for a in after}
    problems = [f"prerequisite {a} is {s}" + (" (no such goal, package or proposal of "
                f"{Path(root).name})" if s == "unknown" else "")
                for a, s in states.items() if s in ("unknown", "failed")]  # fmt: skip
    if problems:
        return {"state": "blocked", "problems": problems}
    waiting = [a for a, s in states.items() if s != "verified"]
    return {"state": "waiting", "waiting": waiting} if waiting else {"state": "ready"}


def write_waiting(folder: Path, waiting: dict):
    path = Path(folder) / WAITING
    if waiting:
        atomic_json(path, waiting)
    elif path.exists():
        path.unlink()


def run_ready(main: Path, folder: Path) -> bool:
    """False when every proposal of the run not yet recorded waits on prerequisites that are
    still unverified and not failed: evaluating it now would only wait again."""
    folder = Path(folder)
    path = folder / WAITING
    if not path.exists():
        return True
    try:
        waiting = json.loads(path.read_text())
        proposals = json.loads((folder / "proposals.json").read_text())
        record_path = folder / "record.json"
        record = json.loads(record_path.read_text()) if record_path.exists() else {}
    except (OSError, ValueError):
        return True  # unreadable: let the evaluation look (it rewrites the file)
    open_keys = [p.get("key") for p in proposals if p.get("key") not in record]
    if any(k not in waiting for k in open_keys):
        return True  # something new or unfinished to evaluate
    for p in proposals:
        if p.get("key") not in waiting:
            continue
        root = Path(main) / "runs" / str(p.get("root"))
        if check(root, p, proposals, record)["state"] != "waiting":
            return True
    return False
