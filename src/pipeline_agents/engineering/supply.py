"""Queue supply (D173): a bounded reserve of validated goals, admitted automatically when a
root's queue runs low.

On the night of 2026-11-17/18 every root's queue ran dry about every 1-2 hours and was refilled
by hand: goal admission (``driver goalgen admit``) was an operator command. Here the validated
goals wait in a reserve and the session admits them itself:

- **Reserve.** ``runs/goalgen/reserve/<root>/<key>.json``: goal records that passed the whole
  D167 pipeline (screen, fresh-context review, isolated evaluation author, deterministic
  validation). ``stock`` copies a staged goal there, screened again across every root and the
  reserve (no key twice, no near-identical title), at most MAX_RESERVE per root. Nothing else
  enters the reserve: the admission standard is the pipeline's, unchanged.
- **Provenance.** Every reserved goal carries one class, recorded and reported separately:
  ``human`` (written by the user), ``claude`` (seeded by Claude Code acting as operator),
  ``flash-operator`` (proposed by Flash in an operator-initiated window), ``automatic``
  (proposed by the platform without any operator act). The class is derived conservatively
  from the recorded proposer: nothing unrecognised is ever counted as autonomous.
- **Admission.** ``replenish`` admits, for each root whose queue (queued and waiting goals)
  is below the low watermark, the oldest reserved goal of that root: at most one per root per
  round, roots with the shallowest queue (then the longest since an admission) first, at most
  MAX_PER_HOUR in any hour over all roots (backpressure), and never into a root with
  MAX_QUEUED goals. The goal is screened again at admission against every root.
- **Durability.** The ledger ``runs/goalgen/admissions.jsonl`` (append-only, fsynced) records an
  ``intent`` before the goal file is written and ``done`` after. A crash in between is settled by
  ``recover``: a goal file with the intended content is recorded ``recovered`` (never written
  twice); a missing one leaves the reserve entry where it is, to be admitted again. The
  admitted reserve file moves to ``reserve/<root>/admitted/``.

Generation is not here: proposals come from the D167/D172 stages (operator-initiated Flash
windows, or the platform's own proposer when enabled) and reach the reserve only validated.
"""

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

from ..durable import atomic_json
from .goalgen import MAX_QUEUED, screen

# ordered by autonomy; "flash-strategic": proposed by Flash in a strategic window that the
# session's supervisor started under a recorded, expiring user authorization (2026-11-19)
PROVENANCE = ("human", "claude", "flash-operator", "automatic", "flash-strategic")
LOW_WATERMARK = 1  # admit when fewer goals than this are queued or waiting
MAX_RESERVE = 8  # reserved goals per root
MAX_PER_HOUR = 4  # admissions over all roots in any hour


def provenance(goal: dict) -> str:
    """The provenance class of a goal record (see the module docstring)."""
    generated = goal.get("generated")
    if not isinstance(generated, dict) or not generated:
        return "human"
    if generated.get("provenance") in PROVENANCE:
        return generated["provenance"]
    proposer = str(generated.get("proposer", "")).lower()
    if proposer.startswith("flash (strategic window, supervisor-initiated"):
        return "flash-strategic"
    if proposer.startswith("flash") and "operator" in proposer:
        return "flash-operator"
    return "claude"  # an operator seed, or anything unrecognised: never counted as autonomous


def reserve_dir(main: Path) -> Path:
    return Path(main) / "runs" / "goalgen" / "reserve"


def ledger_path(main: Path) -> Path:
    return Path(main) / "runs" / "goalgen" / "admissions.jsonl"


def _sha(goal: dict) -> str:
    return hashlib.sha256(json.dumps(goal, sort_keys=True).encode()).hexdigest()


def _append(main: Path, entry: dict):
    path = ledger_path(main)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps({"time": round(time.time(), 1), **entry}) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def ledger(main: Path) -> list[dict]:
    path = ledger_path(main)
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # a torn last line after a crash
    return out


def reserved(main: Path, root_name: str | None = None) -> list[tuple[Path, dict]]:
    """Reserved goals (path, record), oldest stocked first."""
    base = reserve_dir(main)
    dirs = [base / root_name] if root_name else sorted(p for p in base.glob("*") if p.is_dir())
    out = []
    for d in dirs:
        for path in d.glob("*.json"):
            try:
                goal = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            out.append((path, goal))
    return sorted(out, key=lambda pg: (float((pg[1].get("generated") or {}).get("stocked", 0)),
                                       pg[0].name))


def _all_reserved_titles(main: Path) -> list[dict]:
    return [{"root": p.parent.name, "key": g.get("key", p.stem), "title": g.get("title", "")}
            for p, g in reserved(main)]


def stock(main: Path, goal: dict, root: Path, roots, provenance_class=None) -> Path:
    """Put a validated goal record into the reserve of ``root`` (screened across every root and
    the reserve; bounded). ``provenance_class`` overrides the derived class only downwards in
    autonomy (an operator may label a Flash proposal ``claude``, never the reverse)."""
    root = Path(root)
    if not goal.get("acceptance"):
        raise ValueError("only a validated goal (with its acceptance tests) can be reserved")
    derived = provenance(goal)
    chosen = provenance_class or derived
    if chosen not in PROVENANCE:
        raise ValueError(f"provenance must be one of {PROVENANCE}")
    if PROVENANCE.index(chosen) > PROVENANCE.index(derived):
        raise PermissionError(f"a {derived} goal cannot be recorded as {chosen}")
    folder = reserve_dir(main) / root.name
    if len(list(folder.glob("*.json"))) >= MAX_RESERVE:
        raise PermissionError(f"the reserve of {root.name} is full ({MAX_RESERVE})")
    recorded = _all_reserved_titles(main)
    from .goalgen import recorded_goals

    recorded += recorded_goals(roots)
    problems = screen(goal | {"root": root.name}, list({Path(r) for r in roots} | {root}),
                      recorded)  # fmt: skip
    if problems:
        raise ValueError("; ".join(problems))
    record = dict(goal)
    record["generated"] = {**(goal.get("generated") or {}), "provenance": chosen,
                           "stocked": time.time()}  # fmt: skip
    target = folder / f"{goal['key']}.json"
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(target, record)
    return target


def depth(root: Path) -> int:
    """Goals of a root that are queued or waiting (not yet planned)."""
    from .parking import queue_view

    return sum(1 for v in queue_view(Path(root)) if v["state"] in ("queued", "waiting"))


def recover(main: Path) -> list[dict]:
    """Settle intents without an outcome (a crash between the ledger and the goal file)."""
    entries = ledger(main)
    settled = {e["id"] for e in entries if e.get("event") in ("done", "recovered", "abandoned")}
    out = []
    for e in entries:
        if e.get("event") != "intent" or e["id"] in settled:
            continue
        target = Path(e["target"])
        if target.exists():
            try:
                same = _sha(json.loads(target.read_text())) == e["sha256"]
            except (OSError, ValueError):
                same = False
            event = "recovered" if same else "abandoned"
        else:
            event = "abandoned"  # nothing was written: the reserve entry stays and is retried
        entry = {"event": event, "id": e["id"], "key": e["key"], "root": e["root"]}
        _append(main, entry)
        if event == "recovered":
            _retire(main, e["root"], e["key"])
        out.append(entry)
    return out


def _retire(main: Path, root_name: str, key: str):
    src = reserve_dir(main) / root_name / f"{key}.json"
    if src.exists():
        dst = src.parent / "admitted" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)


def replenish(main: Path, roots, low=LOW_WATERMARK, max_per_hour=MAX_PER_HOUR, now=None,
              depth_of=depth) -> list[dict]:  # fmt: skip
    """One admission round (see the module docstring). Returns the admissions made."""
    main, roots = Path(main), [Path(r) for r in roots]
    now = time.time() if now is None else now
    recover(main)
    entries = ledger(main)
    done = [e for e in entries if e.get("event") in ("done", "recovered")]
    recent = [e for e in entries if e.get("event") == "done" and now - e["time"] < 3600]
    budget = max(0, max_per_hour - len(recent))
    last = {}
    for e in done:
        last[e["root"]] = max(last.get(e["root"], 0), e["time"])
    depths = {r: depth_of(r) for r in roots}
    order = sorted((r for r in roots if depths[r] < min(low, MAX_QUEUED)),
                   key=lambda r: (depths[r], last.get(r.name, 0), r.name))
    from .goalgen import recorded_goals

    admitted = []
    for root in order:
        if budget <= 0:
            break
        for path, goal in reserved(main, root.name):
            target = root / "goals" / f"{goal['key']}.json"
            if target.exists():
                problems = [f"{root.name} already has a goal {goal['key']}"]
            else:
                others = [g for g in _all_reserved_titles(main) if g["key"] != goal["key"]]
                problems = screen(goal | {"root": root.name}, roots,
                                  recorded_goals(roots) + others)  # fmt: skip
            if problems:
                # it can never be admitted as it is: set aside with the reason, not retried
                rejected = path.parent / "refused" / path.name
                rejected.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, rejected)
                atomic_json(rejected.with_suffix(".reason.json"), {"problems": problems,
                                                                   "time": now})
                _append(main, {"event": "refused", "key": goal["key"], "root": root.name,
                               "problems": problems[:3]})
                continue
            admission = {"id": uuid.uuid4().hex[:12], "key": goal["key"], "root": root.name,
                         "target": str(target), "sha256": _sha(goal),
                         "provenance": provenance(goal)}  # fmt: skip
            _append(main, {"event": "intent", **admission})
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(target, goal)
            _append(main, {"event": "done", **{k: admission[k] for k in (
                "id", "key", "root", "provenance")}, "depth_before": depths[root]})
            _retire(main, root.name, goal["key"])
            admitted.append(admission)
            budget -= 1
            break
    return admitted


def report(main: Path, roots=()) -> dict:
    """Reserve and admissions by root and provenance (for the operator and the summary)."""
    out = {"reserve": {}, "admitted": {}}
    for path, goal in reserved(main):
        out["reserve"].setdefault(path.parent.name, []).append(
            {"key": goal.get("key"), "provenance": provenance(goal)})
    for e in ledger(main):
        if e.get("event") in ("done", "recovered"):
            key = f"{e['root']}:{e.get('provenance', '?')}"
            out["admitted"][key] = out["admitted"].get(key, 0) + 1
    if roots:
        out["depth"] = {Path(r).name: depth(Path(r)) for r in roots}
    return out
