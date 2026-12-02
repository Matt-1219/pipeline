"""Park-and-continue (D163): a goal that exhausts its automatic recovery stops holding the
queue.

An objective's automatic recovery is bounded: attempts per task, replans per objective
(MAX_REPLANS), and operator grants (MAX_REPLAN_GRANTS). Before D163, an objective whose
recovery was spent stayed ``active`` forever: every driver pass asked for a replan and got
"replan limit reached", ``driver status`` showed it like live work, and nothing told the
operator that it waited for them. Now:

- the driver **parks** it (``Objectives.park``: state ``parked``, one open parking with the
  reason and an evidence index, a snapshot file ``plans/<key>/parked-<n>.json``), in one
  transaction, idempotently; items, tasks, plans, drafts, transcripts and verifications are
  kept as they are, and no other objective's items or acceptance tests are touched;
- the queue continues with the next eligible goal (a goal may name the goals it builds on
  with ``"after": [...]``: it waits while one of them is not verified, and the other goals
  go ahead);
- an operator **resumes** it (``driver resume ROOT KEY --reason R [--instructions T]``):
  one more replan, counted against the same bounded grants as ``driver grant-replan``, with
  optional instructions recorded as an operator specification (D134: they reach planners,
  implementers, reviewers and plan reviews). Nothing is reset.

``queue_view`` is the operator's view of a root's goals: queued, waiting, planning, running,
replanning, parked, verified, done, failed (planning), abandoned.
"""

import json
import time
from pathlib import Path

from ..durable import atomic_json

PARK_TEXT = "objective parked (D163)"


def _driver():
    from . import driver

    return driver


def goal_after(root: Path, key) -> list[str]:
    """The goals a recorded goal says it builds on (``"after"`` in ``goals/<key>.json``)."""
    try:
        data = json.loads((root / "goals" / f"{key}.json").read_text())
    except (OSError, ValueError):
        return []
    after = data.get("after") or []
    return [str(a) for a in (after if isinstance(after, list) else [after])]


def objective_verified(obj, key) -> bool:
    row = obj.objective(key, missing_ok=True)
    if row is None or row["state"] != "done":
        return False
    last = obj.verification(key)
    return obj.acceptance(key) is None or bool(last and last["verified"])


def waiting_on(root: Path, obj, key) -> list[str]:
    """``after`` goals of ``key`` that are not verified yet (empty: free to plan)."""
    return [a for a in goal_after(root, key) if not objective_verified(obj, a)]


def evidence(root: Path, obj, key, why) -> dict:
    """The evidence index of a parked objective: everything an operator (or a later replan)
    needs is already on disk; this says where, with the budgets that ran out."""
    from ..storage import Store
    from .driver import git, replan_grants

    out = {"why": why, "time": time.time(), "items": [], "tasks": {}, "plans": [],
           "drafts": [], "sessions": 0, "verification": None}  # fmt: skip
    try:
        out["head"] = git(root / "repo.git", "rev-parse", "refs/heads/main")
    except RuntimeError:
        out["head"] = None
    items = obj.items(key)
    for item in items:
        out["items"].append({"key": item["key"], "state": item["state"], "kind": item["kind"],
                             "task": item["task_key"]})  # fmt: skip
    plans = root / "plans" / key
    if plans.is_dir():
        out["plans"] = sorted(str(p.relative_to(root)) for p in plans.iterdir()
                              if not p.name.startswith("parked-"))  # fmt: skip
    out["replans"] = {"folders": len(list(plans.glob("replan-*"))) if plans.is_dir() else 0,
                      "grants": replan_grants(obj, key)}  # fmt: skip
    last = obj.verification(key)
    if last is not None:
        out["verification"] = {"commit": last["commit_id"], "verified": bool(last["verified"]),
                               "time": last["created"]}  # fmt: skip
    db = root / "runtime" / "state.db"
    tasks = [i["task_key"] for i in items if i["task_key"]]
    if db.exists() and tasks:
        store = Store(db)
        try:
            for task in store.tasks():
                if task["key"] not in tasks:
                    continue
                budget = store.budget(task)
                feedback = json.loads(task["feedback"] or "[]")
                out["tasks"][task["key"]] = {
                    "state": task["state"], "charged_attempts": budget["charged_attempts"],
                    "max_attempts": budget["max_attempts"],
                    "interruptions": budget["infrastructure_interruptions"],
                    "exhausted": budget["exhausted"],
                    "candidate": task["candidate_commit"],
                    "last_feedback": (str(feedback[-1])[:600] if feedback else "")}
                out["drafts"] += sorted(str(p.relative_to(root)) for p in
                                        (root / "runtime").glob(f"draft-{task['id']}-*.json"))
                out["drafts"] += sorted(str(p.relative_to(root)) for p in
                                        (root / "inference").glob(f"*draft-{task['id']}.json"))
                out["sessions"] += len(list((root / "inference").glob(
                    f"*-{task['id'][:8]}-*")))  # fmt: skip
        finally:
            store.close()
    return out


def park(root: Path, key, why) -> dict:
    """Park ``key`` (idempotent): the evidence snapshot is written first (a crash in between
    leaves a snapshot and an active objective, parked again by the next pass), then the
    state changes in one transaction."""
    drv = _driver()
    obj = drv.objectives(root)
    try:
        row = obj.objective(key)
        if row["state"] == "parked":
            return dict(obj.parking(key))
        found = evidence(root, obj, key, why)
        n = len(obj.parkings(key)) + 1
        snapshot = root / "plans" / key / f"parked-{n}.json"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(snapshot, found)
        reason = (f"{why}; automatic recovery is spent; the queue continues without it. "
                  f"Evidence: {snapshot.relative_to(root)}")
        parking = obj.park(key, reason, {"snapshot": str(snapshot.relative_to(root)),
                                         "why": why})  # fmt: skip
        return dict(parking)
    finally:
        obj.close()


def resume(root: Path, key, reason, instructions="", by="operator") -> dict:
    """An operator resumes a parked objective: one more replan from the bounded grants, its
    reason recorded as the grant decision, ``instructions`` (optional) as an operator
    specification. Refused when the grants are spent (nothing unlimited) or the text cites a
    count over hidden tests (D145)."""
    drv = _driver()
    if len(str(reason).strip()) < 40:
        raise ValueError("resuming needs a reason (at least a sentence)")
    for text in (reason, instructions):
        problem = drv.holdout_count_problem(root, text or "")
        if problem:
            raise ValueError(problem)
    obj = drv.objectives(root)
    try:
        state = obj.objective(key)["state"]
        if state != "parked":
            raise PermissionError(f"objective {key} is {state}, not parked")
        grants = drv.replan_grants(obj, key)
        if grants >= drv.MAX_REPLAN_GRANTS:
            raise PermissionError(f"objective {key} already has {drv.MAX_REPLAN_GRANTS} "
                                  "replan grants; abandon it or record a new goal")  # fmt: skip
        obj.unpark(key, by, reason, decision=(f"{drv.GRANT_PREFIX} (grant {grants + 1}; "
                                              "resumed from parking)", reason))  # fmt: skip
        if str(instructions).strip():
            obj.decide(key, f"{obj.SPEC_PREFIX} (operator, on resuming): "
                       f"{str(instructions).strip()[:1500]}", reason)  # fmt: skip
        # D247 (live 11-22: hash-chain-log-v2 resumed with every item integrated stayed active
        # on an idle driver): an objective with nothing left to do is settled at once
        state = "done" if obj.close_if_settled(key) else "active"
        return {"objective": key, "state": state, "grants": grants + 1}
    finally:
        obj.close()


def abandon(root: Path, key, reason, by="operator") -> dict:
    """D199: an operator abandons a parked objective (the alternative to a resume the parking
    names). Refused without a reason, for an objective that is not parked, or when the reason
    cites a count over hidden tests (D145)."""
    drv = _driver()
    if len(str(reason).strip()) < 40:
        raise ValueError("abandoning needs a reason (at least a sentence)")
    problem = drv.holdout_count_problem(root, reason)
    if problem:
        raise ValueError(problem)
    obj = drv.objectives(root)
    try:
        obj.abandon_parked(key, by, reason)
        return {"objective": key, "state": "abandoned"}
    finally:
        obj.close()


def withdraw(root: Path, key, reason, by="operator") -> dict:
    """A17: an operator takes a goal that is only queued (no objective, no plan outcome, not
    being planned) out of the queue. The goal record is kept; ``plans/<key>/withdrawn.json``
    records who, when and why. Refused without a reason, for a planned or planning goal (use
    ``abandon`` on a parked objective), or when the reason cites a count over hidden tests."""
    drv = _driver()
    if len(str(reason).strip()) < 40:
        raise ValueError("withdrawing needs a reason (at least a sentence)")
    problem = drv.holdout_count_problem(root, reason)
    if problem:
        raise ValueError(problem)
    root = Path(root)
    if not (root / "goals" / f"{key}.json").exists():
        raise KeyError(f"no recorded goal {key!r}")
    plans = root / "plans" / key
    if (plans / "outcome.json").exists() or (plans / "queue-failed.json").exists():
        raise ValueError(f"goal {key!r} has been planned or has failed: not queued")
    obj = drv.objectives(root)
    try:
        if obj.objective(key, missing_ok=True) is not None:
            raise ValueError(f"goal {key!r} is an objective: abandon it when parked")
    finally:
        obj.close()
    if _locked(root, key):
        raise ValueError(f"goal {key!r} is being planned")
    record = {"key": key, "by": by, "reason": str(reason).strip(), "time": time.time()}
    plans.mkdir(parents=True, exist_ok=True)
    atomic_json(plans / "withdrawn.json", record)
    return {"goal": key, "state": "withdrawn"}


def propose_clarification(root: Path, key, text, basis, by="operator agent") -> Path:
    """D176: record a proposed rewording of a goal for the operator to decide on. Never applied
    here: the goal, its tests and its state are unchanged; only ``driver resume ... --instructions``
    by an operator acts on it. ``basis`` must say where the proposal comes from (a proposal
    derived from a hidden test's outcome is exactly what D164 keeps away from the platform)."""
    folder = Path(root) / "plans" / key
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob("clarification-*.json"))) + 1
    path = folder / f"clarification-{n}.json"
    atomic_json(path, {"key": key, "proposed": str(text), "basis": str(basis), "by": by,
                       "time": time.time(), "status": "proposed for operator review; not applied",
                       "apply": f"driver resume {Path(root).name} {key} --reason R "
                                f"--instructions T (an operator decision)"})  # fmt: skip
    return path


def _review_note(plans: Path) -> str:
    """D179: an advisory goal review's rejection, for the operator ('' otherwise)."""
    try:
        found = json.loads((plans / "goal-review.json").read_text())
    except (OSError, ValueError):
        return ""
    if found.get("verdict") != "reject":
        return ""
    return (f" | goal review (advisory): reject, {len(found.get('reasons') or [])} finding(s), "
            f"plans/{plans.name}/goal-review.json")


def clarifications(root: Path, key) -> list[Path]:
    return sorted((Path(root) / "plans" / key).glob("clarification-*.json"))


def queue_view(root: Path) -> list[dict]:
    """Every goal and objective of a root with its queue state, in queue order (recorded
    goals oldest first, then objectives without a goal file)."""
    drv = _driver()
    gdir = root / "goals"
    keys = [p.stem for p in sorted(gdir.glob("*.json"), key=lambda p: (p.stat().st_mtime,
                                                                       p.name))] if (
        gdir.is_dir()) else []  # fmt: skip
    paused = drv.config(root).get("auto_plan", True) is False
    out = []
    obj = drv.objectives(root) if (root / "objectives.db").exists() else None
    try:
        if obj is not None:
            keys += [r["key"] for r in obj.db.execute("SELECT key FROM objectives ORDER BY "
                                                      "created") if r["key"] not in keys]
        for key in keys:
            row = obj.objective(key, missing_ok=True) if obj is not None else None
            plans = root / "plans" / key
            entry = {"key": key, "state": None, "detail": ""}
            if row is None:
                outcome = plans / "outcome.json"
                failed = plans / "queue-failed.json"
                waits = waiting_on(root, obj, key) if obj is not None else goal_after(root, key)
                withdrawn = plans / "withdrawn.json"
                if withdrawn.exists():
                    entry.update(state="withdrawn", detail=json.loads(withdrawn.read_text()).get(
                        "reason", "")[:200])  # fmt: skip
                elif failed.exists():
                    entry.update(state="failed", detail=json.loads(failed.read_text()).get(
                        "error", "")[:200])  # fmt: skip
                elif outcome.exists():
                    o = json.loads(outcome.read_text())
                    entry.update(state="failed" if not o.get("approved") else "planning",
                                 detail=str(o.get("reason") or "plan not approved")[:200])
                elif _locked(root, key):
                    entry.update(state="planning")
                elif waits:
                    entry.update(state="waiting", detail="after " + ", ".join(waits))
                else:
                    entry.update(state="queued", detail="queue paused" if paused else "")
                entry["detail"] = (entry["detail"] + _review_note(plans)).strip(" |")
            elif row["state"] == "parked":
                parking = obj.parking(key)
                entry.update(state="parked", detail=(parking["reason"] if parking else "")[:300])
                if clarifications(root, key):
                    entry["detail"] += (f" | clarification proposed for the operator: "
                                        f"{clarifications(root, key)[-1].name}")
                entry["detail"] += _review_note(plans)
            elif row["state"] == "done":
                last = obj.verification(key)
                verified = obj.acceptance(key) is None or bool(last and last["verified"])
                entry.update(state="verified" if verified else "done",
                             detail="" if verified else "verification pending")
            elif row["state"] == "abandoned":
                entry.update(state="abandoned")
            else:
                entry.update(state="replanning" if _locked(root, key) else "running")
            out.append(entry)
    finally:
        if obj is not None:
            obj.close()
    return out


def _locked(root: Path, key) -> bool:
    drv = _driver()
    try:
        drv._planning_lock(root, key).close()
    except drv.PlanningBusy:
        return True
    return False


def render_queue(root: Path) -> str:
    rows = queue_view(root)
    if not rows:
        return f"QUEUE {root.name}: empty"
    counts = {}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    lines = [f"QUEUE {root.name}: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))]
    for r in rows:
        lines.append(f"  {r['key']} [{r['state']}]" + (f": {r['detail']}" if r["detail"] else ""))
    return "\n".join(lines)
