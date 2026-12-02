"""Automatic goal generation (D177): the platform proposes, evaluates and reserves its own goals
inside an operator-started session, with no operator act per goal.

The D167 pipeline had one operator act per goal (writing or seeding the proposal, running
each stage, admitting it). Scheduler-initiated Flash stays disabled (ADR-014:
``models.STRATEGIC_INITIATORS``), so the automatic proposer is a 27B manager in a fresh session
with the same tools as Flash (``proposer``: repository API and source, and, for a root whose
configuration says ``"research": true``, the research library with verified citations).
Everything after the proposal is the unchanged D167 pipeline: deterministic screen,
fresh-context 27B review with the named source (D171/D174), isolated evaluation author,
deterministic validation, then the reserve (D173) with provenance ``automatic``; the session
admits from the reserve when a queue runs low.

One generation round (``driver goalgen auto ROOT...``): the root whose supply is lowest
(reserved plus queued goals; ties by name) gets one proposal session of at most
PROPOSALS goals; every proposal is evaluated; validated ones are reserved. A round is
resumable (the evaluation's ``record.json``) and leaves its whole trail under
``runs/goalgen/<run>/`` like every other generation run.
"""

import json
import time
from pathlib import Path

from ..durable import atomic_json
from . import goalgen, proposer, supply

PROPOSALS = 2
RESERVE_LOW = 1  # a root with fewer reserved plus queued goals than this is due
PROPOSER = "qwen3.8:27b (platform, automatic; operator-started session)"
# The 27B's slot is 48K tokens: room for the tool results of a reading session.
AUTO_LIMITS = proposer.Limits(max_steps=24, max_seconds=2400.0, max_tokens=6144,
                              call_timeout=1200.0, context_tokens=30000, keep_recent=4,
                              observation_chars=6000, max_silent=2,
                              final_tool="submit_proposals")  # fmt: skip


def research_root(root: Path) -> bool:
    from .driver import config

    return bool(config(Path(root)).get("research"))


def supply_of(main: Path, root: Path, depth_of=None) -> int:
    return len(supply.reserved(main, Path(root).name)) + (depth_of or supply.depth)(root)


def due(main: Path, roots, low=RESERVE_LOW, depth_of=None) -> list[Path]:
    """Roots whose supply is below ``low``, lowest first."""
    counts = {Path(r): supply_of(main, r, depth_of) for r in roots}
    return sorted((r for r, n in counts.items() if n < low), key=lambda r: (counts[r], r.name))


PENDING, DONE = "evaluate.pending", "evaluate.done"


def pending(main: Path) -> list[Path]:
    """Proposal runs waiting for evaluation (an operator-initiated Flash window flags its runs
    with PENDING), oldest first; a run being evaluated holds ``evaluate.lock``."""
    from . import evaldeps

    base = Path(main) / "runs" / "goalgen"
    runs = [p.parent for p in base.glob(f"**/{PENDING}")
            if not (p.parent / DONE).exists() and (p.parent / "proposals.json").exists()
            and evaldeps.run_ready(main, p.parent)]  # D206: not while all of it waits
    return sorted(runs, key=lambda r: ((r / PENDING).stat().st_mtime, str(r)))


def evaluate_pending(main: Path, roots, client, complete, folder: Path) -> dict:
    """Evaluate a flagged proposal run (the unchanged D167 stages) and reserve what validates,
    with the provenance its proposer gives it (``flash-operator`` for Flash's)."""
    import fcntl

    main, roots, folder = Path(main), [Path(r) for r in roots], Path(folder)
    with (folder / "evaluate.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"state": "busy", "run": str(folder)}
        names = {r.name: r for r in roots}
        owners = {p.get("key"): p.get("root")
                  for p in json.loads((folder / "proposals.json").read_text())}

        def reserve(key, proposal):
            root = names.get(owners.get(key))
            if root is None:
                raise ValueError("its root is not in this session")
            goal = json.loads((folder / "admitted" / f"{key}.json").read_text())
            return supply.stock(main, goal, root, roots)

        result = {"run": str(folder.relative_to(main / "runs" / "goalgen")),
                  "evaluation": goalgen.stage_evaluate(
                      folder, roots, complete, client,
                      also_recorded=supply._all_reserved_titles(main), on_staged=reserve)}
        result["reserved"] = [e["reserved"] for e in result["evaluation"].values()
                              if e.get("reserved")]
        from . import evaldeps

        waiting = folder / evaldeps.WAITING
        if waiting.exists():  # D206: proposals wait on prerequisites: evaluated again later
            result["waiting"] = json.loads(waiting.read_text())
            atomic_json(folder / "evaluate.partial.json", result)
            return result
        atomic_json(folder / DONE, result)
        return result


def round_(main: Path, roots, client, complete, desk_factory, target=None, now=None,
           provenance=None) -> dict:
    """One automatic generation round. ``client`` drives the proposer and the evaluation
    author, ``complete`` (messages -> text) is the reviewer; ``desk_factory(session)`` returns
    a ``proposer.ResearchDesk``."""
    main, roots = Path(main), [Path(r) for r in roots]
    targets = [Path(target)] if target else due(main, roots)
    if not targets:
        return {"state": "not_due"}
    root = targets[0]
    stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(now))
    folder = goalgen.run_dir(main, f"{stamp}-auto-{root.name}")
    research = research_root(root)
    desk = desk_factory(f"propose-{folder.name}")
    outcome, proposals, log = proposer.run_session(folder / "session", [root], client, desk,
                                                   PROPOSALS, [root.name], research,
                                                   AUTO_LIMITS)  # fmt: skip
    recorded = goalgen.recorded_goals(roots)
    for p in proposals:
        p["proposer"] = PROPOSER + (", research tools" if research else ", repository tools")
        # an operator-started round is not autonomous: the operator lowers the class
        p["provenance"] = provenance or "automatic"
        if provenance:
            p["proposer"] += f"; round started by the operator ({provenance})"
        p["screen"] = goalgen.screen(p, roots, recorded)
    atomic_json(folder / "proposals.json", proposals)
    atomic_json(folder / "desk-log.json", log)
    result = {"run": folder.name, "root": root.name, "research": research,
              "proposal_session": outcome.as_record(), "proposals": len(proposals)}
    if proposals:
        def reserve(key, proposal):
            goal = json.loads((folder / "admitted" / f"{key}.json").read_text())
            return supply.stock(main, goal, root, roots)

        result["evaluation"] = goalgen.stage_evaluate(
            folder, roots, complete, client, also_recorded=supply._all_reserved_titles(main),
            on_staged=reserve)
        result["reserved"] = [e["reserved"] for e in result["evaluation"].values()
                              if e.get("reserved")]
    atomic_json(folder / "auto-round.json", result)
    return result
