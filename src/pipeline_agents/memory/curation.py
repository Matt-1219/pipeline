"""D221: agent memory curated from durable records (never transcripts): a review that rejected a
worker's submission becomes a ``pitfall`` in that agent's memory (scope ``agent:<name>``), with
the event as provenance. Idempotent (an event is curated once: duplicates merge by text)."""

import json
from pathlib import Path

from .store import MemoryStore

MIN_FEEDBACK = 40


def rejections(state_db: Path, since_seq: int = 0) -> list[dict]:
    """Rejected worker submissions: (event seq, task key, agent, feedback)."""
    from ..storage import readonly

    con = readonly(state_db)  # D267: the driver holds this store through apsw
    try:
        rows = con.execute(
            "SELECT e.seq, e.time, e.data, t.key, "
            " (SELECT a.agent FROM assignments a WHERE a.task_id = e.task_id AND "
            "  a.kind = 'implement' AND a.started <= e.time ORDER BY a.started DESC LIMIT 1) "
            "  AS agent "
            "FROM events e JOIN tasks t ON t.id = e.task_id "
            "WHERE e.kind = 'rejected' AND e.seq > ? ORDER BY e.seq", (since_seq,)).fetchall()
    finally:
        con.close()
    out = []
    for r in rows:
        try:
            data = json.loads(r["data"])
        except ValueError:
            continue
        feedback = data.get("feedback")
        if isinstance(feedback, list):
            feedback = " | ".join(map(str, feedback))
        if str(feedback or "").startswith("Implementation failure"):
            continue  # a timeout or a crash: no lesson about the code
        if r["agent"] and str(r["agent"]).startswith("worker") and feedback and len(
                str(feedback)) >= MIN_FEEDBACK:  # fmt: skip
            out.append({"seq": r["seq"], "task": r["key"], "agent": r["agent"],
                        "feedback": str(feedback)})
    return out


def curate_pitfalls(root: Path, memory: Path) -> int:
    """Curate the root's new rejections into agent memory; returns how many were added."""
    root, memory = Path(root), Path(memory)
    state = root / "runtime" / "state.db"
    if not state.exists():
        return 0
    mark = root / "runtime" / "memory-curated.json"
    try:
        since = int(json.loads(mark.read_text()).get("seq", 0))
    except (OSError, ValueError):
        since = 0
    found = rejections(state, since)
    store = MemoryStore(memory)
    added = 0
    try:
        for r in found:
            out = store.add(scope=f"agent:{r['agent']}", kind="pitfall",
                            subject=f"{root.name}/{r['task']}: review rejection",
                            text=r["feedback"][:1500], author="platform (curation)",
                            root=root.name, provenance={"event_seq": r["seq"],
                                                        "task": r["task"]})  # fmt: skip
            added += 0 if out["duplicate"] else 1
    finally:
        store.close()
    if found:
        tmp = mark.with_suffix(".tmp")
        tmp.write_text(json.dumps({"seq": found[-1]["seq"]}))
        tmp.replace(mark)
    return added
