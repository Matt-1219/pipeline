"""Measurements of one objective run by the hierarchy (D224; directive section 23.9), from durable
records only (no model):

    python -m pipeline_agents.campaign.exercise ROOT OBJECTIVE

items (state, kind), the agents that implemented and reviewed them, their wall time and
concurrency (from the scheduler store's assignments), verification on hidden tests, peer and
upward messages about the objective (strategy.db), memory entries of the root and serves, and the
interventions recorded in the campaign's acts during the objective's lifetime.
"""

import json
import sqlite3
import sys
from pathlib import Path


def _ro(path: Path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _tables(con) -> set:
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def report(main: Path, root_name: str, objective: str) -> dict:
    main = Path(main)
    root = main / "runs" / root_name
    out = {"root": root_name, "objective": objective}
    obj = _ro(root / "objectives.db")
    try:
        o = obj.execute("SELECT * FROM objectives WHERE key=?", (objective,)).fetchone()
        if o is None:
            return {**out, "error": "no such objective"}
        out["state"], out["created"] = o["state"], o["created"]
        items = [dict(r) for r in obj.execute("SELECT key, kind, state, task_key, created, "
                                              "updated FROM items WHERE objective=?",
                                              (objective,))]  # fmt: skip
        ver = obj.execute("SELECT verified, created, commit_id FROM verifications WHERE "
                          "objective=? ORDER BY id DESC LIMIT 1", (objective,)).fetchone()
        out["verification"] = dict(ver) if ver else None
    finally:
        obj.close()
    out["items"] = items
    keys = [i["task_key"] or i["key"] for i in items]
    store = _ro(root / "runtime" / "state.db")
    try:
        marks = ",".join("?" * len(keys)) or "''"
        rows = [dict(r) for r in store.execute(
            f"SELECT a.kind, a.agent, a.model, a.tier, a.started, a.ended, a.outcome, t.key "
            f"FROM assignments a JOIN tasks t ON t.id=a.task_id WHERE t.key IN ({marks})",
            keys)]  # fmt: skip
    finally:
        store.close()
    out["units"] = len(rows)
    out["agents"] = sorted({r["agent"] for r in rows})
    out["implementers"] = sorted({r["agent"] for r in rows if r["kind"] == "implement"})
    spans = [(r["started"], r["ended"]) for r in rows if r["ended"]]
    if spans:
        t0, t1 = min(s for s, _ in spans), max(e for _, e in spans)
        out["wall_seconds"] = round(t1 - t0)
        events = sorted([(s, 1) for s, _ in spans] + [(e, -1) for _, e in spans])
        cur = peak = 0
        for _, d in events:
            cur += d
            peak = max(peak, cur)
        out["peak_concurrent_units"] = peak
        out["window"] = [t0, t1]
    strategy = main / "runs" / "strategy" / "strategy.db"
    if strategy.exists():
        s = _ro(strategy)
        try:
            if "peer_messages" in _tables(s):
                out["peer_messages"] = {f"{r['kind']}:{r['status']}": r["n"] for r in s.execute(
                    "SELECT kind, status, COUNT(*) AS n FROM peer_messages WHERE root=? AND "
                    "objective=? GROUP BY kind, status", (root_name, objective))}
            out["upward_messages"] = [dict(r) for r in s.execute(
                "SELECT id, kind, from_role, to_role, status, subject FROM messages WHERE "
                "root=? AND objective=? ORDER BY id", (root_name, objective))]
        finally:
            s.close()
    memory = main / "runs" / "memory" / "memory.db"
    if memory.exists():
        m = _ro(memory)
        try:
            out["memory_entries_root"] = m.execute(
                "SELECT COUNT(*) FROM entries WHERE root=?", (root_name,)).fetchone()[0]
            if out.get("window"):
                out["memory_serves_in_window"] = m.execute(
                    "SELECT COUNT(*) FROM serves WHERE time BETWEEN ? AND ?",
                    out["window"]).fetchone()[0]  # fmt: skip
        finally:
            m.close()
    campaign = main / "runs" / "campaign" / "campaign.db"
    if campaign.exists() and out.get("window"):
        c = _ro(campaign)
        try:
            out["interventions_in_window"] = [dict(r) for r in c.execute(
                "SELECT time, who, what FROM acts WHERE time BETWEEN ? AND ?", out["window"])]
        finally:
            c.close()
    return out


if __name__ == "__main__":
    print(json.dumps(report(Path.cwd(), sys.argv[1], sys.argv[2]), indent=1, default=str))
