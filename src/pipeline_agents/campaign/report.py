"""The campaign's facts for the final report (D225; directive section 21), from records only:

    python -m pipeline_agents.campaign.report [--since EPOCH] [--out PATH]

Git (commits since the baseline), verified objectives with provenance, campaign acts and
incidents, daily memory minima from the monitor, benchmark summaries, communication counts,
the sealed verification and holdout results when scored. Interpretation (sections A, B, G, I of
the directive) is written by Claude around these facts; nothing here is a model's claim.
"""

import glob
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

BASELINE = "48e6ccf"
CAMPAIGN_START = time.mktime(time.strptime("2026-11-20 23:45", "%Y-%m-%d %H:%M"))


def _ro(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def git_facts(main: Path) -> dict:
    log = subprocess.run(["git", "-C", str(main), "log", "--oneline", f"{BASELINE}..main"],
                         capture_output=True, text=True).stdout.splitlines()  # fmt: skip
    head = subprocess.run(["git", "-C", str(main), "rev-parse", "--short", "main"],
                          capture_output=True, text=True).stdout.strip()  # fmt: skip
    return {"baseline": BASELINE, "head": head, "commits": len(log), "subjects": log[:200]}


def _provenance(goal: Path) -> str | None:
    """A goal's provenance. A goal that cannot be read, or whose ``generated`` is not a dict
    (live 11-29: an operator exercise goal recorded it as a string), does not stop the report."""
    try:
        g = json.loads(goal.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(g, dict):
        return None
    gen = g.get("generated")
    return (gen.get("provenance") if isinstance(gen, dict) else None) or g.get("provenance")


def verified_objectives(main: Path, since: float) -> list[dict]:
    out = []
    for db in sorted(glob.glob(str(Path(main) / "runs" / "eng-*" / "objectives.db"))):
        root = Path(db).parent
        con = _ro(db)
        try:
            for r in con.execute("SELECT objective, MAX(created) AS t, verified, commit_id FROM "
                                 "verifications WHERE created >= ? GROUP BY objective",
                                 (since,)):  # fmt: skip
                if not r["verified"]:
                    continue
                goal = root / "goals" / f"{r['objective']}.json"
                prov = _provenance(goal) if goal.exists() else None
                out.append({"root": root.name, "objective": r["objective"],
                            "verified_at": time.strftime("%m-%d %H:%M", time.localtime(r["t"])),
                            "commit": (r["commit_id"] or "")[:10], "provenance": prov})
        finally:
            con.close()
    return sorted(out, key=lambda x: x["verified_at"])


def campaign_facts(main: Path, since: float) -> dict:
    con = _ro(Path(main) / "runs" / "campaign" / "campaign.db")
    try:
        acts = [dict(r) for r in con.execute("SELECT time, who, what FROM acts WHERE time >= ?",
                                             (since,))]  # fmt: skip
        incidents = [dict(r) for r in con.execute(
            "SELECT time, kind FROM incidents WHERE time >= ?", (since,))]
        segments = [dict(r) for r in con.execute("SELECT id, started, ended, reason, commit_id "
                                                 "FROM segments")]  # fmt: skip
    finally:
        con.close()
    by = {}
    for a in acts:
        by[a["what"]] = by.get(a["what"], 0) + 1
    return {"acts": len(acts), "acts_by_kind": by, "incidents": incidents,
            "segments": segments}


def memory_minima(main: Path) -> dict:
    out = {}
    for f in sorted(glob.glob(str(Path(main) / "runs" / "monitor" / "samples-2026112*.jsonl"))):
        day = Path(f).stem.split("-")[-1]
        pool, other, swap = [], [], []
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("avail_mib"):
                # the acceptance criterion (>= 35 GiB) is about pool operation; Flash windows and
                # maintenance (pool down) are reported apart
                (pool if (r.get("pool") or {}).get("alive") else other).append(r["avail_mib"])
            if r.get("swap_used_mib") is not None:
                swap.append(r["swap_used_mib"])
        if pool or other:
            out[day] = {"min_available_pool_gib": round(min(pool) / 1024, 1) if pool else None,
                        "min_available_pool_down_gib": round(min(other) / 1024, 1)
                        if other else None,
                        "max_swap_gib": round(max(swap) / 1024, 2) if swap else None}
    return out


def bench_facts(main: Path) -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(Path(main) / "runs" / "bench" / "runs" / "*" / "summary.json"))):
        s = json.loads(open(f).read())
        out.append({k: s.get(k) for k in ("model", "split", "trials", "parallel", "attempts",
                                          "verified", "rate", "wilson95", "mean_seconds",
                                          "min_available_gib", "live_server")})  # fmt: skip
    smokes = []
    for f in sorted(glob.glob(str(Path(main) / "runs" / "bench" / "smoke" / "*.json"))):
        s = json.loads(open(f).read())
        smokes.append({k: s.get(k) for k in ("model", "parallel", "predicted_gib",
                                             "peak_used_gib", "load_seconds", "reclaimed")})
    return {"suites": out, "smokes": smokes}


def communication_facts(main: Path, since: float) -> dict:
    db = Path(main) / "runs" / "strategy" / "strategy.db"
    if not db.exists():
        return {}
    con = _ro(db)
    try:
        upward = {f"{r['kind']}:{r['status']}": r["n"] for r in con.execute(
            "SELECT kind, status, COUNT(*) AS n FROM messages WHERE created >= ? GROUP BY kind, "
            "status", (since,))}  # fmt: skip
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
        peer = {f"{r['kind']}:{r['status']}": r["n"] for r in con.execute(
            "SELECT kind, status, COUNT(*) AS n FROM peer_messages GROUP BY kind, status")} \
            if "peer_messages" in tables else {}  # fmt: skip
    finally:
        con.close()
    return {"upward": upward, "peer": peer}


def facts(main: Path, since: float = CAMPAIGN_START) -> dict:
    main = Path(main)
    out = {"generated": time.strftime("%Y-%m-%d %H:%M"), "git": git_facts(main),
           "verified_objectives": verified_objectives(main, since),
           "campaign": campaign_facts(main, since), "memory": memory_minima(main),
           "bench": bench_facts(main), "communication": communication_facts(main, since)}
    for name, path in (("verify_flash", "runs/campaign/verify/1121/score.json"),):
        p = main / path
        if p.exists():
            out[name] = json.loads(p.read_text()).get("summary")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    since = float(args[args.index("--since") + 1]) if "--since" in args else CAMPAIGN_START
    data = facts(Path.cwd(), since)
    text = json.dumps(data, indent=1, default=str)
    if "--out" in args:
        Path(args[args.index("--out") + 1]).write_text(text)
    print(text[:4000])
