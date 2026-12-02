"""Read-only run evidence export and invariant audit.

Opens SQLite read-only and only reads Git refs/objects; never mutates a run.
"""

import json
from pathlib import Path

import apsw

from .repository import git

TABLES = ("tasks", "dependencies", "events", "reviews", "checks", "integrations", "capabilities")
OPTIONAL_TABLES = ("rebases", "routes", "assignments",  # schema v5 (ADR-020)
                   "context_packages", "context_requests", "memory_versions")  # v6 (ADR-025)


def context_audit(run: dict) -> dict:
    """Recompute ADR-025 context invariants from exported packages: each package is within
    its role budget, its rendered text matches its recorded hash, and no hierarchical
    package contains a whole-repository item."""
    import hashlib

    from .context_pack import BUDGETS

    by_role, violations, legacy = {}, [], 0
    for p in run.get("context_packages", []):
        m = json.loads(p["manifest"])
        if hashlib.sha256(p["rendered"].encode()).hexdigest() != p["sha256"]:
            violations.append({"package": p["id"], "violation": "rendered_hash_mismatch"})
        if m["role"] == "legacy-full":
            legacy += 1
            continue
        limit = BUDGETS[m["role"]].package_bytes
        if p["bytes"] > limit:
            violations.append({"package": p["id"], "violation": "over_budget",
                               "bytes": p["bytes"], "budget": limit})  # fmt: skip
        if any(i.get("reason") == "repository" for i in m["items"]):
            violations.append({"package": p["id"], "violation": "repository_dump"})
        r = by_role.setdefault(m["role"], {"n": 0, "max_bytes": 0, "total_bytes": 0,
                                           "retrieved_bytes": 0, "degraded": 0})  # fmt: skip
        r["n"] += 1
        r["max_bytes"] = max(r["max_bytes"], p["bytes"])
        r["total_bytes"] += p["bytes"]
        r["retrieved_bytes"] += sum(x.get("bytes", 0) for x in json.loads(p["retrievals"]))
        r["degraded"] += bool(m.get("degradations"))
    requests = run.get("context_requests", [])
    return {
        "packages": by_role,
        "legacy_full_packages": legacy,
        "requests": {"n": len(requests),
                     "granted": sum(r["decision"] == "granted" for r in requests),
                     "escalated": sum(r["decision"] == "escalated" for r in requests),
                     "declined": sum(r["decision"] == "declined" for r in requests)},
        "violations": violations,
    }  # fmt: skip


def _rows(db, table):
    return list(db.execute(f"SELECT * FROM {table} ORDER BY rowid"))  # fixed table names


def _resources(path: Path):
    if not path.exists():
        return None
    samples = []
    for line in path.read_text().splitlines():
        try:
            samples.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a sampler killed mid-line leaves one partial record
    if not samples:
        return None
    gib = 2**30
    return {
        "sample_count": len(samples),
        "first": samples[0]["time"],
        "last": samples[-1]["time"],
        "min_available_GiB": min(s["available_bytes"] for s in samples) / gib,
        "max_swap_used_GiB": max(s["swap_used_bytes"] for s in samples) / gib,
        "min_disk_free_GiB": min(s["disk_free_bytes"] for s in samples) / gib,
        "max_reported_model_residency_GiB": max(
            sum(m.get("size", 0) for m in s.get("models", [])) for s in samples
        )
        / gib,
        "models_seen": sorted({m["name"] for s in samples for m in s.get("models", [])}),
        "server_errors": sum("server_error" in s for s in samples),
    }


def _sessions(path: Path):
    sessions = []
    for session in sorted(path.glob("*/request.json"), key=lambda p: p.stat().st_mtime):
        root = session.parent
        request = json.loads(session.read_text())
        outcome = root / "outcome.json"
        drafts = []
        for result in sorted(root.glob("drafts/*/result.json"), key=lambda p: p.stat().st_mtime):
            r = json.loads(result.read_text())
            drafts.append({"passed": r["passed"], **r.get("metadata", {})})
        sessions.append(
            {
                "session": root.name,
                "kind": request["kind"],
                "model": request["model"],
                "task_id": (request.get("context") or {}).get("task_id"),
                "prompt_bytes": len(request["prompt"].encode()),
                "outcome": json.loads(outcome.read_text()) if outcome.exists() else None,
                "responded": (root / "response.json").exists(),
                "draft_checks": drafts,
            }
        )
    return sessions


def audit(run: dict) -> dict:
    """Recompute acceptance invariants from exported state; never trusts task state alone."""
    tasks = {t["id"]: t for t in run["tasks"]}
    receipts = run["git"]["receipts"]
    integrated = [t for t in tasks.values() if t["state"] == "integrated"]
    events = run["events"]
    per_task = {}
    for task in integrated:
        tid, commit = task["id"], task["candidate_commit"]
        # A verified byte-identical rebase carries the review of the reviewed commit.
        reviewed = {commit} | {
            r["reviewed_commit"]
            for r in run.get("rebases", [])
            if r["task_id"] == tid and r["rebased_commit"] == commit and r.get("verified")
        }
        candidate_reviews = [
            r for r in run["reviews"] if r["task_id"] == tid and r["candidate"] in reviewed
        ]
        integration = next((i for i in run["integrations"] if i["task_id"] == tid), None)
        tree_checks = [
            json.loads(c["result"])
            for c in run["checks"]
            if integration and c["task_id"] == tid and c["tree"] == integration["tree"]
        ]
        per_task[task["key"]] = {
            "one_receipt_matching_integration": receipts.get(tid) == commit
            and integration is not None
            and integration["new_head"] == commit
            and integration["state"] == "complete",
            "receipt_on_main": tid in run["git"]["receipts_on_main"],
            "independent_approval_exact_candidate": any(
                r["reviewer"] != task["owner"] and json.loads(r["result"])["approved"]
                for r in candidate_reviews
            ),
            "no_recorded_rejection_of_candidate": all(
                json.loads(r["result"])["approved"] for r in candidate_reviews
            ),
            "passing_exact_tree_check": any(c["passed"] for c in tree_checks),
            "single_integrated_event": sum(
                e["kind"] == "integrated" and e["task_id"] == tid for e in events
            )
            == 1,
            "dependencies_integrated": all(
                tasks[d["prerequisite"]]["state"] == "integrated"
                for d in run["dependencies"]
                if d["task_id"] == tid
            ),
        }
    orphan_receipts = sorted(set(receipts) - {t["id"] for t in integrated})
    return {
        "per_task": per_task,
        "orphan_receipts": orphan_receipts,
        "all_tasks_integrated": bool(tasks) and len(integrated) == len(tasks),
        "rejections": sum(e["kind"] == "rejected" for e in events),
        "revised_then_integrated": sorted(
            t["key"]
            for t in integrated
            if any(e["kind"] == "rejected" and e["task_id"] == t["id"] for e in events)
        ),
        "injected_faults": [e["kind"] for e in events if e["kind"].startswith("injected_")],
        "worker_recoveries": sum(e["kind"] == "worker_recovered" for e in events),
        "coordinator_starts": sum(e["kind"] == "coordinator_started" for e in events),
        "context": (context := context_audit(run)),
        "invariants_hold": not orphan_receipts
        and all(all(v.values()) for v in per_task.values())
        and not context["violations"],
    }


def export_run(root: Path) -> dict:
    root = root.resolve()
    db = apsw.Connection(str(root / "runtime/state.db"), flags=apsw.SQLITE_OPEN_READONLY)
    db.set_row_trace(
        lambda c, row: dict(zip([x[0] for x in c.get_description()], row, strict=True))
    )
    try:
        run = {t: _rows(db, t) for t in TABLES}
        present = {r["name"] for r in db.execute("SELECT name FROM sqlite_master")}
        run.update({t: _rows(db, t) for t in OPTIONAL_TABLES if t in present})
        run["sqlite_integrity"] = list(db.execute("PRAGMA integrity_check"))
    finally:
        db.close()
    repo = root / "project/repo.git"
    main = git(repo, "rev-parse", "refs/heads/main")
    from .integration import rebase_preserves

    for r in run.get("rebases", []):  # recomputed from Git objects, never trusted
        r["verified"] = rebase_preserves(
            repo, r["reviewed_commit"], r["old_base"], r["rebased_commit"], r["new_base"]
        )
    refs = git(repo, "for-each-ref", "--format=%(refname) %(objectname)",
               "refs/pipeline/integrated")
    receipts = {
        ref.rsplit("/", 1)[1]: commit
        for ref, commit in (line.split() for line in refs.splitlines() if line)
    }
    on_main = []
    for tid, commit in receipts.items():
        try:
            git(repo, "merge-base", "--is-ancestor", commit, main)
            on_main.append(tid)
        except RuntimeError:
            pass
    run["git"] = {
        "main": main,
        "main_log": git(repo, "log", "--format=%H %s", "refs/heads/main").splitlines(),
        "receipts": receipts,
        "receipts_on_main": sorted(on_main),
    }
    history = root / "supervisor.json"
    run["supervisor"] = json.loads(history.read_text()) if history.exists() else None
    run["sessions"] = _sessions(root / "inference")
    run["resources"] = _resources(root / "resources.jsonl")
    run["run"] = str(root)
    run["audit"] = audit(run)
    return run
