"""Where work is lost: a read-only report over run roots (2026-11-16).

The figures that guided D147-D149 were computed by hand from the run roots: how rejected
attempts ended (no submission and why, gate, review), and for each implementation session
how long it read before its first edit, whether its context was compacted, and whether it
submitted. ``driver losses ROOT [ROOT ...]`` computes them the same way every time, so the
effect of a change can be measured on the sessions that follow it (``--since EPOCH``).
"""

import json
import re
import sqlite3
import statistics
from collections import Counter
from pathlib import Path

EDIT_TOOLS = ("edit", "replace_symbol", "insert", "create_file", "rename_symbol",
              "move_symbol")  # fmt: skip
CAPPED_TOKENS = 1900  # a turn this long ran into a 2,048-token reasoning budget


def rejection_kind(feedback: str) -> str:
    """The category of one rejection's first feedback entry."""
    text = str(feedback)
    found = re.search(r"without a submission \[([^\]:]+)", text)
    if found:
        return "no submission: " + found.group(1).strip()
    if "OPERATOR ACCEPTANCE REGRESSION" in text:
        return "gate: operator-test regression"
    if text.startswith(("Independent acceptance checks failed", "PASSED:", "FAILED:")):
        return "gate"
    if "Test dispute" in text or "test dispute" in text:
        return "dispute"
    if text.startswith("Review infrastructure failure"):
        return "review: no verdict"
    if text.startswith("Integration conflict"):
        return "integration conflict"
    if re.match(r"^[a-z][a-z -]* at ", text):
        return "review"
    return "other"


def rejections(root: Path) -> Counter:
    db = Path(root) / "runtime" / "state.db"
    out = Counter()
    if not db.exists():
        return out
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        for (data,) in con.execute("SELECT data FROM events WHERE kind='rejected'"):
            try:
                feedback = (json.loads(data).get("feedback") or [""])[0]
            except (ValueError, AttributeError, IndexError):
                feedback = ""
            out[rejection_kind(feedback)] += 1
    finally:
        con.close()
    return out


def _usage(event) -> dict:
    usage = event.get("usage") or {}
    return usage if isinstance(usage, dict) else {}


def session(path: Path) -> dict | None:
    """Metrics of one model session transcript (``events.jsonl``)."""
    try:
        events = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    except (OSError, ValueError):
        return None
    calls = [e for e in events if e.get("type") == "tool"]
    turns = [e for e in events if e.get("type") == "assistant"]
    start = next((e for e in events if e.get("type") == "start"), {})
    end = next((e for e in reversed(events) if e.get("type") == "end"), None)
    first = next((i for i, c in enumerate(calls) if c.get("name") in EDIT_TOOLS), None)
    views = [c for c in calls if c.get("name") == "view"]
    tokens = [int(_usage(t).get("completion_tokens") or 0) for t in turns]
    return {"session": Path(path).parent.name, "time": events[-1].get("t", 0) if events else 0,
            "task_chars": start.get("task_chars", 0), "calls": len(calls), "turns": len(turns),
            "views": len(views), "batched_views": sum(1 for c in views if "also" in str(
                c.get("args") or c.get("arguments") or "")),
            "first_edit": first, "compactions": sum(e.get("type") == "compact" for e in events),
            "capped_turns": sum(t >= CAPPED_TOKENS for t in tokens),
            "completion_tokens": sum(tokens),
            "model_seconds": round(sum(float(t.get("seconds") or 0) for t in turns), 1),
            "end": end.get("status") if end else "running"}  # fmt: skip


def sessions(root: Path, kind="implement", since=0.0) -> list[dict]:
    folder = Path(root) / "inference"
    out = []
    for path in sorted(folder.glob(f"{kind}-*/events.jsonl")) if folder.exists() else ():
        if path.stat().st_mtime < since:
            continue
        found = session(path)
        if found is not None and found["calls"]:
            out.append(found)
    return out


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def summary(rows: list[dict]) -> dict:
    """Aggregates of session rows: submissions with and without compaction, reading."""
    ended = [r for r in rows if r["end"] != "running"]
    compacted = [r for r in ended if r["compactions"]]
    plain = [r for r in ended if not r["compactions"]]
    return {"sessions": len(rows), "ended": len(ended),
            "submitted": sum(r["end"] == "finished" for r in ended),
            "compacted": {"n": len(compacted),
                          "submitted": sum(r["end"] == "finished" for r in compacted)},
            "not_compacted": {"n": len(plain),
                              "submitted": sum(r["end"] == "finished" for r in plain)},
            "median_calls": _median([r["calls"] for r in rows]),
            "median_first_edit": _median([r["first_edit"] for r in rows]),
            "never_edited": sum(r["first_edit"] is None for r in ended),
            "views": sum(r["views"] for r in rows),
            "batched_views": sum(r["batched_views"] for r in rows),
            "capped_turns": sum(r["capped_turns"] for r in rows),
            "turns": sum(r["turns"] for r in rows),
            "median_model_seconds_per_call": _median(
                [r["model_seconds"] / r["calls"] for r in rows if r["calls"]])}  # fmt: skip


def planning(root: Path, since=0.0) -> dict:
    """Planner and plan-review sessions (``plans/**/round-*-plan|review``): how many ended
    with their result, compacted, or gave their verdict only on the reserved last call."""
    out = {}
    for kind in ("plan", "review"):
        rows = []
        for path in sorted(Path(root).glob(f"plans/**/round-*-{kind}*/events.jsonl")):
            if path.stat().st_mtime < since:
                continue
            found = session(path)
            if found is None:
                continue
            text = path.read_text()
            found["forced"] = "is reserved for submit_" in text
            rows.append(found)
        out[kind] = {"sessions": len(rows),
                     "finished": sum(r["end"] == "finished" for r in rows),
                     "compacted": sum(bool(r["compactions"]) for r in rows),
                     "forced_last_call": sum(r["forced"] for r in rows),
                     "median_calls": _median([r["calls"] for r in rows])}  # fmt: skip
    return out


def report(roots, since=0.0) -> dict:
    """{"rejections": {kind: n}, "implementation": summary, "per_root": {...}}."""
    total, rows, per_root, plans = Counter(), [], {}, {}
    for root in roots:
        root = Path(root)
        rej = rejections(root)
        total.update(rej)
        found = sessions(root, since=since)
        rows += found
        per_root[root.name] = {"rejections": dict(rej), "sessions": len(found)}
        for kind, figures in planning(root, since).items():
            agg = plans.setdefault(kind, Counter())
            for k, v in figures.items():
                if k != "median_calls":
                    agg[k] += v
    return {"rejections": dict(total.most_common()), "implementation": summary(rows),
            "planning": {k: dict(v) for k, v in plans.items()}, "per_root": per_root}
