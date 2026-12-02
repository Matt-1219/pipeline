"""D223: compare an incumbent and a candidate suite by the pre-registered adoption rule.

    python -m pipeline_agents.bench.compare RUN_DIR_INCUMBENT RUN_DIR_CANDIDATE
"""

import json
import statistics
import sys
from pathlib import Path

from .core import wilson

INFRA = ("InfrastructureFailure", "unreachable", "Connection refused", "pool did not become")


def load(run_dir: Path) -> list[dict]:
    rows = {}
    for line in (Path(run_dir) / "results.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[(r["task"], r.get("trial", 0))] = r  # the latest attempt per task and trial
    return list(rows.values())


def infrastructure(row: dict) -> bool:
    text = f"{row.get('status')} {row.get('error', '')}"
    return row.get("status") in ("infrastructure",) or any(k in text for k in INFRA)


def stats(rows: list[dict]) -> dict:
    counted = [r for r in rows if not infrastructure(r)]
    k = sum(1 for r in counted if r.get("verified"))
    secs = [r["seconds"] for r in counted if r.get("verified") and r.get("seconds")]
    return {"attempts": len(counted), "verified": k,
            "rate": round(k / len(counted), 3) if counted else None,
            "wilson95": wilson(k, len(counted)),
            "seconds_per_verified": round(statistics.fmean(secs), 1) if secs else None,
            "infrastructure_excluded": [f"{r['task']}#t{r.get('trial', 0)}" for r in rows
                                        if infrastructure(r)]}  # fmt: skip


def compare(incumbent: Path, candidate: Path) -> dict:
    a, b = stats(load(incumbent)), stats(load(candidate))
    checks = {}
    if a["rate"] is not None and b["rate"] is not None:
        checks["1_rate_not_worse"] = b["rate"] >= a["rate"]
        fast = (a["seconds_per_verified"] and b["seconds_per_verified"]
                and b["seconds_per_verified"] <= 1.25 * a["seconds_per_verified"])
        checks["3_throughput"] = bool(fast) or b["rate"] - a["rate"] >= 0.15
    return {"incumbent": {"run": str(incumbent), **a}, "candidate": {"run": str(candidate), **b},
            "d223_checks_on_this_split": checks,
            "note": "a screen, not a significance test (D223); the holdout split and the memory "
                    "check (rules 2 and 4) are separate"}


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
