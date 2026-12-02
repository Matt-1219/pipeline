"""``driver strategy ...``: the operator's commands for the strategy layer (2026-11-19).

    driver strategy sync ROOT...            registry snapshots, capabilities, plan states,
                                            message ingestion and settlement
    driver strategy plans                   programs, initiatives, milestones, packages
    driver strategy inbox [ROLE]            open messages to ROLE (flash by default)
    driver strategy window --initiator I --trigger T ROOT...
                                            one strategic window (the 27B pool must be down)
    driver strategy authorize --until HH:MM --windows N --quote "<the user's words>"
                                            record the supervisor authorization (expiring)
    driver strategy status                  authorization, last window, counts
    driver strategy study-request DOC --why W [--pages 1,2]   queue pages for reading (D194)
    driver strategy study-block [--seconds S] [--limit N]     read queued pages (pool down)
"""

import json
import sys
import time
from pathlib import Path

from ..durable import atomic_json
from . import authority, messages, registry
from .store import ROOT, StrategyStore


def _opts(argv):
    rest, opts = [], {}
    it = iter(argv)
    for a in it:
        if a.startswith("--"):
            opts[a[2:].replace("-", "_")] = next(it)
        else:
            rest.append(a)
    return rest, opts


def main(argv) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, (rest, opts) = argv[0], _opts(argv[1:])
    main_dir = ROOT
    if cmd == "sync":
        store = StrategyStore()
        roots = [Path(r).resolve() for r in rest]
        out = registry.sync(store, main_dir, roots)
        out["messages"] = messages.ingest(store, roots)
        out["settled"] = messages.settle(store, roots)
        print(json.dumps(out, indent=1, default=str))
        return 0
    if cmd == "plans":
        from .desk import StrategicDesk

        print(StrategicDesk(StrategyStore(), main_dir, []).plans_text(20000))
        return 0
    if cmd == "inbox":
        print(messages.render_inbox(StrategyStore(), rest[0] if rest else "flash", 20000))
        return 0
    if cmd == "window":
        from .window import run_window

        roots = [Path(r).resolve() for r in rest]
        rec = run_window(main_dir, roots, opts.get("initiator", "operator"),
                         opts.get("trigger", "operator request"),
                         kind=opts.get("kind", "strategic"),
                         context=int(opts["context"]) if "context" in opts else None)
        print(json.dumps({k: rec.get(k) for k in ("window", "state", "packages", "resolved",
                                                  "goalgen_run", "result", "error")},
                         indent=1, default=str))  # fmt: skip
        return 0 if rec.get("state") == "finished" else 1
    if cmd == "authorize":
        from ..engineering.unattended import parse_until

        quote = opts.get("quote", "")
        rec = {"initiator": "supervisor", "granted_by": "user", "quote": quote,
               "recorded_by": opts.get("by", "operator agent (Claude Code)"),
               "recorded": time.time(), "until": parse_until(opts["until"]),
               "max_windows": int(opts.get("windows", 6)),
               "max_window_seconds": int(opts.get("window_seconds", 3300))}  # fmt: skip
        if "per_day" in opts:  # D209
            rec["max_windows_per_day"] = int(opts["per_day"])
        atomic_json(authority.AUTHORIZATION, rec)
        problem = authority.problem("supervisor")
        print(json.dumps({"authorization": rec, "problem": problem}, indent=1))
        return 0 if problem is None else 1
    if cmd == "study-request":  # D194: driver strategy study-request DOC --why W [--pages 1,2]
        from .desk import StrategicDesk

        desk = StrategicDesk(StrategyStore(), main_dir, [], initiator="operator")
        doc, _ = desk._document({"doc_id": rest[0]})
        pages = [int(x) for x in opts["pages"].split(",")] if opts.get("pages") else None
        from .study import Study

        print(json.dumps(Study(desk.store).request(doc, pages, opts.get("why", ""),
                                                   opts.get("by", "operator"),
                                                   int(opts.get("priority", 1)))))
        return 0
    if cmd == "study-block":  # D194: the readers on a vision pool (the 27B pool must be down)
        from .study import run_block

        started = time.strftime("%Y%m%dT%H%M%S")
        out = run_block(int(opts.get("seconds", 3600)), int(opts.get("limit", 40)),
                        page_check="page_check" in opts)  # fmt: skip
        atomic_json(ROOT / "runs" / "strategy" / "blocks" / f"{started}.json", out)  # D195
        print(json.dumps(out, indent=1, default=str))
        return 0
    if cmd == "status":
        from .window import last_window

        store = StrategyStore()
        print(json.dumps({"authorization": authority.record(),
                          "supervisor": authority.problem("supervisor") or "authorized",
                          "last_window": {k: (last_window() or {}).get(k) for k in
                                          ("window", "initiator", "state", "started", "ended",
                                           "packages", "resolved")},
                          "counts": {t: store.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                                     for t in ("programs", "initiatives", "milestones",
                                               "packages", "messages", "decisions",
                                               "components", "symbols", "capabilities")}},
                         indent=1, default=str))  # fmt: skip
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
