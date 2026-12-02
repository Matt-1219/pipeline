"""``python -m pipeline_agents.campaign COMMAND`` (run from the main checkout).

    run                      the controller (systemd user unit / watchdog start it)
    watchdog                 cron, every 5 minutes
    claude-tick              cron, every 30 minutes
    status                   heartbeat, segments, jobs, recent incidents and acts
    maintenance REASON       stop the segment (planned), run exclusive jobs, start the next
    beat [NOTE]              Claude's heartbeat (an interactive or headless session writes it)
    act WHO WHAT [DETAIL]    record an intervention
    job add KIND [--exclusive] [--after 1,2] [--timeout S] [--attempts N] [--not-before T]
            [--note TEXT] -- ARGV...
    job cancel ID
    flaky TEST_ID DETAIL     record a flaky test (never deleted)
"""

import json
import sys
import time
from pathlib import Path

from ..durable import atomic_json


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    main_dir = Path.cwd()
    state = main_dir / "runs" / "campaign"
    cmd, rest = argv[0], argv[1:]
    if cmd == "run":
        from .controller import Controller

        c = Controller(main_dir)
        c.install()
        print(json.dumps({"outcome": c.run()}))
        return 0
    if cmd == "watchdog":
        from .watchdog import watchdog

        print(watchdog(main_dir))
        return 0
    if cmd == "claude-tick":
        from .watchdog import claude_tick

        print(claude_tick(main_dir))
        return 0
    if cmd == "maintenance":  # stop the segment (planned), run exclusive jobs, continue
        (state / "MAINTENANCE").write_text(" ".join(rest) or "maintenance")
        return 0
    if cmd == "beat":
        atomic_json(state / "claude-heartbeat.json", {"time": time.time(),
                                                      "note": " ".join(rest)[:300]})
        return 0
    from .store import CampaignStore

    store = CampaignStore(state / "campaign.db")
    try:
        if cmd == "act":
            print(store.act(rest[0], rest[1], " ".join(rest[2:])))
            return 0
        if cmd == "flaky":
            store.flaky(rest[0], " ".join(rest[1:]))
            return 0
        if cmd == "job" and rest and rest[0] == "add":
            opts, it, args = {}, iter(rest[2:]), []
            kind = rest[1]
            for a in it:
                if a == "--":
                    args = list(it)
                    break
                if a == "--exclusive":
                    opts["exclusive"] = True
                else:
                    opts[a.lstrip("-")] = next(it)
            if not args:
                print("job add needs -- ARGV")
                return 2
            job = store.add_job(kind, args, exclusive=opts.get("exclusive", False),
                                deps=[int(x) for x in opts.get("after", "").split(",") if x],
                                max_attempts=int(opts.get("attempts", 2)),
                                not_before=float(opts.get("not-before", 0)),
                                timeout=float(opts.get("timeout", 7200)),
                                note=opts.get("note", ""))  # fmt: skip
            print(job)
            return 0
        if cmd == "job" and rest and rest[0] == "cancel":
            store.finish_job(int(rest[1]), "cancelled", {"why": "cancelled by command"})
            return 0
        if cmd == "status":
            beat = {}
            try:
                beat = json.loads((state / "heartbeat.json").read_text())
            except (OSError, ValueError):
                pass
            now = time.time()
            out = {"heartbeat_age_s": round(now - beat.get("time", 0)) if beat else None,
                   "heartbeat": beat, "segments": store.segments()[-5:],
                   "jobs": [{k: j[k] for k in ("id", "kind", "state", "attempts", "exclusive",
                                               "note")} for j in store.jobs()][-15:],
                   "incidents_24h": store.incidents(now - 86400)[-15:],
                   "acts_24h": store.acts(now - 86400)[-15:],
                   "done": (state / "DONE").exists()}  # fmt: skip
            print(json.dumps(out, indent=1, default=str))
            return 0
    finally:
        store.close()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
