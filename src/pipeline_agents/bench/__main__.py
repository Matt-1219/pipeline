"""``python -m pipeline_agents.bench`` (from the main checkout; models load only in exclusive jobs).

    tasks --write PATH                       collect and pre-register the task set
    smoke MODEL [--parallel N] [--ctx C]     the safe loading sequence for one model
    run MODEL --registry PATH [--split dev|holdout|all] [--trials N] [--parallel N]
        [--ctx C] [--reasoning R] [--limit N] [--live-server NAME]
"""

import json
import sys
import time
from pathlib import Path

from .core import collect, run_suite, smoke


def _opts(args):
    rest, opts, it = [], {}, iter(args)
    for a in it:
        if a.startswith("--"):
            opts[a[2:]] = next(it)
        else:
            rest.append(a)
    return rest, opts


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    cmd, (rest, opts) = argv[0], _opts(argv[1:])
    main_dir = Path.cwd()
    if cmd == "tasks":
        tasks = collect(main_dir)
        record = {"created": time.time(),
                  "rule": "verified goals with hidden tests, max_items <= 2, replayed from their "
                          "recorded base; holdout = sha256(key) % 3 == 0",
                  "tasks": tasks}  # fmt: skip
        Path(opts["write"]).write_text(json.dumps(record, indent=1) + "\n")
        print(json.dumps({"tasks": len(tasks), "dev": sum(t["split"] == "dev" for t in tasks),
                          "holdout": sum(t["split"] == "holdout" for t in tasks)}))
        return 0
    if cmd == "smoke":
        out = smoke(main_dir, rest[0], parallel=int(opts.get("parallel", 1)),
                    ctx=int(opts.get("ctx", 32768)))  # fmt: skip
        print(json.dumps({k: v for k, v in out.items() if k != "inference"}, indent=1))
        return 0 if out.get("reclaimed") and not out.get("error") and not out.get(
            "refused") else 1  # fmt: skip
    if cmd == "run":
        out = run_suite(main_dir, rest[0], Path(opts["registry"]), split=opts.get("split", "dev"),
                        trials=int(opts.get("trials", 1)), parallel=int(opts.get("parallel", 4)),
                        ctx=int(opts.get("ctx", 32768)), reasoning=int(opts.get("reasoning", 1024)),
                        limit=int(opts["limit"]) if "limit" in opts else None,
                        live_server=opts.get("live-server"))  # fmt: skip
        print(json.dumps(out, indent=1, default=str))
        return 0 if "verified" in out else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
