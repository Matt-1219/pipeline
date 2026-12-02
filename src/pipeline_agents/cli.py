"""``pipeline``: the operator command line.

    pipeline config                 print the effective configuration (and where it came from)
    pipeline doctor                 check prerequisites (runtime, model files, Docker image,
                                    memory) without starting anything
    pipeline pool start [--hours H] start the inference pool in the background (managed or
                                    external, per pool.mode) and wait until it is ready
    pipeline pool status | stop     the pool's published record / ask the pool host to stop
    pipeline driver ARGS...         the engineering driver (init, goal, plan, run, supervise,
                                    verify, status, session, strategy, ...): see docs/USAGE.md
    pipeline campaign ARGS...       the endurance controller (python -m pipeline_agents.campaign)
    pipeline demo [--dir D]         a deterministic end-to-end run with a scripted model server
                                    (no GPU, no weights; needs Docker and the sandbox image)

Every command runs in the home directory (``$PIPELINE_HOME``; see ``pipeline_agents.config``),
which holds the durable state under ``runs/``.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _home() -> Path:
    from .config import HOME

    HOME.mkdir(parents=True, exist_ok=True)
    os.chdir(HOME)
    return HOME


def _absolute(args: list[str], caller: Path, home: Path) -> list[str]:
    """Arguments naming an existing file or directory relative to where the command was run
    (and not relative to the home directory) become absolute, since commands run in the home
    directory: ``pipeline driver goal runs/x examples/goals/g.json`` works from a checkout."""
    out = []
    for arg in args:
        if arg and not arg.startswith("-") and not Path(arg).is_absolute() \
                and (caller / arg).exists() and not (home / arg).exists():
            arg = str((caller / arg).resolve())
        out.append(arg)
    return out


def doctor() -> int:
    from . import topology
    from .config import CONFIG, CONFIG_FILE, HOME
    from .engineering.driver import engineering_topology
    from .pool_runtime import MODELS, ServerSpec, predicted_bytes

    ok = True

    def line(good, text):
        nonlocal ok
        ok = ok and good
        print(("ok    " if good else "FAIL  ") + text)

    print(f"home: {HOME}\nconfig: {CONFIG_FILE or '(built-in full-scale defaults)'}")
    print(f"managers: {', '.join(m['name'] for m in CONFIG['hierarchy']['managers'])}; "
          f"concurrent coding agents: {topology.WORKER_SLOTS}")
    line(shutil.which("git") is not None, "git on PATH")
    docker = shutil.which("docker")
    line(docker is not None, "docker on PATH (sandboxed test execution)")
    if docker:
        image = CONFIG["sandbox"]["engineering_image"]
        out = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
        line(out.returncode == 0, f"sandbox image {image} (docker build -t {image} "
             "sandbox/engineering)")
    if CONFIG["pool"]["mode"] == "managed":
        from .flash_qualification import SERVER

        line(Path(SERVER).exists(), f"llama-server at {SERVER}")
        specs = [ServerSpec(**s) for s in engineering_topology()]
        for spec in specs:
            try:
                spec.validate()
                blob = MODELS[spec.model].blob
                line(blob.exists(), f"model {spec.model} for server {spec.name!r}: {blob}")
            except (PermissionError, ValueError, KeyError) as exc:
                line(False, f"server {spec.name!r}: {exc}")
        need = predicted_bytes(specs) / 2**30
        try:
            import psutil

            avail = psutil.virtual_memory().available / 2**30
        except ImportError:  # pragma: no cover
            avail = float("nan")
        floor = CONFIG["pool"]["floor_gib"] + CONFIG["pool"]["admission_margin_gib"]
        line(avail - need >= floor, f"memory: pool needs ~{need:.1f} GiB, {avail:.1f} GiB "
             f"available, floor {floor} GiB")
    else:
        for name, ep in CONFIG["pool"]["endpoints"].items():
            line(bool(ep.get("url")), f"external endpoint {name}: {ep.get('url')}")
    return 0 if ok else 1


def pool(argv) -> int:
    from . import pool_host, topology
    from .config import CONFIG
    from .engineering.driver import engineering_topology

    state = topology.POOL_STATE
    cmd = argv[0] if argv else "status"
    if cmd == "status":
        record = pool_host.read(state)
        raw = json.loads((state / "pool.json").read_text()) if (state / "pool.json").exists() \
            else None
        shown = {k: v for k, v in (record or raw or {}).items() if k != "key"}
        print(json.dumps(shown or {"state": "absent"}, indent=1))
        return 0
    if cmd == "stop":
        state.mkdir(parents=True, exist_ok=True)
        (state / "STOP").write_text("operator stop")
        print(f"stop requested ({state / 'STOP'})")
        return 0
    if cmd != "start":
        raise SystemExit(f"unknown pool command {cmd!r}")
    hours = float(argv[argv.index("--hours") + 1]) if "--hours" in argv else 4.0
    if pool_host.read(state) is not None:
        print("a pool is already ready")
        return 0
    state.mkdir(parents=True, exist_ok=True)
    log = (state / "host.log").open("a")
    args = [sys.executable, "-m", "pipeline_agents.pool_host", str(state),
            json.dumps(engineering_topology()), str(int(hours * 3600))]
    if CONFIG["pool"]["mode"] == "external":
        args.append("--external")
    proc = subprocess.Popen(args, stdout=log, stderr=log, start_new_session=True)
    print(f"pool host pid {proc.pid}; waiting for ready (log {state / 'host.log'})")
    deadline = time.time() + 1800
    while time.time() < deadline:
        if pool_host.read(state) is not None:
            print("pool ready")
            return 0
        if proc.poll() is not None:
            print(f"pool host exited ({proc.returncode}); see {state / 'pool.json'} and the log")
            return 1
        time.sleep(5)
    print("pool not ready after 30 minutes")
    return 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "config":
        from . import config

        print(f"# home: {config.HOME}\n# file: {config.CONFIG_FILE or '(defaults)'}")
        print(json.dumps(config.CONFIG, indent=1))
        return 0
    if cmd == "demo":  # a scripted end-to-end run in its own temporary home (no GPU)
        from .demo import main as demo_main

        return demo_main(rest)
    caller = Path.cwd()
    home = _home()
    rest = _absolute(rest, caller, home) if caller.resolve() != home.resolve() else rest
    if cmd == "doctor":
        return doctor()
    if cmd == "pool":
        return pool(rest)
    if cmd == "driver":
        from .engineering.driver import main as driver_main

        driver_main(rest)
        return 0
    if cmd == "campaign":
        from .campaign.__main__ import main as campaign_main

        return campaign_main(rest) or 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
