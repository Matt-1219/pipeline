"""The campaign watchdog and the optional operator tick, both run from cron.

``watchdog`` (every 5 minutes) keeps the controller alive:

- nothing to do when the campaign is ``DONE``, past its deadline, or the heartbeat is fresh;
- a controller whose heartbeat is older than HUNG_SECONDS but whose process is alive is hung:
  SIGTERM, then SIGKILL;
- a stale heartbeat from another boot means the host rebooted: the campaign resumes only when
  ``resume_after_reboot`` is configured **and** the preflight passes (memory back, no stale model
  servers, disk); otherwise the reboot is recorded and nothing starts;
- the controller is started through the systemd user unit when the user manager is reachable,
  else in a detached tmux session (observation only, not the persistence mechanism of record).

``claude_tick`` (every 30 minutes) starts an **external operator agent** (for example a coding
assistant run headless) on the campaign instructions ``CLAUDE_TICK.md`` when one is configured
(``campaign.operator_tick_command``; disabled by default), no operator session has written its
heartbeat for CLAUDE_STALE seconds, none holds ``claude.lock``, and the last start was at least
CLAUDE_GAP ago. Every start is recorded as an act. The platform never depends on the operator
agent: the controller runs whether or not a tick ever starts. The operator agent runs with the
permissions you give its command; it is outside the platform's sandbox (docs/SECURITY.md).
"""

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from ..durable import atomic_json
from .controller import Config, alive, boot_id, cmdline

STALE_SECONDS = 180
HUNG_SECONDS = 600
UNIT = "pipeline-campaign.service"
TMUX = "pipeline-campaign"
REBOOT_MIN_AVAILABLE_GIB = 100
REBOOT_MIN_DISK_GIB = 100
CLAUDE_STALE = 3 * 3600
CLAUDE_GAP = 3 * 3600
CLAUDE_TMUX = "pipeline-operator"
CLAUDE_LAST_HOURS = 2  # no new tick this close to the deadline (the final report is the
# interactive session's, or the final tick's: FINAL_TICK below)


def _log(state: Path, action: str, **detail):
    with (state / "watchdog.jsonl").open("a") as fh:
        fh.write(json.dumps({"time": time.time(), "action": action, **detail}) + "\n")


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2**20
    return 0.0


def _model_servers() -> list[int]:
    out = []
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit() and "llama-server" in cmdline(proc.name):
            out.append(int(proc.name))
    return out


def _free_disk_gib(main: Path) -> float:
    return shutil.disk_usage(main).free / 2**30


def reboot_preflight(main: Path) -> list[str]:
    problems = []
    avail = _available_gib()
    if avail < REBOOT_MIN_AVAILABLE_GIB:
        problems.append(f"only {avail:.0f} GiB available")
    servers = _model_servers()
    if servers:
        problems.append(f"model servers already running: {servers}")
    free = _free_disk_gib(main)
    if free < REBOOT_MIN_DISK_GIB:
        problems.append(f"only {free:.0f} GiB disk free")
    return problems


def _user_env() -> dict:
    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    return env


def _systemd_start() -> bool:
    if shutil.which("systemctl") is None:
        return False
    env = _user_env()
    known = subprocess.run(["systemctl", "--user", "cat", UNIT], capture_output=True, env=env)
    if known.returncode != 0:
        return False
    subprocess.run(["systemctl", "--user", "reset-failed", UNIT], capture_output=True, env=env)
    start = subprocess.run(["systemctl", "--user", "start", UNIT], capture_output=True, env=env)
    return start.returncode == 0


def _tmux_start(main: Path, command: str) -> bool:
    if shutil.which("tmux") is None:
        return False
    subprocess.run(["tmux", "kill-session", "-t", TMUX], capture_output=True)
    out = subprocess.run(["tmux", "new-session", "-d", "-s", TMUX, "-c", str(main), command],
                         capture_output=True)  # fmt: skip
    return out.returncode == 0


def controller_command(main: Path) -> str:
    return f"bash {main / 'scripts' / 'campaign-controller.sh'}"


def watchdog(main: Path, state: Path | None = None, now=None, starter=None) -> str:
    main = Path(main).resolve()
    state = Path(state or main / "runs" / "campaign")
    now = time.time() if now is None else now
    if (state / "DONE").exists():
        return "done"
    try:
        cfg = Config(state / "campaign.json")
    except (OSError, ValueError, KeyError):
        return "no campaign"
    if now > cfg.deadline + 3600:
        return "past the deadline"
    if (state / "STOP").exists() and not alive((_read(state / "heartbeat.json") or {}).get(
            "pid")):  # fmt: skip
        return "stopped"
    beat = _read(state / "heartbeat.json") or {}
    age = now - float(beat.get("time", 0))
    pid = beat.get("pid")
    if age <= STALE_SECONDS and alive(pid):
        return "ok"
    if alive(pid) and "pipeline_agents.campaign" in cmdline(pid):
        if age <= HUNG_SECONDS:
            return "slow"  # give a busy controller time before calling it hung
        _log(state, "hung_controller", pid=pid, age=round(age))
        os.kill(int(pid), signal.SIGTERM)
        time.sleep(10)
        if alive(pid):
            os.kill(int(pid), signal.SIGKILL)
    if beat.get("boot_id") and beat["boot_id"] != boot_id():
        if not cfg.resume_after_reboot:
            if not (state / "reboot-seen").exists():
                atomic_json(state / "reboot-seen", {"time": now, "boot": boot_id()})
                _log(state, "reboot_detected_resume_disabled")
            return "rebooted: resume disabled"
        problems = reboot_preflight(main)
        if problems:
            _log(state, "reboot_preflight_failed", problems=problems)
            return "rebooted: preflight failed"
        _log(state, "reboot_resume")
    start = starter or (lambda: _systemd_start() or _tmux_start(main, controller_command(main)))
    ok = start()
    _log(state, "controller_started" if ok else "controller_start_failed", heartbeat_age=round(
        age), previous_pid=pid)  # fmt: skip
    return "started" if ok else "start failed"


# ---- the engineer tick


def claude_tick(main: Path, state: Path | None = None, now=None, launcher=None) -> str:
    import fcntl

    main = Path(main).resolve()
    state = Path(state or main / "runs" / "campaign")
    now = time.time() if now is None else now
    try:
        cfg = Config(state / "campaign.json")
    except (OSError, ValueError, KeyError):
        return "no campaign"
    if now > cfg.deadline - CLAUDE_LAST_HOURS * 3600 or (state / "DONE").exists():
        return "too close to the deadline"
    beat = _read(state / "claude-heartbeat.json") or {}
    if now - float(beat.get("time", 0)) < CLAUDE_STALE:
        return "claude is active"
    last = _read(state / "claude-tick.json") or {}
    if now - float(last.get("last_start", 0)) < CLAUDE_GAP:
        return "a tick started recently"
    if launcher is None and not _operator_command(main, state, prompt=state / "CLAUDE_TICK.md",
                                                  log=state / "x.log"):
        return "operator tick disabled (campaign.operator_tick_command)"
    prompt = state / "CLAUDE_TICK.md"
    if not prompt.exists():
        return "no tick instructions"
    lock = (state / "claude.lock").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "a claude session holds the lock"
        fcntl.flock(lock, fcntl.LOCK_UN)  # the tick's own flock wrapper takes it for its run
    finally:
        lock.close()
    atomic_json(state / "claude-tick.json", {"last_start": now})
    from .store import CampaignStore

    store = CampaignStore(state / "campaign.db")
    try:
        age = now - float(beat.get("time", 0))
        store.act("watchdog", "claude_tick", f"claude heartbeat age {age:.0f} s")
    finally:
        store.close()
    ok = (launcher or (lambda: _launch_claude(main, state)))()
    _log(state, "claude_tick_started" if ok else "claude_tick_failed")
    return "started" if ok else "start failed"


def _operator_command(main: Path, state: Path, prompt: Path, log: Path) -> list[str]:
    """The configured operator tick argv ({main}, {state}, {prompt}, {log} substituted), or []."""
    from ..config import CONFIG

    argv = list(CONFIG["campaign"].get("operator_tick_command") or [])
    values = {"main": str(main), "state": str(state), "prompt": str(prompt), "log": str(log)}
    return [a.format(**values) for a in argv]


def _launch_claude(main: Path, state: Path) -> bool:
    import shlex

    from ..config import CONFIG

    if shutil.which("tmux") is None:
        return False
    logs = state / "claude-ticks"
    logs.mkdir(exist_ok=True)
    log = logs / f"{time.strftime('%Y%m%dT%H%M%S')}.log"
    argv = _operator_command(main, state, state / "CLAUDE_TICK.md", log)
    if not argv:
        return False
    hours = float(CONFIG["campaign"].get("operator_tick_hours") or 4)
    command = (f"flock -n {shlex.quote(str(state / 'claude.lock'))} timeout {int(hours * 3600)} "
               + " ".join(shlex.quote(a) for a in argv) + f" >> {shlex.quote(str(log))} 2>&1")
    out = subprocess.run(["tmux", "new-session", "-d", "-s", CLAUDE_TMUX, "-c", str(main),
                          command], capture_output=True)  # fmt: skip
    return out.returncode == 0
