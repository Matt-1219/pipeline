"""A supervisor for ``driver run``: bounded autonomous recovery (D108).

Six of the eight manual interventions of 2026-11-13/14 were process management: restarting
a driver that died (an unparsable tool call escaped the planning path), restarting a driver
to load platform code that was fixed while it ran, pausing one driver so another could have
the 27B, and moving aside a replan briefed on an outdated state. The supervisor does the
safe part of that without an operator, and records every step:

- **Crash.** A driver that exits with an error (an exception, a kill other than the
  operator's SIGTERM) is restarted after a backoff. Its in-flight work resumes as before
  (the scheduler's restart recovery, D91 transcripts); the interruptions it caused are
  charged as before (``restart``), so every task keeps its own bound. Restarts are bounded
  (``max_restarts`` per supervision, and a crash loop -- ``loop_crashes`` consecutive
  crashes each within ``loop_seconds`` of its start -- stops the supervision).
- **Model server.** Before each start the supervisor waits (bounded) for the pool host to
  be ready, instead of starting a driver that fails every session.
- **Code reload.** With ``--pin FILE`` (a file naming a checkout of this platform), a change
  of the named checkout stops the driver at once with a ``supervised_reload`` stop marker
  (its interruptions are uncharged, bounded with operator stops: D93) and starts it again
  from the new code.
- **Operator stop.** SIGTERM to the supervisor is forwarded to the driver (which records the
  D93 marker) and ends the supervision. A driver stopped with SIGTERM by someone else is
  not restarted either: that is an operator's decision.
- **Exclusivity.** ``driver run`` holds the run root's lock (``driver.hold_root``); a start
  that finds it held is not a crash: the supervisor waits for the holder or stops.

Nothing here edits task state, counters or plans; recovery records go to
``runtime/recovery.jsonl``.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..durable import atomic_json

MAX_RESTARTS = 5
# D169: MAX_RESTARTS bounds crash restarts within any RESTART_WINDOW, not over the whole
# supervision: a night needs the same bound as before, a multi-day window is not ended by
# five unrelated crashes days apart. Crash loops stay bounded by LOOP_CRASHES.
RESTART_WINDOW = 12 * 3600
LOOP_CRASHES = 3
LOOP_SECONDS = 120
BACKOFF = (30, 60, 120, 240, 480)
POOL_WAIT = 1800
BUSY_EXIT = 75  # driver run: the run root is held by another driver (EX_TEMPFAIL)
POOL_EXIT = 76  # D166: driver run stopped because the pool ends before the run (rotation)
DRAIN_EXIT = 77  # D214: driver run stopped for a pool drain (a planned window): resume after it


def record(root: Path, event: str, **data):
    """Append one recovery record (one JSON line, flushed and synced)."""
    path = Path(root) / "runtime" / "recovery.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"time": round(time.time(), 1), "event": event, **data})
    with path.open("a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def records(root: Path) -> list:
    path = Path(root) / "runtime" / "recovery.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # a torn last line (crash while writing): ignored
    return out


def classify_exit(code: int | None, sent_term: bool) -> str:
    """``finished`` (0), ``stopped`` (SIGTERM: the supervisor's or an operator's), ``busy``
    (the root is held), else ``crash``."""
    if code == 0:
        return "finished"
    if code == -signal.SIGTERM or (sent_term and code is not None):
        return "stopped"
    if code == BUSY_EXIT:
        return "busy"
    if code == POOL_EXIT:
        return "pool"
    if code == DRAIN_EXIT:
        return "drain"
    return "crash"


STOP_REQUEST = "stop-request.json"


def stop_request_since(root: Path, since: float) -> dict | None:
    """D121: the operator's stop request for this root if it was made at or after ``since``."""
    try:
        data = json.loads((Path(root) / "runtime" / STOP_REQUEST).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and float(data.get("time", 0)) >= since else None


def lock_holder(root: Path) -> int | None:
    """The pid recorded by the driver that holds the run root's lock, or None if it is free."""
    if root_free(root):
        return None
    try:
        return int((Path(root) / "runtime" / "driver.lock").read_text().strip())
    except (OSError, ValueError):
        return None


def is_driver_of(pid: int, root: Path) -> bool:
    """True when process ``pid`` is ``pipeline_agents.engineering.driver run`` on ``root`` (read
    from /proc; a recycled pid or another program is never signalled)."""
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return False
    if "pipeline_agents.engineering.driver" not in argv or "run" not in argv:
        return False
    target = Path(root).resolve()
    return any(a and Path(a).resolve() == target for a in argv[argv.index("run") + 1:][:1])


def request_stop(root: Path, reason: str) -> dict:
    """D121: an operator stop that needs no pid. Records the request (a running supervisor
    stops at its next poll: it forwards SIGTERM to its driver and does not restart) and sends
    SIGTERM to the driver holding the root when it is verifiably this root's driver (an
    orphaned driver whose supervisor died is stopped too). The driver records the D93 stop
    marker itself, so the interruption is uncharged."""
    root = Path(root)
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    atomic_json(root / "runtime" / STOP_REQUEST, {"time": time.time(), "reason": reason,
                                                   "by": os.getpid()})  # fmt: skip
    holder = lock_holder(root)
    signalled = None
    if holder is not None and is_driver_of(holder, root):
        try:
            os.kill(holder, signal.SIGTERM)
            signalled = holder
        except ProcessLookupError:
            pass
    record(root, "stop_requested", reason=reason, driver=signalled, holder=holder)
    return {"requested": True, "driver_signalled": signalled, "lock_holder": holder}


def root_free(root: Path) -> bool:
    """True when no driver holds the run root's lock (checked without keeping it)."""
    import fcntl

    path = Path(root) / "runtime" / "driver.lock"
    if not path.exists():
        return True
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle, fcntl.LOCK_UN)
    return True


def _tail(path: Path, limit=3000) -> str:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return ""
    return text[-limit:]


def make_pin(main: Path, commit: str, roots=(), parent: Path | None = None) -> dict:
    """D162: deploy platform code to supervised runs in one step: a detached worktree of
    ``commit`` (``<parent>/pipeline-wt-pin<N>``, the next free N), checked to be at that commit,
    with ``runs`` and ``runtimes`` linked to the main checkout's (the pool record, the shared
    run state, the llama.cpp build a pool host starts from this code), then
    each root's ``runtime/code-pin`` written (its supervisor reloads the driver). Live
    2026-11-17: a pin without the ``runs`` link left a supervisor waiting for a pool that was
    ready, and on 11-17 a reload went to a worktree still at the previous commit."""
    import re

    main = Path(main).resolve()
    parent = Path(parent).resolve() if parent else main.parent
    full = subprocess.run(["git", "-C", str(main), "rev-parse", "--verify", commit + "^{commit}"],
                          capture_output=True, text=True, check=True).stdout.strip()
    taken = [int(m.group(1)) for d in parent.iterdir()
             if (m := re.fullmatch(r"pipeline-wt-pin(\d+)", d.name))]  # fmt: skip
    path = parent / f"pipeline-wt-pin{max(taken, default=0) + 1}"
    subprocess.run(["git", "-C", str(main), "worktree", "add", "--detach", str(path), full],
                   capture_output=True, text=True, check=True)  # fmt: skip
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()  # fmt: skip
    if head != full:
        raise RuntimeError(f"{path} is at {head[:12]}, not {full[:12]}")
    (path / "runs").symlink_to(main / "runs")
    if (main / "runtimes").exists():  # the llama.cpp build (git-ignored), for pool hosts
        (path / "runtimes").symlink_to(main / "runtimes")
    pinned = []
    for root in roots:
        pin = Path(root).resolve() / "runtime" / "code-pin"
        pin.parent.mkdir(parents=True, exist_ok=True)
        tmp = pin.with_name("code-pin.tmp")
        tmp.write_text(str(path) + "\n")
        os.replace(tmp, pin)
        pinned.append(str(pin))
    return {"worktree": str(path), "commit": full, "pins": pinned}


def _pool_draining() -> bool:
    """D214: the pool is being drained for a planned stop (``poollease``)."""
    from ..topology import POOL_STATE
    from .poollease import draining

    return draining(POOL_STATE) is not None


def _pin(pin: Path | None) -> str | None:
    """The checkout a pin file names (stripped), or None without a pin."""
    if pin is None:
        return None
    try:
        return Path(pin).read_text().strip() or None
    except OSError:
        return None


class Supervisor:
    def __init__(self, root: Path, run_args: list, seconds: int, pin: Path | None = None,
                 max_restarts=MAX_RESTARTS, pool_ready=None, pool_wait=POOL_WAIT,
                 poll=5.0, backoff=BACKOFF, python=sys.executable, sleep=time.sleep,
                 pool_deadline=None, restart_window=RESTART_WINDOW):  # fmt: skip
        self.root, self.run_args, self.seconds = Path(root), list(run_args), int(seconds)
        self.pin, self.max_restarts = (Path(pin) if pin else None), max_restarts
        self.restart_window = restart_window
        self.pool_ready = pool_ready
        self.draining = _pool_draining  # D214 (overridable in tests)
        self.pool_deadline = pool_deadline  # D166: the pool's deadline_at, to see a new pool
        self.pool_wait, self.poll, self.backoff = pool_wait, poll, backoff
        self.python, self.sleep = python, sleep
        self.child = None
        self._stop_flag = False
        self._began = time.time()  # D121: only stop requests made after this count
        # unique per supervision: a second supervisor of the same root keeps the first's logs
        self.started = time.strftime("%Y%m%dT%H%M%S")

    # -- stop requests

    @property
    def stop_requested(self) -> bool:
        """SIGTERM/SIGINT to this process, or (D121) a ``driver stop`` request made since this
        supervision began."""
        if not self._stop_flag and stop_request_since(self.root, self._began) is not None:
            self._stop_flag = True
            record(self.root, "stop_request_seen")
        return self._stop_flag

    @stop_requested.setter
    def stop_requested(self, value: bool):
        self._stop_flag = bool(value)

    # -- signals

    def install(self):
        def handler(signum, frame):
            self.stop_requested = True
            if self.child is not None and self.child.poll() is None:
                self.child.send_signal(signal.SIGTERM)

        def hangup(signum, frame):
            # D121 (2026-11-15): a closed terminal killed a supervisor through SIGHUP; its
            # driver (own session) ran on unsupervised and held the root. Losing the terminal
            # is not an operator stop: record it, stop writing to it, keep supervising.
            record(self.root, "hangup", note="terminal lost; supervision continues")
            self.detach_output()

        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGHUP, hangup)

    def detach_output(self):
        try:
            fd = os.open(os.devnull, os.O_RDWR)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.close(fd)
        except OSError:
            pass

    # -- one driver process

    def command(self, remaining: int) -> list:
        return [self.python, "-m", "pipeline_agents.engineering.driver", "run", str(self.root),
                "--seconds", str(remaining), *self.run_args]

    def env(self, code: str | None) -> dict:
        env = dict(os.environ, PYTHONUNBUFFERED="1")  # the log shows progress as it happens
        # the driver stops itself if this supervisor dies (deadlines.Watchdog): a driver in its
        # own session would otherwise run on unsupervised, holding the run root
        env["PIPELINE_SUPERVISOR_PID"] = str(os.getpid())
        if code:
            env["PYTHONPATH"] = str(Path(code) / "src")
        return env

    def wait_for_pool(self, deadline) -> bool:
        if self.pool_ready is None:
            return True
        waited = 0.0
        while not self.pool_ready():
            if self.stop_requested or waited >= self.pool_wait or time.monotonic() >= deadline:
                return False
            if waited == 0:
                record(self.root, "pool_wait", limit=self.pool_wait)
            self.sleep(self.poll)
            waited += self.poll
        if waited:
            record(self.root, "pool_ready", waited=round(waited, 1))
        return True

    def start(self, attempt: int, remaining: int, code: str | None):
        log = self.root / "runtime" / f"supervised-{self.started}-{attempt:02d}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("w")
        self.child = subprocess.Popen(self.command(remaining), stdout=handle,
                                      stderr=subprocess.STDOUT, env=self.env(code),
                                      start_new_session=True)  # fmt: skip
        handle.close()
        record(self.root, "start", attempt=attempt, pid=self.child.pid, seconds=remaining,
               code=code or "(installed)", log=log.name)
        return log

    def watch(self, code: str | None) -> tuple[int | None, bool, str]:
        """Wait for the child. Returns (exit code, whether we sent SIGTERM, why)."""
        sent, why = False, ""
        while True:
            code_now = self.child.poll()
            if code_now is not None:
                return code_now, sent, why
            if self.stop_requested and not sent:
                sent, why = True, "operator"
                self.child.send_signal(signal.SIGTERM)
            elif self.pin is not None and not sent and _pin(self.pin) not in (None, code):
                sent, why = True, "reload"
                self.child.send_signal(signal.SIGTERM)
            self.sleep(self.poll)

    # -- the supervision

    def run(self) -> dict:
        from ..scheduler import write_stop_marker

        deadline = time.monotonic() + self.seconds
        attempt, restarts, quick = 0, 0, 0
        restart_times = []  # D169: monotonic times of crash restarts
        record(self.root, "supervise", seconds=self.seconds, max_restarts=self.max_restarts,
               restart_window=self.restart_window,
               pin=str(self.pin) if self.pin else None, run_args=self.run_args)  # fmt: skip
        outcome = "deadline"
        while not self.stop_requested:
            remaining = int(deadline - time.monotonic())
            if remaining < 60:
                outcome = "deadline"
                break
            if not self.wait_for_pool(deadline):
                outcome = "stopped" if self.stop_requested else "pool_unavailable"
                break
            # D162: the time left after the pool wait, not before it (live 2026-11-17: a
            # driver started after a 415 s wait was given the full time again)
            remaining = int(deadline - time.monotonic())
            if remaining < 60:
                outcome = "deadline"
                break
            code = _pin(self.pin)
            attempt += 1
            started = time.monotonic()
            log = self.start(attempt, remaining, code)
            exit_code, sent, why = self.watch(code)
            kind = classify_exit(exit_code, sent)
            lived = round(time.monotonic() - started, 1)
            if why == "reload":
                # the driver wrote an operator_stop marker on our SIGTERM: relabel it so its
                # interruptions are recorded as a supervised reload (still uncharged, D93)
                write_stop_marker(self.root / "runtime", signal.SIGTERM, "supervised_reload")
                record(self.root, "reload", attempt=attempt, exit=exit_code, lived=lived,
                       code=_pin(self.pin))  # fmt: skip
                continue
            if kind == "finished":
                record(self.root, "finished", attempt=attempt, lived=lived)
                outcome = "finished"
                break
            if kind == "stopped":
                record(self.root, "stopped", attempt=attempt, lived=lived,
                       by="supervisor" if (sent or self.stop_requested)
                       else "another process")  # fmt: skip
                outcome = "stopped"
                break
            if kind == "drain":
                # D214: the pool was drained for a planned stop (a window); wait while the drain
                # lasts or the pool is down, then continue. An abandoned drain (the pool kept
                # running) resumes the driver at once; a window means a new pool afterwards.
                record(self.root, "pool_drain_wait", attempt=attempt)
                waited = 0.0
                while not self.stop_requested and time.monotonic() < deadline - 60:
                    if not self.draining() and self.pool_ready and self.pool_ready():
                        break
                    if waited >= self.pool_wait + 3 * 3600:
                        break
                    self.sleep(self.poll)
                    waited += self.poll
                else:
                    outcome = "stopped" if self.stop_requested else "deadline"
                    break
                if self.draining() or not (self.pool_ready and self.pool_ready()):
                    outcome = "pool_unavailable"
                    record(self.root, "gave_up", reason="the pool did not return after a drain")
                    break
                record(self.root, "pool_drain_resumed", attempt=attempt, waited=round(waited, 1))
                continue
            if kind == "pool":
                # D166: the driver finished its work before the pool's own end; wait (bounded)
                # for the next pool (a new deadline) and continue: not a crash, not the end
                old = self.pool_deadline() if self.pool_deadline else None
                limit = self.pool_wait + max(0.0, (old or time.time()) - time.time())
                record(self.root, "pool_rotation_wait", attempt=attempt, limit=round(limit))
                waited = 0.0
                while not self.stop_requested and time.monotonic() < deadline - 60:
                    now_deadline = self.pool_deadline() if self.pool_deadline else None
                    if self.pool_ready and self.pool_ready() and now_deadline != old:
                        break
                    if waited >= limit:
                        break
                    self.sleep(self.poll)
                    waited += self.poll
                else:
                    outcome = "stopped" if self.stop_requested else "deadline"
                    break
                if waited >= limit:
                    outcome = "pool_unavailable"
                    record(self.root, "gave_up", reason="no new pool after the last one ended")
                    break
                record(self.root, "pool_rotated", attempt=attempt, waited=round(waited, 1))
                continue
            if kind == "busy":
                # another driver holds the root (for example one whose supervisor died):
                # wait for it to finish, then continue supervising (idempotent restarts)
                record(self.root, "busy_wait", attempt=attempt, detail=_tail(log, 300))
                while not self.stop_requested and time.monotonic() < deadline - 60:
                    if root_free(self.root):
                        break
                    self.sleep(self.poll)
                else:
                    outcome = "stopped" if self.stop_requested else "busy"
                    break
                record(self.root, "root_free", attempt=attempt)
                continue
            quick = quick + 1 if lived < LOOP_SECONDS else 0
            record(self.root, "crash", attempt=attempt, exit=exit_code, lived=lived,
                   detail=_tail(log, 2500))  # fmt: skip
            if quick >= LOOP_CRASHES:
                outcome = "crash_loop"
                record(self.root, "gave_up", reason=f"{quick} crashes within {LOOP_SECONDS} s "
                                                    "of starting")  # fmt: skip
                break
            recent = [t for t in restart_times if time.monotonic() - t < self.restart_window]
            if len(recent) >= self.max_restarts:
                outcome = "restart_limit"
                window = f"{self.restart_window / 3600:g} h"
                record(self.root, "gave_up",
                       reason=f"restart limit {self.max_restarts} within {window}")
                break
            delay = self.backoff[min(len(recent), len(self.backoff) - 1)]
            restarts += 1
            restart_times.append(time.monotonic())
            record(self.root, "restart", attempt=attempt + 1, after=delay)
            waited = 0.0
            while waited < delay and not self.stop_requested:
                self.sleep(self.poll)
                waited += self.poll
        summary = {"outcome": outcome, "starts": attempt, "restarts": restarts}
        record(self.root, "supervision_ended", **summary)
        atomic_json(self.root / "runtime" / "supervision.json", summary)
        return summary
