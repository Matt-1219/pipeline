"""Unattended sessions (D166): one owner for a bounded unattended window.

Until now an overnight run was a set of independent processes started by hand: a pool host
with its own deadline, one supervisor per run root with another, a metrics sampler with a
third. They drifted apart: on 2026-11-17 the pool stopped at 11:34 under a driver that ran
until 12:27, and an operator had to remember which tmux window ended when.

``driver session --until TIME ROOT [ROOT ...]`` owns them all for one window:

1. **Preflight.** Every root has its configuration and a code pin whose worktree links the
   shared ``runs``; no driver holds a root; no pool is running (a pool owned by someone else
   is not taken over); enough memory and disk. A session longer than LONG_SESSION_HOURS needs
   ``--authorization TEXT`` (recorded): multi-day runs need a separately approved scope.
2. **Pool.** The pool host starts with the session's lifetime (at most the pool's 12-hour
   bound) and is ready when its record says so and every server answers ``/health``. A pool
   that dies early is restarted (bounded, MAX_POOL_RESTARTS); a pool that reaches its own
   deadline before the session ends is replaced (rotation, not counted): drivers stopped
   dispatching in time for it (D162) and their supervisors wait for the next pool (D166).
3. **Supervisors and monitor.** One ``driver supervise`` per root (pinned code, the session's
   soft deadline and finishing time) and the bounded ``driver monitor``.
4. **Maintenance.** A server whose slot keeps processing without decoding a token for
   STALL_RESTART_SECONDS (``monitor.model_health``: slow is not stalled) gets the pool
   restarted cleanly: the supervisors are stopped first (requested stops, uncharged), then the
   pool, then both are started again (bounded with the pool restarts). D169: restart bounds
   hold within any 12-hour window, and a supervisor that gave up waiting for a pool is started
   again (bounded) once the session has one.
5. **End.** At the soft deadline the drivers stop dispatching and finish what is in flight;
   when every supervisor has ended (or HARD_MARGIN after the finishing time, when the rest
   are asked to stop: uncharged operator stops), the monitor and then the pool are stopped,
   and ``summary.md`` is written. SIGTERM or a ``STOP`` file in the session folder ends the
   session the same way, at once.

Records: ``runs/sessions/<id>/events.jsonl`` and ``session.json`` (state, pids, counters).
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from ..durable import atomic_json
from . import poollease

MAX_POOL_SECONDS = 12 * 3600  # pool_runtime.MAX_DEADLINE
MAX_POOL_RESTARTS = 3  # D169: within any RESTART_WINDOW
RESTART_WINDOW = 12 * 3600
# D169: a supervisor that ended because no pool came back in time (outcome pool_unavailable)
# is started again once the session has a ready pool, at most MAX_REVIVALS per root within
# RESTART_WINDOW. Other outcomes are not revived: a crash loop or a spent restart bound is a
# defect for the operator, and a deadline or a stop is the end the session asked for.
REVIVABLE = ("pool_unavailable",)
MAX_REVIVALS = 3
POOL_READY_SECONDS = 900
HARD_MARGIN = 900  # after the finishing time, remaining supervisors are asked to stop
STALL_RESTART_SECONDS = 1200  # a model server busy without decode progress this long
MAX_LOOP_ERRORS = 10  # consecutive unexpected errors in the session loop before it ends
# D173: automatic queue supply from the reserve of validated goals. A round every SUPPLY_EVERY;
# none within SUPPLY_CUTOFF of the soft deadline (a new objective takes 40-80 minutes from
# admission to verification when a 27B slot is free: one admitted later would only be cut).
SUPPLY_EVERY = 300
SUPPLY_CUTOFF = 5400
# D177: automatic generation rounds (``driver goalgen auto``), at most one at a time, for a
# root short of supply whose driver is idle (its share of the 27B is unused: backpressure),
# none within GENERATE_CUTOFF of the soft deadline (a round takes about an hour, its goal
# about another hour to verify).
GENERATE_EVERY = 600
# D253 (live 11-23): evaluations of flagged runs do not spend ``--generate`` (the automatic
# rounds' budget); each run is evaluated at most this many times per session (a loop guard, A40)
MAX_EVALUATIONS_PER_RUN = 3
GENERATE_CUTOFF = 3 * 3600
MAX_GENERATORS = 2  # generation processes at a time (each holds at most one 27B stream)
STOP_GRACE = 300
LONG_SESSION_HOURS = 16
MIN_AVAILABLE_GIB = 60
MIN_DISK_GIB = 20
# 2026-11-19: strategic windows. With --strategic H the session itself starts a bounded Flash
# Next window when the program needs a decision (messages for Flash, a ready, finished or
# blocked milestone, no active initiative, or H hours since the last window) and every root is
# quiet; the pool is stopped for it (Flash and the pool cannot be resident together) and
# started again after it. Only under the recorded supervisor authorization
# (strategy/authority.py: expiring, capped); without it the session records why and goes on.
STRATEGIC_CHECK_EVERY = 300
STRATEGIC_MIN_GAP = 5400  # seconds between two windows
STRATEGIC_CUTOFF = 3 * 3600  # no window this close to the end: its packages need the time
WINDOW_TIMEOUT = 4200  # the window's own loop ends by 2,700 s; Flash's guard at 3,600 s
# D200 (2026-11-20): reading blocks inside a session. With --study H, when pages are queued for
# study, every root is quiet and no strategic window is due, the session stops the pool and runs
# one bounded reading block (strategy.study.run_block, the readers of models.PAGE_READERS); if
# it read a page, a supervisor-initiated research window follows (Flash explains the pages one
# at a time, D196), then the pool is started again. At most one block every H hours.
STUDY_BLOCK_SECONDS = 2400
STUDY_BLOCK_PAGES = 8
STUDY_CUTOFF = 2 * 3600
# D204 (2026-11-21): a planned pool stop (strategic window, reading block, early rotation) first
# drains the pool (``poollease``): new model work is refused, work holding a lease finishes. A
# drain that does not complete within DRAIN_MAX_SECONDS is abandoned (recorded, retried after
# DRAIN_RETRY_SECONDS): work is never killed to open a window.
DRAIN_MAX_SECONDS = 3000  # > scheduler.POOL_DRAIN_SECONDS: in-flight units can finish
DRAIN_RETRY_SECONDS = 1800


class Session:
    def __init__(self, main: Path, roots, until: float, finish=3000, run_args=(),
                 topology="", authorization="", python=sys.executable, poll=30.0,
                 sleep=time.sleep, pool_state: Path | None = None,
                 sessions: Path | None = None, monitor=True, supply_low=None,
                 pool_seconds=MAX_POOL_SECONDS, generate=0, strategic=0.0,
                 study=0.0):  # fmt: skip
        self.main = Path(main).resolve()
        self.roots = [Path(r).resolve() for r in roots]
        self.until, self.finish = float(until), int(finish)
        self.run_args, self.topology = list(run_args), topology
        self.authorization, self.python = authorization, python
        self.poll, self.sleep, self.with_monitor = poll, sleep, monitor
        self.pool_state = Path(pool_state or self.main / "runs" / "pool-host")
        self.started = time.time()
        sid = time.strftime("%Y%m%dT%H%M%S", time.localtime(self.started))
        self.dir = Path(sessions or self.main / "runs" / "sessions") / sid
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pool, self.monitor, self.supervisors = None, None, {}
        self.pool_restarts, self.pool_starts, self.stop_reason = 0, 0, None
        self.ended = set()
        self.state = "starting"
        self.health = self._model_health  # overridable in tests
        self.pool_started_at = 0.0
        self.loop_errors = 0
        self.restart_window = RESTART_WINDOW
        self.pool_restart_times = []  # D169
        self.revivals = {}  # D169: root -> times
        self.supply_low = supply_low  # D173: None = no automatic admission
        self.supplied_at = 0.0
        self.admissions = 0
        self.generate_max, self.generations = int(generate), 0  # D177
        self.generated_at, self.generators = 0.0, {}  # D177: process -> what it works on
        self.evaluations: dict[str, int] = {}  # D253: run -> evaluation rounds this session
        # D173: an operator may bound the first pool's lifetime below the 12-hour maximum (a
        # rotation then happens inside the window, as it must on any longer run)
        self.pool_seconds = min(int(pool_seconds), MAX_POOL_SECONDS)
        self.strategic = float(strategic)  # hours between scheduled reviews; 0: no windows
        self.window_proc, self.window_started, self.windows = None, 0.0, 0
        self.strategic_checked, self.last_window_at, self.strategic_problem = 0.0, 0.0, None
        self.study = float(study)  # D200: hours between reading blocks; 0: none
        self.window_kind, self.last_block_at = "strategic", 0.0
        self.drain_pending = None  # D204: {"kind", "reason", "since"} while a drain runs
        self.drain_abandoned_at = 0.0

    # ---- records

    def record(self, event, **data):
        line = json.dumps({"time": round(time.time(), 1), "event": event, **data})
        with (self.dir / "events.jsonl").open("a") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.save()

    def save(self):
        atomic_json(self.dir / "session.json", {
            "state": self.state, "pid": os.getpid(), "started": self.started,
            "until": self.until,
            "finish": self.finish, "roots": [str(r) for r in self.roots],
            "pool_pid": self.pool.pid if self.pool else None,
            "pool_starts": self.pool_starts, "pool_restarts": self.pool_restarts,
            "revivals": {r.name: len(t) for r, t in self.revivals.items()},
            "supervisors": {r.name: p.pid for r, p in self.supervisors.items()},
            "stop_reason": self.stop_reason, "authorization": self.authorization,
            "supply_low": self.supply_low, "admissions": self.admissions,
            "generations": self.generations, "generate_max": self.generate_max,
            "evaluations": dict(self.evaluations),
            "generators": {str(p.pid): w for p, w in self.generators.items()},
            "pool_seconds": self.pool_seconds, "updated": time.time()})

    # ---- commands (overridable in tests)

    def pool_command(self, seconds):
        return [self.python, "-m", "pipeline_agents.pool_host", str(self.pool_state), self.topology,
                str(int(seconds))]

    def monitor_command(self, seconds):
        return [self.python, "-m", "pipeline_agents.engineering.driver", "monitor", "--seconds",
                str(int(seconds)), "--out", str(self.main / "runs" / "monitor"), "--pool",
                str(self.pool_state)]

    def supervisor_command(self, root, seconds):
        return [self.python, "-m", "pipeline_agents.engineering.driver", "supervise", str(root),
                "--seconds", str(int(seconds)), "--pin", str(root / "runtime" / "code-pin"),
                "--finish-seconds", str(self.finish), *self.run_args]

    def supervisor_env(self, root):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        code = _pinned(root)
        if code:
            env["PYTHONPATH"] = str(Path(code) / "src")
        return env

    def _spawn(self, name, command, env=None):
        log = (self.dir / f"{name}.log").open("a")
        try:
            return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                    cwd=self.main, env=env, start_new_session=True)
        finally:
            log.close()

    # ---- preflight

    def preflight(self) -> list[str]:
        from .supervise import root_free

        problems = []
        hours = (self.until - time.time()) / 3600
        if hours < 0.25:
            problems.append("the session would end in less than 15 minutes")
        if hours > LONG_SESSION_HOURS and len(self.authorization.strip()) < 20:
            problems.append(f"a session longer than {LONG_SESSION_HOURS} h needs "
                            "--authorization (a separately approved scope)")
        for root in self.roots:
            if not (root / "engineering.json").exists():
                problems.append(f"{root.name}: not a run root")
                continue
            code = _pinned(root)
            if code is None or not (Path(code) / "src").is_dir():
                problems.append(f"{root.name}: no code pin (driver pin COMMIT ROOT)")
            elif not (Path(code) / "runs").exists():
                problems.append(f"{root.name}: pin {code} has no runs link")
            if not root_free(root):
                problems.append(f"{root.name}: a driver holds the root")
        from ..config import CONFIG

        if CONFIG["pool"]["mode"] == "managed":
            from ..flash_qualification import SERVER

            if not Path(SERVER).exists():
                problems.append(f"no llama-server at {SERVER} (paths.llama_server)")
        record = _pool_record(self.pool_state)
        if record and record.get("state") in ("starting", "ready") and _alive(record.get("pid")):
            problems.append("a pool host is already running (stop it, or let it end, first)")
        avail = _available_gib()
        if avail is not None and avail < MIN_AVAILABLE_GIB:
            problems.append(f"only {avail:.0f} GiB of memory available")
        free = shutil.disk_usage(self.main).free / 2**30
        if free < MIN_DISK_GIB:
            problems.append(f"only {free:.0f} GiB of disk free")
        return problems

    # ---- pool

    def start_pool(self):
        # D173: --pool-hours bounds the first pool only (one rotation inside the window, under
        # whatever is in flight then); later pools live as long as the window needs (<= 12 h)
        bound = self.pool_seconds if self.pool_starts == 0 else MAX_POOL_SECONDS
        seconds = min(bound, self.until + self.finish + 600 - time.time())
        self.pool = self._spawn("pool", self.pool_command(max(60, seconds)))
        self.pool_starts += 1
        self.pool_started_at = time.time()
        poollease.end_drain(self.pool_state)  # D204: a new pool takes work again
        self.record("pool_started", pid=self.pool.pid, seconds=round(seconds))

    def pool_ready(self, timeout=POOL_READY_SECONDS) -> bool:
        waited, step = 0.0, min(self.poll, 5.0)
        while waited < timeout and not self.stop_reason:
            record = _pool_record(self.pool_state)
            if self.pool is not None and self.pool.poll() is not None:
                return False
            if record and record.get("state") == "failed":
                return False
            if record and record.get("state") == "ready" and _servers_healthy(
                    record, self.pool_state):  # fmt: skip
                self.record("pool_ready", waited=round(waited, 1))
                return True
            self.sleep(step)
            waited += step
        return False

    def stop_pool(self):
        if self.pool is None:
            return
        (self.pool_state / "STOP").write_text("session end")
        try:
            self.pool.wait(timeout=180)
        except subprocess.TimeoutExpired:
            self.pool.send_signal(signal.SIGTERM)
            try:
                self.pool.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.pool.kill()
        self.record("pool_stopped", exit=self.pool.returncode)

    # ---- run

    def install(self):
        def stop(signum, frame):
            self.stop_reason = self.stop_reason or f"signal {signum}"

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGHUP, lambda s, f: None)  # a closed terminal is not a stop

    def run(self) -> dict:
        self.record("session", until=self.until, finish=self.finish,
                    roots=[r.name for r in self.roots], authorization=self.authorization)
        problems = self.preflight()
        if problems:
            self.state = "refused"
            self.record("refused", problems=problems)
            return {"state": "refused", "problems": problems}
        self.state = "running"
        self.start_pool()
        while not self.pool_ready():
            if self.stop_reason or not self._restart_pool("not ready"):
                return self._end("the pool never became ready")
        if self.with_monitor:
            self.monitor = self._spawn("monitor", self.monitor_command(
                self.until + self.finish + HARD_MARGIN + 600 - time.time()))
        for root in self.roots:
            self.supervisors[root] = self._spawn(
                f"supervise-{root.name}", self.supervisor_command(root, self.until - time.time()),
                env=self.supervisor_env(root))  # fmt: skip
            self.record("supervisor_started", root=root.name, pid=self.supervisors[root].pid)
        asked = None
        while True:
            now = time.time()
            if (self.dir / "STOP").exists() and not self.stop_reason:
                self.stop_reason = "STOP file"
            if not self.stop_reason and self.disk_free_gib() < MIN_DISK_GIB / 2:
                # resource limit (D166): end the window before the disk fills; work in flight
                # stops as an operator stop would (uncharged) and resumes in the next session
                self.stop_reason = f"disk: less than {MIN_DISK_GIB / 2:.0f} GiB free"
            if self.stop_reason and asked is None:
                asked = self._ask_supervisors_to_stop(self.stop_reason)
            for root, proc in self.supervisors.items():
                if proc.poll() is not None and root not in self.ended:
                    self.ended.add(root)
                    self.record("supervisor_ended", root=root.name, exit=proc.returncode,
                                outcome=_supervision_outcome(root))  # fmt: skip
            if not self.stop_reason and asked is None:
                if self.window_proc is None:  # the pool is down for a strategic window
                    self._revive()
                    self._supply(now)
                    self._generate(now)
                self._strategic(now)
            # from the pass above, not a second poll (2026-11-19: a supervisor that exited
            # between the two polls was neither recorded as ended nor revived, and the session
            # ended at once; test_unattended failed 3 times in 15 runs on this race)
            running = [r for r in self.supervisors if r not in self.ended]
            if not running and not (self._revivable() and not self.stop_reason and asked is None):
                break
            if asked is None and now > self.until + self.finish + HARD_MARGIN:
                asked = self._ask_supervisors_to_stop("past the finishing time")
            if asked is not None and now - asked > STOP_GRACE:
                for root in running:
                    self.supervisors[root].kill()
                    self.record("supervisor_killed", root=root.name)
            try:
                if self.pool is not None and self.pool.poll() is not None and not self.stop_reason:
                    self._pool_ended()
                elif self.pool is not None and not self.stop_reason and asked is None:
                    stuck = [n for n, h in self.health().items() if h == "unresponsive"]
                    if stuck and not self._maintenance(f"unresponsive: {', '.join(stuck)}"):
                        asked = self._ask_supervisors_to_stop("the pool cannot be kept running")
                        self.stop_reason = "pool failures"
                    elif not stuck and self._drained_for_rotation():
                        self.record("pool_rotation_early")
                        self.stop_pool()
                        self.start_pool()
                        self.pool_ready()
                self.save()
                self.loop_errors = 0
            except Exception as exc:  # noqa: BLE001 - the owner of the window must not die
                self.loop_errors += 1
                self.record("loop_error", error=f"{type(exc).__name__}: {exc}"[:300],
                            consecutive=self.loop_errors)  # fmt: skip
                if self.loop_errors >= MAX_LOOP_ERRORS and not self.stop_reason:
                    self.stop_reason = "repeated session errors"
            self.sleep(self.poll)
        return self._end(self.stop_reason or "every supervision ended")

    def _supply(self, now):
        """D173: one admission round from the reserve, when due and not near the end."""
        if self.supply_low is None or now - self.supplied_at < SUPPLY_EVERY:
            return
        self.supplied_at = now
        if now > self.until - SUPPLY_CUTOFF:
            return
        from . import supply

        try:
            admitted = supply.replenish(self.main, self.roots, low=self.supply_low)
        except Exception as exc:  # noqa: BLE001 - supply failing must not end the window
            self.record("supply_error", error=f"{type(exc).__name__}: {exc}"[:300])
            return
        for a in admitted:
            self.admissions += 1
            self.record("goal_admitted", root=a["root"], key=a["key"],
                        provenance=a["provenance"])  # fmt: skip

    def generator_command(self, target=None, run=None):
        what = ["--run", str(run)] if run else ["--target", str(target)]
        return [self.python, "-m", "pipeline_agents.engineering.driver", "goalgen", "auto",
                *[str(r) for r in self.roots], *what]

    def _generate(self, now):
        """D177: evaluate flagged proposal runs, and start automatic generation rounds for idle
        roots short of supply; at most MAX_GENERATORS at a time, GENERATE_EVERY apart."""
        if not self.generate_max or now - self.generated_at < GENERATE_EVERY:
            return
        if self.drain_pending is not None or poollease.draining(self.pool_state):
            return  # D204: no new 27B work while the pool drains
        self.generated_at = now
        for proc, what in list(self.generators.items()):
            if proc.poll() is not None:
                self.record("generation_ended", work=what, exit=proc.returncode)
                del self.generators[proc]
        if now > self.until - GENERATE_CUTOFF:
            return
        if self.pool is None or self.pool.poll() is not None or not self._pool_is_ready():
            return
        from . import autogen
        from .monitor import read_heartbeat

        # backpressure (live 2026-11-18: two rounds beside one planner, 27B requests deferred
        # 63%): development first; a second round only while every root is idle, and no new
        # round while a root is planning
        phases = [str((read_heartbeat(r) or {}).get("phase") or "") for r in self.roots]
        limit = MAX_GENERATORS if all(p == "idle" for p in phases) else 1
        if len(self.generators) >= limit or any(p.startswith("planning") for p in phases):
            return

        busy = set(self.generators.values())
        base = self.main / "runs" / "goalgen"
        idle_any = any((read_heartbeat(r) or {}).get("phase") == "idle" for r in self.roots)
        runs = [str(r.relative_to(base)) for r in autogen.pending(self.main)]
        runs = [r for r in runs if f"run:{r}" not in busy
                and self.evaluations.get(r, 0) < MAX_EVALUATIONS_PER_RUN]  # fmt: skip
        if runs and idle_any:
            what, command = f"run:{runs[0]}", self.generator_command(run=runs[0])
            env_root = self.roots[0]
            self.evaluations[runs[0]] = self.evaluations.get(runs[0], 0) + 1
            rounds = sum(self.evaluations.values()) + self.generations
            proc = self._spawn(f"generate-{rounds}", command, env=self.supervisor_env(env_root))
            self.generators[proc] = what
            self.record("generation_started", work=what, pid=proc.pid, round=rounds,
                        evaluation=self.evaluations[runs[0]])
            return
        if self.generations >= self.generate_max:
            return
        if self.strategic:
            # 2026-11-19: with strategic windows, supply comes from Flash's work packages (and
            # flagged runs); no automatic 27B rounds of unrelated goals (Section XIII)
            return
        else:
            idle = [r for r in autogen.due(self.main, self.roots)
                    if (read_heartbeat(r) or {}).get("phase") == "idle"
                    and f"root:{r.name}" not in busy]
            if not idle:
                return
            what, command, env_root = f"root:{idle[0].name}", self.generator_command(idle[0]), \
                idle[0]
        self.generations += 1
        rounds = sum(self.evaluations.values()) + self.generations
        proc = self._spawn(f"generate-{rounds}", command, env=self.supervisor_env(env_root))
        self.generators[proc] = what
        self.record("generation_started", work=what, pid=proc.pid, round=rounds)

    # ---- strategic windows (2026-11-19)

    def window_command(self, reason):
        return [self.python, "-m", "pipeline_agents.engineering.driver", "strategy", "window",
                "--initiator", "supervisor", "--trigger", reason, *[str(r) for r in self.roots]]

    def _strategic(self, now):
        if self.window_proc is not None:
            code = self.window_proc.poll()
            if code is None:
                if now - self.window_started > WINDOW_TIMEOUT:
                    self.record("strategic_window_timeout")
                    self._stop_window()
                return
            self._window_ended(code)
            return
        if self.drain_pending is not None:
            self._drain_step(now)
            return
        if not (self.strategic or self.study) or now - self.strategic_checked < \
                STRATEGIC_CHECK_EVERY:
            return
        if now - self.drain_abandoned_at < DRAIN_RETRY_SECONDS:
            return
        self.strategic_checked = now
        try:
            reason = self._strategic_due(now) if self.strategic else None
            if reason:
                self._begin_drain("strategic", reason)
                return
            reason = self._study_due(now) if self.study else None
        except Exception as exc:  # noqa: BLE001 - a strategy failure must not end the window
            self.record("strategic_error", error=f"{type(exc).__name__}: {exc}"[:300])
            return
        if reason:
            self._begin_drain("study", reason)

    # ---- drains before a planned pool stop (D204)

    def _begin_drain(self, kind, reason):
        poollease.begin_drain(self.pool_state, f"{kind}: {reason}")
        self.drain_pending = {"kind": kind, "reason": reason, "since": time.time()}
        live = poollease.active(self.pool_state)
        if live:
            self.record("pool_drain_wait", kind=kind,
                        leases=[lease.get("what") for lease in live][:8])
        self._drain_step(time.time())

    def _drain_step(self, now):
        pending = self.drain_pending
        live = poollease.active(self.pool_state)
        rounds = [w for proc, w in self.generators.items() if proc.poll() is None]
        if not live and rounds:
            # D240 (live 11-21: a drain waited 50 min for a 2.5 h evaluation round, then gave
            # up, with dispatch held on every root): once no lease remains, a running round is
            # stopped (its evaluations resume from their checkpoints after the window)
            self._stop_generator()
            for what in rounds:  # D253 amendment: a round the drain stopped is not charged
                run = what[len("run:"):] if what.startswith("run:") else None
                if run and self.evaluations.get(run):
                    self.evaluations[run] -= 1
            self.record("generation_stopped_for_drain", kind=pending["kind"], rounds=rounds[:4])
        if live and now - pending["since"] < DRAIN_MAX_SECONDS:
            return
        self.drain_pending = None
        if live:
            poollease.end_drain(self.pool_state)
            self.drain_abandoned_at = now
            self.record("pool_drain_abandoned", kind=pending["kind"],
                        seconds=round(now - pending["since"]),
                        leases=[lease.get("what") for lease in live][:8])  # fmt: skip
            return
        self.record("pool_drained", kind=pending["kind"], seconds=round(now - pending["since"]))
        if pending["kind"] == "strategic":
            self._start_window(pending["reason"])
        else:
            self._start_block(pending["reason"])

    # ---- reading blocks and research windows (D200)

    def block_command(self):
        return [self.python, "-m", "pipeline_agents.engineering.driver", "strategy", "study-block",
                "--seconds", str(STUDY_BLOCK_SECONDS), "--limit", str(STUDY_BLOCK_PAGES)]

    def research_command(self, reason):
        return [*self.window_command(reason), "--kind", "research"]

    def _study_due(self, now) -> str | None:
        """Why a reading block is due now, or None (pages queued, roots quiet, time left)."""
        if now > self.until - STUDY_CUTOFF:
            return None
        if self.last_block_at and now - self.last_block_at < self.study * 3600:
            return None
        if any(p.poll() is None for p in self.generators):
            return None
        from ..strategy.study import Study
        from . import autogen, supply
        from .monitor import read_heartbeat

        if autogen.pending(self.main) or any(supply.reserved(self.main, r.name)
                                             for r in self.roots):  # fmt: skip
            return None  # flagged proposals and reserved goals need the pool first

        if any((read_heartbeat(r) or {}).get("phase") != "idle" for r in self.roots
               if r not in self.ended):  # fmt: skip
            return None
        study = Study()
        try:
            queued = study.queue("queued", 200)
        finally:
            study.store.close()
        if not queued:
            return None
        return f"{len(queued)} page(s) queued for study"

    def _start_block(self, reason):
        self.record("study_block_start", reason=reason)
        self.stop_pool()
        self.pool = None
        self.window_kind = "study"
        self.window_started = self.last_block_at = time.time()
        self.window_proc = self._spawn("study-block", self.block_command(),
                                       env=self.supervisor_env(self.roots[0]))  # fmt: skip

    def _block_ended(self, code) -> bool:
        """Record the block; start the research window when it read a page (True)."""
        from ..strategy import authority

        blocks = sorted((self.main / "runs" / "strategy" / "blocks").glob("*.json"))
        result = {}
        if blocks and blocks[-1].stat().st_mtime >= self.window_started - 1:
            result = json.loads(blocks[-1].read_text())
        pages = int(result.get("pages") or 0)
        self.record("study_block_end", exit=code, pages=pages, block=blocks[-1].name if result
                    else None, seconds=round(time.time() - self.window_started))  # fmt: skip
        self.window_proc = None
        problem = authority.problem("supervisor")
        if not pages or problem or self.stop_reason or time.time() > self.until - 3600:
            if pages and problem:
                self.record("research_window_not_authorized", problem=problem)
            return False
        reason = f"explain the {pages} page(s) read in the study block just ended"
        self.record("strategic_window_start", reason=reason, number=self.windows + 1,
                    kind="research")  # fmt: skip
        self.windows += 1
        self.window_kind = "research"
        self.window_started = self.last_window_at = time.time()
        self.window_proc = self._spawn(f"research-{self.windows}", self.research_command(reason),
                                       env=self.supervisor_env(self.roots[0]))  # fmt: skip
        return True

    def _strategic_due(self, now) -> str | None:
        """Why a window is due now, or None (also when the roots are not quiet)."""
        if now > self.until - STRATEGIC_CUTOFF:
            return None
        if self.last_window_at and now - self.last_window_at < STRATEGIC_MIN_GAP:
            return None
        from ..strategy import authority, messages, registry
        from ..strategy.store import StrategyStore
        from . import autogen, supply
        from .monitor import read_heartbeat

        problem = authority.problem("supervisor")
        if problem:
            if problem != self.strategic_problem:
                self.record("strategic_not_authorized", problem=problem)
                self.strategic_problem = problem
            return None
        since = now - (self.last_window_at or self.started)
        urgent = urgent_window(self._oldest_flash_message_age(now), since, self.strategic)
        if not urgent and any(p.poll() is None for p in self.generators):
            return None
        phases = {r: (read_heartbeat(r) or {}).get("phase") for r in self.roots
                  if r not in self.ended}  # fmt: skip
        busy = [r.name for r, ph in phases.items() if ph != "idle"]
        if not urgent and (autogen.pending(self.main) or any(
                supply.reserved(self.main, r.name) for r in self.roots)):  # fmt: skip
            return None  # flagged proposals and reserved goals need the pool first (D233:
            # unless Flash's messages have waited too long or the window is overdue)
        store = StrategyStore()
        try:
            changes = registry.sync(store, self.main, self.roots)
            messages.ingest(store, self.roots)
            messages.settle(store, self.roots)
            reasons = []
            inbox = store.inbox("flash")
            if inbox:
                reasons.append(f"{len(inbox)} open message(s) for Flash")
            ready = store.ready_milestones()
            if ready:
                reasons.append("ready milestone(s): " + ", ".join(m["id"] for m in ready[:4]))
            blocked = [m["id"] for m in store.milestones() if m["status"] == "blocked"
                       and m["updated"] > self.last_window_at]  # fmt: skip
            if blocked:
                reasons.append("blocked milestone(s): " + ", ".join(blocked[:4]))
            done = changes.get("milestones_done") or []
            if done:
                reasons.append("milestone(s) completed: " + ", ".join(done[:4]))
            if not [i for i in store.rows("initiatives") if i["status"] in ("active",
                                                                             "blocked")]:
                reasons.append("no active initiative")
            starving = self._starving_roots(phases)
            if starving:  # D219: Flash directs supply (Section XIII); tell it who has none
                reasons.append("root(s) without work (no queued goal, no active objective, "
                               "nothing reserved): " + ", ".join(starving))
            scheduled = since >= self.strategic * 3600
            if scheduled:
                reasons.append(f"scheduled strategic review ({since / 3600:.1f} h)")
        finally:
            store.close()
        return window_policy(busy, len(phases), reasons, since, self.strategic, urgent=urgent)

    def _oldest_flash_message_age(self, now) -> float:
        """Seconds the oldest open message to Flash has waited (0 when none)."""
        from ..strategy.store import StrategyStore

        try:
            store = StrategyStore()
        except Exception:  # noqa: BLE001 - unknown is not urgent
            return 0.0
        try:
            created = [m["created"] for m in store.inbox("flash")]
        except Exception:  # noqa: BLE001
            return 0.0
        finally:
            store.close()
        return max((now - c for c in created), default=0.0)

    def _starving_roots(self, phases) -> list[str]:
        """D219: idle roots with nothing queued, active or reserved."""
        from . import supply
        from .parking import queue_view

        out = []
        for root, phase in phases.items():
            if phase != "idle":
                continue
            try:
                views = queue_view(root)
            except Exception:  # noqa: BLE001 - unknown is not starving
                continue
            busy = [v for v in views if v["state"] in ("queued", "planning", "running",
                                                         "waiting", "replanning")]
            if not busy and not supply.reserved(self.main, root.name):
                out.append(root.name)
        return out

    def _start_window(self, reason):
        self.record("strategic_window_start", reason=reason, number=self.windows + 1)
        self.stop_pool()
        self.pool = None
        self.windows += 1
        self.window_started = self.last_window_at = time.time()
        self.window_proc = self._spawn(f"strategic-{self.windows}", self.window_command(reason),
                                       env=self.supervisor_env(self.roots[0]))  # fmt: skip

    def _window_ended(self, code):
        from ..strategy.window import last_window

        if self.window_kind == "study" and self._block_ended(code):
            return  # the research window runs with the pool down; this is called again after
        if self.window_kind != "study":
            w = last_window() or {}
            self.record("strategic_window_end", exit=code, window=w.get("window"),
                        state=w.get("state"), packages=w.get("packages"),
                        resolved=w.get("resolved"), error=w.get("error"),
                        kind=self.window_kind,
                        seconds=round(time.time() - self.window_started))  # fmt: skip
        self.window_proc, self.window_kind = None, "strategic"
        if self.stop_reason or time.time() > self.until - 600:
            return
        self.start_pool()
        while not self.pool_ready():
            if self.stop_reason or not self._restart_pool("not ready after a strategic window"):
                self._ask_supervisors_to_stop("the pool cannot be kept running")
                self.stop_reason = "pool failures"
                return

    def _stop_window(self):
        if self.window_proc is None or self.window_proc.poll() is not None:
            return
        self.window_proc.send_signal(signal.SIGTERM)
        try:
            self.window_proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            self.window_proc.kill()
        self.record("strategic_window_stopped")

    def _stop_generator(self):
        for proc, what in self.generators.items():
            if proc.poll() is not None:
                continue
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
            self.record("generation_stopped", work=what)

    def _recent(self, times) -> list:
        now = time.time()
        return [t for t in times if now - t < self.restart_window]

    def _revive(self):
        """D169: start again a supervisor that ended for want of a pool, once a pool is ready."""
        for root in self._revivable():
            times = self.revivals.setdefault(root, [])
            if self.pool is None or self.pool.poll() is not None or not self._pool_is_ready():
                return
            times.append(time.time())
            self.ended.discard(root)
            self.supervisors[root] = self._spawn(
                f"supervise-{root.name}", self.supervisor_command(root, self.until - time.time()),
                env=self.supervisor_env(root))  # fmt: skip
            self.record("supervisor_revived", root=root.name, pid=self.supervisors[root].pid,
                        revivals=len(self._recent(times)))  # fmt: skip

    def _revivable(self) -> list:
        """Ended roots that _revive would start again once a pool is ready."""
        if time.time() > self.until - 1800:
            return []
        return [r for r in sorted(self.ended) if _supervision_outcome(r) in REVIVABLE
                and len(self._recent(self.revivals.get(r, []))) < MAX_REVIVALS]

    def _pool_is_ready(self) -> bool:
        record = _pool_record(self.pool_state) or {}
        return record.get("state") == "ready" and _servers_healthy(record, self.pool_state)

    def _drained_for_rotation(self) -> bool:
        """The pool ends within the finishing time and every root is either waiting for the
        next pool (its driver exited for it: D166) or idle with nothing in flight: rotate now
        instead of idling until the pool's own deadline (2026-11-17: about 50 minutes)."""
        from .monitor import read_heartbeat
        from .supervise import records

        record = _pool_record(self.pool_state) or {}
        deadline = record.get("deadline_at")
        if deadline is None or float(deadline) - time.time() > self.finish + 900:
            return False
        if time.time() > self.until - 1800:
            return False  # the session ends soon: no new pool
        if any(p.poll() is None for p in self.generators):
            return False  # D177: a generation round is mid-call; the pool's own end will do
        for root in self.roots:
            last = [r for r in records(root) if r.get("time", 0) >= self.pool_started_at]
            waiting = any(r.get("event") == "pool_rotation_wait" for r in last[-3:])
            beat = read_heartbeat(root) or {}
            if not waiting and beat.get("phase") != "idle":
                return False
        poollease.begin_drain(self.pool_state, "early rotation")  # D204
        if poollease.active(self.pool_state):
            poollease.end_drain(self.pool_state)
            return False
        return True

    def disk_free_gib(self) -> float:
        return shutil.disk_usage(self.main).free / 2**30

    def _model_health(self) -> dict:
        from .monitor import load_samples, model_health

        now = time.time()
        samples = load_samples(self.main / "runs" / "monitor", now - STALL_RESTART_SECONDS - 120)
        names = sorted({n for s in samples for n in s.get("servers", {})})
        return {n: model_health(samples, n, now, window=STALL_RESTART_SECONDS) for n in names}

    def _maintenance(self, why) -> bool:
        """Restart the pool under stopped supervisors (their interruptions are requested
        stops: uncharged), then start the supervisors again. False when the bound is spent."""
        if len(self._recent(self.pool_restart_times)) >= MAX_POOL_RESTARTS:
            self.record("pool_gave_up", why=why, restarts=self.pool_restarts)
            return False
        self.record("maintenance", why=why)
        self._ask_supervisors_to_stop(f"pool maintenance ({why})")
        waited = 0.0
        while any(p.poll() is None for p in self.supervisors.values()) and waited < STOP_GRACE:
            self.sleep(min(self.poll, 5.0))
            waited += min(self.poll, 5.0)
        for proc in self.supervisors.values():
            if proc.poll() is None:
                proc.kill()
        self.stop_pool()
        self.pool = None
        self.pool_restarts += 1
        self.pool_restart_times.append(time.time())
        self.start_pool()
        if not self.pool_ready():
            return False
        for root in self.roots:
            self.supervisors[root] = self._spawn(
                f"supervise-{root.name}", self.supervisor_command(root, self.until - time.time()),
                env=self.supervisor_env(root))  # fmt: skip
            self.ended.discard(root)
            self.record("supervisor_started", root=root.name, pid=self.supervisors[root].pid)
        return True

    def _ask_supervisors_to_stop(self, reason):
        for proc in self.supervisors.values():
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)  # forwarded to the driver: an operator stop
        self.record("stopping", reason=reason)
        return time.time()

    def _pool_ended(self):
        record = _pool_record(self.pool_state) or {}
        # a planned end is the pool's own deadline, as its host records it (state stopped,
        # final reason deadline); anything else before the deadline is a failure
        deadline = record.get("deadline_at")
        planned = (record.get("state") == "stopped"
                   and (record.get("final") or {}).get("reason") == "deadline") or (
            deadline is not None and time.time() >= float(deadline) - 60)  # fmt: skip
        if time.time() > self.until - 600:
            self.record("pool_ended", exit=self.pool.returncode, replaced=False,
                        reason="the session is ending")  # fmt: skip
            self.pool = None
            return
        if planned:  # rotation: the pool reached its own bound; supervisors wait for the next
            self.record("pool_rotation", exit=self.pool.returncode)
            self.start_pool()
            self.pool_ready()
            return
        if not self._restart_pool(f"exited {self.pool.returncode} before its deadline"):
            self._ask_supervisors_to_stop("the pool cannot be kept running")
            self.stop_reason = "pool failures"
        else:
            self.pool_ready()  # records pool_ready (live 2026-11-18: a restart left no record)

    def _restart_pool(self, why) -> bool:
        if len(self._recent(self.pool_restart_times)) >= MAX_POOL_RESTARTS:
            self.record("pool_gave_up", why=why, restarts=self.pool_restarts)
            return False
        self.pool_restarts += 1
        self.pool_restart_times.append(time.time())
        self.record("pool_restart", why=why, restarts=self.pool_restarts)
        if self.pool is not None and self.pool.poll() is None:
            self.stop_pool()
        self.sleep(min(60.0, self.poll * 2))
        self.start_pool()
        return True

    def _end(self, why):
        self.state = "ending"
        self.record("ending", why=why)
        self._stop_generator()  # D177: before the pool it uses
        self._stop_window()  # 2026-11-19: Flash stops under its own guard
        if self.monitor is not None and self.monitor.poll() is None:
            (self.main / "runs" / "monitor").mkdir(parents=True, exist_ok=True)
            (self.main / "runs" / "monitor" / "STOP").write_text("session end")
            try:
                self.monitor.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.monitor.kill()
        self.stop_pool()
        try:
            from .monitor import summary

            text = summary(self.roots, self.started, self.main / "runs" / "monitor")
            (self.dir / "summary.md").write_text(text)
        except Exception as exc:  # noqa: BLE001 - the summary is a report, not the session
            (self.dir / "summary.md").write_text(f"summary failed: {type(exc).__name__}: {exc}")
        self.state = "ended"
        self.record("ended", why=why, pool_starts=self.pool_starts,
                    pool_restarts=self.pool_restarts)  # fmt: skip
        return {"state": "ended", "why": why, "dir": str(self.dir),
                "pool_starts": self.pool_starts, "pool_restarts": self.pool_restarts}


def _pinned(root: Path) -> str | None:
    try:
        return (Path(root) / "runtime" / "code-pin").read_text().strip() or None
    except OSError:
        return None


def _pool_record(state: Path) -> dict | None:
    try:
        return json.loads((Path(state) / "pool.json").read_text())
    except (OSError, ValueError):
        return None


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return int(pid) > 0


def _available_gib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except (OSError, ValueError):
        return None
    return None


def _servers_healthy(record: dict, state: Path) -> bool:
    """Every server of a ready pool answers /health (loopback, the pool's key)."""
    ports = record.get("ports") or {}
    if not ports:
        return True
    try:
        key = (Path(state).parent / "pool" / "api-key").read_text().strip()
    except OSError:
        key = ""
    for port in ports.values():
        request = urllib.request.Request(f"http://127.0.0.1:{int(port)}/health",
                                         headers={"Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                if response.status != 200:
                    return False
        except OSError:
            return False
    return True


def _supervision_outcome(root: Path):
    try:
        return json.loads((Path(root) / "runtime" / "supervision.json").read_text()).get("outcome")
    except (OSError, ValueError):
        return None


FLASH_MESSAGE_WAIT = 2 * 3600  # D233: an open message to Flash older than this is urgent


def urgent_window(oldest_message_age, since, strategic_hours) -> bool:
    """D233 (live 11-21: Flash's open messages waited 6.5 h while a flagged evaluation kept
    failing and blocked every window): a window is urgent when a message to Flash has waited
    FLASH_MESSAGE_WAIT or no window has opened for twice the review interval."""
    return bool(oldest_message_age >= FLASH_MESSAGE_WAIT
                or (strategic_hours and since >= 2 * strategic_hours * 3600))


def window_policy(busy, roots, reasons, since, strategic_hours, urgent=False) -> str | None:
    """D214: whether a due strategic window opens now. With every root quiet, any reason does.
    A window may drain busy roots (``poollease``: in-flight work finishes, nothing new starts)
    when some root is starving (idle) and Flash has a decision to make, or when no window has
    opened for twice the review interval; a routine review alone waits for quiet. (2026-11-19/20:
    windows opened only when every root was idle, and idle roots waited hours for packages.)"""
    if not reasons:
        return None
    if busy:
        starving = len(busy) < roots
        substantive = [x for x in reasons if not x.startswith("scheduled strategic review")]
        overdue = since >= 2 * strategic_hours * 3600
        if not ((starving and substantive) or overdue or (urgent and substantive)):
            return None
        reasons = [*reasons, "draining busy root(s): " + ", ".join(busy)]
    return "; ".join(reasons)


def parse_until(text: str, now=None) -> float:
    """``HH:MM`` (the next such time), ``YYYY-MM-DD HH:MM`` or seconds since the epoch."""
    now = time.time() if now is None else now
    text = str(text).strip()
    try:
        return float(text)
    except ValueError:
        pass
    if len(text) <= 5 and ":" in text:
        hh, mm = (int(x) for x in text.split(":"))
        local = time.localtime(now)
        when = time.mktime((local.tm_year, local.tm_mon, local.tm_mday, hh, mm, 0, 0, 0, -1))
        return when if when > now else when + 86400
    return time.mktime(time.strptime(text, "%Y-%m-%d %H:%M"))
