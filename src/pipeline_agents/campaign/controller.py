"""The campaign controller (D208, 2026-11-21): the deterministic process above ``driver session``.

A ``driver session`` (D166) owns one unattended window: the pool, the supervisors, supply, Flash
windows. Nothing restarted the session itself, and it could not outlive a crash of its own
process. The controller is that missing layer, for the nine-day campaign:

- it samples memory every few seconds (``governor``) and publishes the level that dispatch,
  benchmarks and itself obey; on ``emergency`` it stops the segment and holds until recovery;
- it keeps exactly one **segment** (a ``driver session``) alive, from the configured roots, with
  bounded restarts (MAX_RESTARTS per RESTART_WINDOW, backoff, then a circuit breaker);
- at each segment start it deploys main (``make_pin``) when main has moved: deployments happen
  at boundaries, recorded;
- it runs **maintenance jobs** from its durable queue: non-exclusive ones whenever memory is
  normal, exclusive ones (they need the pool down: model benchmarks, requalification) only
  between segments;
- it detects **stalls** from durable progress signals (the session's events, the roots'
  heartbeats and stores), records them, and restarts a segment only after a long stall;
- it enforces the **deadline**: segments end at the dispatch stop; after the deadline (plus a
  bounded grace for atomic work) nothing of ours runs; the final report job runs; it writes
  ``DONE`` so that the watchdog does not start it again.

The heartbeat (``heartbeat.json``) records progress, not only liveness. SIGTERM ends the
controller only (systemd ``KillMode=process``): a restart of the controller leaves the segment
running, and the next controller adopts it by pid. A ``STOP`` file ends the campaign gracefully.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..durable import atomic_json
from .governor import Governor
from .store import CampaignStore

POLL = 5.0
SEGMENT_CHECK = 30.0
MAX_RESTARTS = 3
RESTART_WINDOW = 12 * 3600
BACKOFF = (300, 900, 3600)
BREAKER_SECONDS = 2 * 3600
MIN_SEGMENT_SECONDS = 3600  # no new segment with less than this before the dispatch stop
MIN_SEGMENT_HOURS = 6  # a boundary closer than this is skipped (the next one is used)
NORMAL_END_SLACK = 1800  # a segment ending this close to its until (or later) ended normally
STALL_SECONDS = 90 * 60
STALL_RESTART_SECONDS = 3 * 3600
STOP_WAIT = 900  # a STOPped segment gets this long for its ordered shutdown, then SIGTERM
FINAL_GRACE = 1800  # bounded overrun after the deadline for already-running atomic work
EXCLUSIVE_MIN_AVAILABLE_GIB = 100.0  # an exclusive job starts only with the pool's memory back
JOB_BACKOFF = 600
CHECKPOINT_EVERY = 3600
ATTRIBUTION_EVERY = 60  # D213: memory attribution during Flash windows


JOB_WRAPPER = r"""
import json, subprocess, sys
exit_file, argv = sys.argv[1], json.loads(sys.argv[2])
code = subprocess.call(argv)
with open(exit_file + ".tmp", "w") as fh:
    fh.write(str(code))
import os
os.replace(exit_file + ".tmp", exit_file)
sys.exit(code)
"""


def light(job: dict) -> bool:
    """D226: a job that loads no model and holds no memory of note (a download, a trigger, a
    suite on a server of the live pool): not stopped at the critical level (only at emergency)."""
    return job["kind"] in ("download", "trigger") or "--live-server" in job["argv"]


def gpu_memory(run=subprocess.run) -> dict | None:
    """A16: per-process GPU (unified) memory in GiB. RSS does not show it on the GB10 (Flash in
    window 3: 1.5 GiB RSS while the host used 86 GiB); the compute-apps query does, although
    the device-wide memory query reports "Not Supported". None when the query is unavailable."""
    try:
        out = run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                   "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    found = {}
    for line in out.stdout.splitlines():
        try:
            pid, mib = (x.strip() for x in line.split(","))
            found[pid] = round(int(mib) / 1024, 2)
        except ValueError:
            continue
    return found


class Adopted:
    """A job process started by an earlier controller: watched by pid, ended by its exit file."""

    def __init__(self, pid, exit_file: Path):
        self.pid, self.exit_file = int(pid), Path(exit_file)

    @staticmethod
    def read_exit(path: Path):
        try:
            return int(Path(path).read_text().strip())
        except (OSError, ValueError):
            return None

    def poll(self):
        if alive(self.pid):
            return None
        code = self.read_exit(self.exit_file)
        return 1 if code is None else code


def boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def cmdline(pid) -> str:
    try:
        return Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except (OSError, ValueError):
        return ""


def next_boundary(now: float, hour: int, min_hours: float = MIN_SEGMENT_HOURS) -> float:
    """The first local ``hour``:00 at least ``min_hours`` after ``now``."""
    lt = time.localtime(now)
    t = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, hour, 0, 0, 0, 0, -1))
    while t - now < min_hours * 3600:
        t += 86400
        lt2 = time.localtime(t)  # re-anchor across DST changes
        t = time.mktime((lt2.tm_year, lt2.tm_mon, lt2.tm_mday, hour, 0, 0, 0, 0, -1))
    return t


class Config:
    def __init__(self, path: Path):
        self.path = Path(path)
        raw = json.loads(self.path.read_text())
        self.raw = raw
        self.deadline = float(raw["deadline"])
        self.dispatch_stop = float(raw.get("dispatch_stop", self.deadline - 3600))
        self.speculative_stop = float(raw.get("speculative_stop", self.dispatch_stop))
        self.roots = [str(r) for r in raw.get("roots", [])]
        self.session_args = [str(a) for a in raw.get("session_args", [])]
        self.final_session_args = [str(a) for a in raw.get("final_session_args",
                                                           self.session_args)]  # fmt: skip
        self.segment_hour = int(raw.get("segment_hour", 6))
        self.resume_after_reboot = bool(raw.get("resume_after_reboot", False))
        self.deploy = bool(raw.get("deploy_at_boundaries", True))
        self.final_jobs = [list(map(str, j)) for j in raw.get("final_jobs", [])]


class Controller:
    def __init__(self, main: Path, state: Path | None = None, clock=time.time, sleep=time.sleep,
                 python=sys.executable, governor: Governor | None = None):
        self.main = Path(main).resolve()
        self.dir = Path(state or self.main / "runs" / "campaign")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = Config(self.dir / "campaign.json")
        self.store = CampaignStore(self.dir / "campaign.db")
        self.clock, self.sleep, self.python = clock, sleep, python
        self.governor = governor or Governor(self.dir)
        self.proc = None  # the segment we spawned (None after adoption: we only know its pid)
        self.jobs = {}  # job id -> Popen
        self.restarts = []  # times of crash restarts (bounded per window)
        self.not_before = 0.0  # backoff / breaker: no new segment before this
        self.hold = None  # memory hold reason (no new segment, no job)
        self.stop_requested_at = None
        self.terminating = False
        self.last_check = 0.0
        self.last_checkpoint = 0.0
        self.last_attribution = 0.0
        self.progress_sig, self.progress_at = None, clock()
        self.stall_reported = False
        self.last_level = "normal"
        self.phase = "starting"

    # ---- run

    def install(self):
        def term(signum, frame):
            self.terminating = True

        signal.signal(signal.SIGTERM, term)
        signal.signal(signal.SIGINT, term)
        signal.signal(signal.SIGHUP, lambda s, f: None)

    def run(self, max_loops=None) -> str:
        self.store.event("controller_started", pid=os.getpid(), boot=boot_id(),
                         deadline=self.cfg.deadline)  # fmt: skip
        self._adopt()
        loops = 0
        while True:
            if self.terminating:
                self.store.event("controller_terminated", segment_left_running=self._running())
                self._heartbeat("terminated")
                return "terminated"
            outcome = self.step()
            if outcome:
                return outcome
            loops += 1
            if max_loops is not None and loops >= max_loops:
                return "loops"
            self.sleep(POLL)

    def step(self) -> str | None:
        now = self.clock()
        mem = self._memory()
        if now >= self.cfg.deadline:
            return self._finish(now)
        if (self.dir / "STOP").exists():
            return self._stop_campaign(now)
        self._act_on_memory(mem, now)
        self._maintenance(now)
        self._reap_jobs(now)
        if now - self.last_check >= SEGMENT_CHECK:
            self.last_check = now
            self._segment(now, mem)
            self._start_jobs(now, mem)
            self._stall(now)
        if now - self.last_checkpoint >= CHECKPOINT_EVERY:
            self.last_checkpoint = now
            self.store.event("checkpoint", **self.progress())
        self._heartbeat(self.phase, mem)
        return None

    # ---- memory

    def _memory(self) -> dict:
        flash = self._flash_running()
        self.governor.set_mode("flash" if flash else "pool")
        if flash and self.clock() - self.last_attribution >= ATTRIBUTION_EVERY:
            self.last_attribution = self.clock()
            self._attribute()
        try:
            state = self.governor.sample()
        except Exception as exc:  # noqa: BLE001 - a missing sample must not end the campaign
            self.store.event("governor_error", error=f"{type(exc).__name__}: {exc}"[:300])
            return self.governor.last or {"level": "normal", "reasons": []}
        self.governor.publish(state)
        return state

    def _attribute(self):
        """D213: during a Flash window, the largest resident processes and the kernel's page
        cache split, once a minute (the 11-20 windows left 32 GiB available against 37 GiB at
        the 32K qualification: the difference is not Flash's own)."""
        rows = []
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            try:
                status = (proc / "status").read_text()
                rss = next(int(x.split()[1]) for x in status.splitlines() if x.startswith("VmRSS"))
            except (OSError, StopIteration, ValueError, IndexError):
                continue
            rows.append((rss, int(proc.name), cmdline(proc.name)[:120]))
        rows.sort(reverse=True)
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemAvailable", "Cached", "Active(file)", "Inactive(file)", "Shmem",
                     "AnonPages", "Mapped", "Unevictable", "Mlocked", "SwapCached"):
                info[k] = round(int(v.split()[0]) / 2**20, 2)
        with (self.dir / "flash-attribution.jsonl").open("a") as fh:
            fh.write(json.dumps({"time": self.clock(), "meminfo_gib": info, "top": [
                {"rss_gib": round(r / 2**20, 2), "pid": pid, "cmd": cmd}
                for r, pid, cmd in rows[:12]], "gpu_gib": gpu_memory()}) + "\n")

    def _flash_running(self) -> bool:
        record = self.main / "runs" / "strategic" / "server.json"
        try:
            data = json.loads(record.read_text())
        except (OSError, ValueError):
            return False
        # the strategic runtime's record names its processes (server_pid, guard_pid); it
        # has no state field (found live 2026-11-21: Flash windows were sampled as "pool")
        pid = data.get("server_pid") or data.get("pid")
        if data.get("state") not in (None, "starting", "ready"):
            return False
        return alive(pid) and "llama-server" in cmdline(pid)

    def _act_on_memory(self, mem: dict, now: float):
        level = mem.get("level", "normal")
        if level != self.last_level:
            self.store.event("memory_level", level=level, before=self.last_level,
                             reasons=mem.get("reasons"), available=mem.get("available_gib"))
            if level in ("critical", "emergency"):
                self.store.incident(f"memory_{level}", reasons=mem.get("reasons"),
                                    available=mem.get("available_gib"), mode=mem.get("mode"))
            self.last_level = level
        if level in ("critical", "emergency"):
            for job_id, proc in list(self.jobs.items()):  # lower priority than development
                job = self.store.job(job_id)
                if proc.poll() is None and not (job and light(job) and level == "critical"):
                    self._kill_group(proc.pid)
                    self.store.event("job_stopped_for_memory", job=job_id, level=level)
        if level == "emergency" and self._running() and self.stop_requested_at is None:
            self.hold = "memory emergency: " + "; ".join(mem.get("reasons") or [])
            self._request_segment_stop(now, self.hold)
        if level == "emergency":
            self.hold = self.hold or "memory emergency"
        elif self.hold and mem.get("unrecovered") is None and level == "normal":
            self.store.event("memory_hold_released", was=self.hold)
            self.hold = None

    def _maintenance(self, now: float):
        """A requested maintenance window (``campaign maintenance REASON``): the running segment
        is stopped as a planned stop (no incident, no backoff); ready exclusive jobs run before
        the next segment starts."""
        request = self.dir / "MAINTENANCE"
        if not request.exists():
            return
        why = request.read_text().strip()[:300] or "maintenance"
        request.unlink(missing_ok=True)
        self.store.event("maintenance_requested", why=why)
        if self._running() and self.stop_requested_at is None:
            self._request_segment_stop(now, f"maintenance: {why}")

    # ---- segments

    def _running(self) -> bool:
        seg = self.store.current_segment()
        if seg is None:
            return False
        if self.proc is not None and self.proc.pid == seg["pid"]:
            return self.proc.poll() is None
        return alive(seg["pid"]) and "session" in cmdline(seg["pid"])

    def _adopt(self):
        seg = self.store.current_segment()
        if seg is not None:
            if alive(seg["pid"]) and "session" in cmdline(seg["pid"]):
                self.store.event("segment_adopted", segment=seg["id"], pid=seg["pid"])
                self.phase = "segment running"
            else:
                self._segment_ended(seg, None, self.clock())
        for job in self.store.jobs(("running",)):
            if job["pid"] and alive(job["pid"]):
                self.jobs[job["id"]] = Adopted(job["pid"], self.dir / "jobs" /
                                               f"{job['id']}.exit")  # fmt: skip
                self.store.event("job_adopted", job=job["id"], pid=job["pid"])
                continue
            code = Adopted.read_exit(self.dir / "jobs" / f"{job['id']}.exit")
            if code == 0:
                self.store.finish_job(job["id"], "done", {"exit": 0, "adopted": True})
            else:
                self.store.retry_or_fail(job["id"], {"why": "ended while no controller watched",
                                                     "exit": code}, JOB_BACKOFF)  # fmt: skip

    def _segment(self, now: float, mem: dict):
        seg = self.store.current_segment()
        if seg is not None:
            if self._running():
                self.phase = "segment running"
                if self.stop_requested_at and now - self.stop_requested_at > STOP_WAIT:
                    self.store.event("segment_terminated", segment=seg["id"], pid=seg["pid"])
                    self._kill_group(seg["pid"], signal.SIGTERM)
                    self.stop_requested_at = now  # SIGKILL after another STOP_WAIT: never
                return
            code = self.proc.poll() if self.proc is not None else None
            self._segment_ended(seg, code, now)
        if self.hold:
            self.phase = f"held: {self.hold}"
            return
        if now < self.not_before:
            self.phase = f"waiting until {time.strftime('%H:%M', time.localtime(self.not_before))}"
            return
        if self._run_exclusive(now, mem):
            return
        if self.cfg.dispatch_stop - now < MIN_SEGMENT_SECONDS:
            self.phase = "no new segment: dispatch stop near"
            return
        if mem.get("level") != "normal":
            self.phase = f"no new segment at memory level {mem.get('level')}"
            return
        self._start_segment(now)

    def segment_until(self, now: float) -> float:
        until = next_boundary(now, self.cfg.segment_hour)
        if now < self.cfg.speculative_stop:
            until = min(until, max(self.cfg.speculative_stop, now + MIN_SEGMENT_SECONDS))
        return min(until, self.cfg.dispatch_stop)

    def segment_command(self, until: float, args: list) -> list:
        return [self.python, "-m", "pipeline_agents.engineering.driver", "session", "--until",
                str(int(until)), *args, *self.cfg.roots]

    def _deploy(self) -> str:
        """Pin main to the roots when main has moved since the current pin (D162 make_pin)."""
        from ..engineering.supervise import make_pin

        head = subprocess.run(["git", "-C", str(self.main), "rev-parse", "main"],
                              capture_output=True, text=True).stdout.strip()  # fmt: skip
        pin_file = self.main / self.cfg.roots[0] / "runtime" / "code-pin"
        current = pin_file.read_text().strip() if pin_file.exists() else ""
        pinned = subprocess.run(["git", "-C", current, "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip() if current else ""
        if head and head != pinned:
            out = make_pin(self.main, head, [self.main / r for r in self.cfg.roots])
            self.store.act("controller", "deploy", f"main {head[:12]} -> {out['worktree']}")
            self.store.event("deployed", commit=head, worktree=out["worktree"])
            return out["worktree"]
        return current

    def _start_segment(self, now: float):
        try:
            code = self._deploy() if self.cfg.deploy else (
                self.main / self.cfg.roots[0] / "runtime" / "code-pin").read_text().strip()
        except Exception as exc:  # noqa: BLE001 - recorded; retried after a backoff
            self.store.incident("deploy_failed", error=f"{type(exc).__name__}: {exc}"[:500])
            self.not_before = now + BACKOFF[0]
            return
        until = self.segment_until(now)
        final = now >= self.cfg.speculative_stop
        args = self.cfg.final_session_args if final else self.cfg.session_args
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        if code:
            env["PYTHONPATH"] = str(Path(code) / "src")
        if "--worker-slots" in args:  # the pool topology (D220) sizes worker servers from it
            env["PIPELINE_WORKER_SLOTS"] = str(args[args.index("--worker-slots") + 1])
        log = (self.dir / "segments").mkdir(exist_ok=True) or (
            self.dir / "segments" / f"{time.strftime('%Y%m%dT%H%M%S')}.log").open("a")
        try:
            self.proc = subprocess.Popen(self.segment_command(until, args), cwd=self.main,
                                         env=env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)  # fmt: skip
        finally:
            log.close()
        commit = ""
        if code:
            commit = subprocess.run(["git", "-C", code, "rev-parse", "HEAD"],
                                    capture_output=True, text=True).stdout.strip()
        seg = self.store.open_segment(until, self.proc.pid, commit)
        self.stop_requested_at = None
        self.stall_reported = False
        self.progress_sig, self.progress_at = None, now
        self.phase = "segment running"
        self.store.event("segment_started", segment=seg, pid=self.proc.pid, until=until,
                         final=final, commit=commit)  # fmt: skip

    def _segment_record(self, seg: dict) -> dict:
        """The session's own record (its session.json), found by pid."""
        base = self.main / "runs" / "sessions"
        for path in sorted(base.glob("*/session.json"), reverse=True)[:20] if base.is_dir() else ():
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if data.get("pid") == seg["pid"]:
                return {**data, "dir": str(path.parent)}
        return {}

    def _segment_ended(self, seg: dict, code, now: float):
        record = self._segment_record(seg)
        normal = now >= seg["until"] - NORMAL_END_SLACK
        refused = record.get("state") == "refused"
        why = record.get("stop_reason") or ("refused" if refused else None)
        reason = "normal" if normal and not refused else ("refused" if refused else "early")
        self.store.set_segment(seg["id"], exit=code, ended=now, reason=reason,
                               record=record.get("dir"))  # fmt: skip
        self.store.event("segment_ended", segment=seg["id"], exit=code, reason=reason,
                         stop_reason=why)  # fmt: skip
        self.proc = None
        planned = self.stop_requested_at is not None
        self.stop_requested_at = None
        if reason == "normal" or planned:
            return
        self.restarts = [t for t in self.restarts if now - t < RESTART_WINDOW]
        if len(self.restarts) >= MAX_RESTARTS:
            self.not_before = now + BREAKER_SECONDS
            self.restarts = []
            self.store.incident("segment_breaker", segment=seg["id"], reason=reason,
                                stop_reason=why, retry_at=self.not_before)  # fmt: skip
            return
        backoff = BACKOFF[min(len(self.restarts), len(BACKOFF) - 1)]
        self.restarts.append(now)
        self.not_before = now + backoff
        self.store.incident("segment_" + reason, segment=seg["id"], exit=code, stop_reason=why,
                            retry_in=backoff)  # fmt: skip

    def _request_segment_stop(self, now: float, why: str):
        seg = self.store.current_segment()
        if seg is None:
            return
        record = self._segment_record(seg)
        if record.get("dir"):
            (Path(record["dir"]) / "STOP").write_text(why[:300])
        else:
            self._kill_group(seg["pid"], signal.SIGTERM)
        self.stop_requested_at = now
        self.store.event("segment_stop_requested", segment=seg["id"], why=why[:300])

    @staticmethod
    def _kill_group(pid, sig=signal.SIGTERM):
        try:
            os.killpg(os.getpgid(int(pid)), sig)
        except (OSError, ValueError):
            try:
                os.kill(int(pid), sig)
            except (OSError, ValueError):
                pass

    # ---- stalls

    def progress(self) -> dict:
        seg = self.store.current_segment()
        record = self._segment_record(seg) if seg else {}
        events = Path(record["dir"]) / "events.jsonl" if record.get("dir") else None
        roots = {}
        for r in self.cfg.roots:
            root = self.main / r
            beat = {}
            try:
                beat = json.loads((root / "runtime" / "heartbeat.json").read_text())
            except (OSError, ValueError):
                pass
            mtimes = [p.stat().st_mtime for p in (root / "runtime").glob("state.db*")
                      if p.exists()] if (root / "runtime").is_dir() else []  # fmt: skip
            obj = root / "objectives.db"
            mtimes += [obj.stat().st_mtime] if obj.exists() else []
            roots[Path(r).name] = {"phase": beat.get("phase"), "since": beat.get("since"),
                                   "store": max(mtimes, default=0)}  # fmt: skip
        return {"segment": seg["id"] if seg else None,
                "session_events": events.stat().st_size if events and events.exists() else 0,
                "roots": roots}  # fmt: skip

    def _stall(self, now: float):
        if not self._running():
            return
        p = self.progress()
        sig = json.dumps(p, sort_keys=True)
        if sig != self.progress_sig:
            self.progress_sig, self.progress_at, self.stall_reported = sig, now, False
            return
        busy = [n for n, r in p["roots"].items() if r["phase"] not in (None, "idle", "ended")]
        quiet = now - self.progress_at
        if not busy:
            return  # nothing claims to be working: idle is not a stall
        if quiet >= STALL_SECONDS and not self.stall_reported:
            self.stall_reported = True
            self.store.incident("stall", seconds=round(quiet), busy=busy, progress=p)
        if quiet >= STALL_RESTART_SECONDS and self.stop_requested_at is None:
            self.store.incident("stall_restart", seconds=round(quiet), busy=busy)
            self._request_segment_stop(now, f"stalled {quiet / 3600:.1f} h: {busy}")
            self.restarts.append(now)  # counts against the restart bound

    # ---- jobs

    def _start_jobs(self, now: float, mem: dict):
        if mem.get("level") != "normal" or self.hold:
            return
        if any(p.poll() is None for p in self.jobs.values()):
            return  # one job at a time
        for job in self.store.ready_jobs(now, exclusive=False):
            self._launch(job)
            return

    def _running_jobs(self, exclusive=None) -> list[int]:
        out = []
        for job_id, proc in self.jobs.items():
            if proc.poll() is not None:
                continue
            job = self.store.job(job_id)
            if exclusive is None or bool(job and job["exclusive"]) == exclusive:
                out.append(job_id)
        return out

    def _run_exclusive(self, now: float, mem: dict) -> bool:
        """Between segments: run ready exclusive jobs first (True while one runs). A running
        non-exclusive job (a download, a conversion) never holds a segment back."""
        if self._running_jobs(exclusive=True):
            self.phase = "maintenance job running"
            return True
        ready = self.store.ready_jobs(now, exclusive=True)
        if not ready:
            return False
        if self._running_jobs(exclusive=False):
            self.phase = "exclusive job waiting for a running job"
            return False  # do not hold development back: run it at the next boundary
        if mem.get("level") != "normal" or mem.get("median_gib", 0) < EXCLUSIVE_MIN_AVAILABLE_GIB:
            self.phase = "exclusive job waiting for memory"
            return True
        self._launch(ready[0])
        self.phase = f"maintenance job {ready[0]['id']} ({ready[0]['kind']})"
        return True

    def _launch(self, job: dict):
        folder = self.dir / "jobs"
        folder.mkdir(exist_ok=True)
        log = (folder / f"{job['id']}.log").open("a")
        exit_file = folder / f"{job['id']}.exit"
        exit_file.unlink(missing_ok=True)
        try:  # D222: the wrapper records the exit code, so a restarted controller can adopt it
            proc = subprocess.Popen([sys.executable, "-c", JOB_WRAPPER, str(exit_file),
                                     json.dumps(job["argv"])], cwd=self.main, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            log.close()
            self.store.claim_job(job["id"], 0)
            self.store.retry_or_fail(job["id"], {"error": str(exc)}, JOB_BACKOFF)
            return
        log.close()
        if not self.store.claim_job(job["id"], proc.pid):
            self._kill_group(proc.pid)
            return
        self.jobs[job["id"]] = proc
        self.store.event("job_started", job=job["id"], job_kind=job["kind"], pid=proc.pid)

    def _reap_jobs(self, now: float):
        for job_id, proc in list(self.jobs.items()):
            job = self.store.job(job_id)
            code = proc.poll()
            if job["state"] == "cancelled":  # cancelled while running: stop it, never requeue
                if code is None:
                    self._kill_group(proc.pid)
                del self.jobs[job_id]
                self.store.event("job_cancelled_while_running", job=job_id)
                continue
            if code is None:
                if now - job["updated"] > job["timeout"]:
                    self._kill_group(proc.pid)
                    self.store.event("job_timeout", job=job_id)
                continue
            del self.jobs[job_id]
            if code == 0:
                self.store.finish_job(job_id, "done", {"exit": 0})
            else:
                self.store.retry_or_fail(job_id, {"exit": code}, JOB_BACKOFF)
            self.store.event("job_ended", job=job_id, exit=code)

    # ---- the end

    def _stop_campaign(self, now: float) -> str | None:
        if self._running():
            if self.stop_requested_at is None:
                self._request_segment_stop(now, "campaign STOP file")
            self._segment(now, {"level": "normal"})
            self._heartbeat("stopping")
            return None
        self.store.event("campaign_stopped", why=(self.dir / "STOP").read_text()[:300])
        self._heartbeat("stopped")
        return "stopped"

    def _finish(self, now: float) -> str | None:
        """At the deadline: the segment has had its dispatch stop and finishing time; anything
        still running gets a STOP, then SIGTERM after FINAL_GRACE; then the final jobs."""
        if self._running():
            if self.stop_requested_at is None:
                self._request_segment_stop(now, "campaign deadline")
            seg = self.store.current_segment()
            if now - self.cfg.deadline > FINAL_GRACE and seg:
                self._kill_group(seg["pid"], signal.SIGTERM)
            self._heartbeat("deadline: stopping")
            return None
        for proc in list(self.jobs.values()):
            if proc.poll() is None:
                self._kill_group(proc.pid)
        if not (self.dir / "final-jobs.done").exists():
            results = []
            for argv in self.cfg.final_jobs:
                try:
                    out = subprocess.run(argv, cwd=self.main, capture_output=True, text=True,
                                         timeout=1800)  # fmt: skip
                    results.append({"argv": argv, "exit": out.returncode,
                                    "tail": (out.stdout + out.stderr)[-2000:]})
                except (OSError, subprocess.TimeoutExpired) as exc:
                    results.append({"argv": argv, "error": str(exc)})
            atomic_json(self.dir / "final-jobs.done", results)
        seg = self.store.current_segment()
        if seg is not None:
            self._segment_ended(seg, None, now)
        atomic_json(self.dir / "DONE", {"time": now, "deadline": self.cfg.deadline})
        self.store.event("campaign_done")
        self._heartbeat("done")
        return "done"

    # ---- heartbeat

    def _heartbeat(self, phase: str, mem: dict | None = None):
        seg = self.store.current_segment()
        atomic_json(self.dir / "heartbeat.json", {
            "time": self.clock(), "pid": os.getpid(), "boot_id": boot_id(), "phase": phase,
            "segment": seg, "level": (mem or {}).get("level"),
            "available_gib": (mem or {}).get("available_gib"), "deadline": self.cfg.deadline,
            "hold": self.hold, "not_before": self.not_before,
            "jobs_running": [j for j, p in self.jobs.items() if p.poll() is None],
            "since_progress": round(self.clock() - self.progress_at)})
