"""Production lifecycle for the Flash Next Strategic General on llama.cpp (ADR-011).

ADR-008 (protocol) and ADR-010 (qualified configuration) are mandatory constraints.
The limits are imported from ``flash_qualification`` and are never loosened here.

Process model::

    platform process (owner) --spawns--> guard --spawns--> llama-server

- The guard holds the machine-wide residency lock for the whole session, so no
  platform model can be admitted while the General is loaded.
- Admission unloads only owned Ollama models, through the client API. A resident
  foreign model, more than ``SWAP_CEILING`` of swap in use, or less than
  ``MIN_START_AVAILABLE`` free is a refusal.
- ``llama-server`` runs with the qualified ADR-010 flags, bound to 127.0.0.1, with
  an API key file (0600, under ``runs/``, never committed). Before reporting ready,
  the guard verifies that only loopback listens on the port and that requests
  without the key, or with a wrong key, are refused.
- The guard enforces the ADR-008 abort criteria continuously (memory floor, swap
  growth, kernel OOM, load deadline, session wall cap).
- Failure containment:
  - the server has PR_SET_PDEATHSIG(SIGKILL), so if the guard dies, the kernel
    kills it;
  - the guard polls the owner's pid and start time, and stops the server if the
    owner dies;
  - a stale server left by an earlier session is identified from its record and
    exact command line, and killed before a new start.
- After a stop, the guard waits for memory to be reclaimed and records the result.
"""

import ctypes
import fcntl
import json
import os
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from . import models
from .durable import atomic_json
from .flash_qualification import (
    FLASH_BLOB,
    GIB,
    LOAD_DEADLINE,
    LOCK,
    MIN_START_AVAILABLE,
    PORT,
    ROOT,
    SERVER,
    breach,
    healthy,
    mapped_resident,
    meminfo,
    oom_kills,
    ple_range,
    process_memory,
)

STATE = ROOT / "runs" / "strategic"
KEY_FILE = STATE / "api-key"
RECORD = STATE / "server.json"
SESSIONS = STATE / "sessions"
# Stricter than ADR-008: refuse to start if swap already holds more than this, so
# repeated switches cannot ratchet swap use upward unnoticed.
SWAP_CEILING = 4 * GIB
# D207 (2026-11-21, the user's interim policy for Flash windows during the nine-day campaign):
# while Flash runs, the coding pool is down and 30-35 GiB available is expected; below this the
# guard stops Flash. The qualification protocol's own floor (flash_qualification.FLOOR, 20 GiB)
# is unchanged; this is an additional, stricter operational limit.
OPERATIONAL_FLOOR = 28 * GIB
RECLAIM_TOLERANCE = 4 * GIB
RECLAIM_DEADLINE = 120
LOCK_WAIT = 300
QUALIFIED_ARGS = [
    "-c", "16384", "--lazy-mode", "on", "--load-mode", "mmap", "-ngl", "all",
    "--parallel", "1", "--fit", "off", "--cache-ram", "0", "--no-webui",
    "--host", "127.0.0.1",
]  # fmt: skip


# The contexts the strategic model may be served with. 16K is the base qualification; a larger
# context needs its own run of the same protocol
# (``python -m pipeline_agents.flash_qualification``) with
# the same abort criteria, recorded with "passed": true for exactly that context.
CONTEXT_QUALIFICATIONS = {
    16384: None,
    32768: ROOT / "runs" / "strategic" / "qualified-32768.json",
}


def qualified_args(context: int = 16384) -> list:
    """The qualified server arguments for ``context``; ValueError when not qualified."""
    if context not in CONTEXT_QUALIFICATIONS:
        raise ValueError(f"context {context} has no qualification protocol")
    evidence = CONTEXT_QUALIFICATIONS[context]
    if evidence is not None:
        try:
            record = json.loads(Path(evidence).read_text())
        except (OSError, ValueError):
            raise ValueError(f"context {context} is not qualified (no {evidence})") from None
        if record.get("passed") is not True or int(record.get("ctx", 0)) != context:
            raise ValueError(f"context {context} is not qualified ({evidence})")
    args = list(QUALIFIED_ARGS)
    args[args.index("-c") + 1] = str(context)
    return args


class StrategicUnavailable(RuntimeError):
    """The General could not serve a request (infrastructure, never model quality)."""


def process_start_time(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[19])
    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
        return None


def alive(pid, start_time=None):
    current = process_start_time(pid)
    return current is not None and (start_time is None or current == start_time)


def is_platform_server(pid):
    """True only for this platform's llama-server serving the qualified blob."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        uid = os.stat(f"/proc/{pid}").st_uid
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False
    args = [a.decode(errors="replace") for a in cmdline if a]
    return uid == os.getuid() and args[:1] == [str(SERVER)] and str(FLASH_BLOB) in args


def parent_pid(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[1])
    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
        return None


def is_live_guard(pid):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False
    return b"pipeline_agents.strategic_runtime" in args and b"guard" in args


def ensure_key(path=KEY_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
    except FileExistsError:
        pass
    st = path.stat()
    if st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError("The API key file must be private (0600) and platform-owned")
    key = path.read_text().strip()
    if len(key) < 32:
        raise PermissionError("The API key file is malformed")
    return key


def listeners(port):
    """Local addresses listening on ``port`` (IPv4 and IPv6), from /proc/net."""
    found = []
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(table).read_text().splitlines()[1:]
        except FileNotFoundError:
            continue
        for line in lines:
            fields = line.split()
            address, hexport = fields[1].rsplit(":", 1)
            if fields[3] == "0A" and int(hexport, 16) == port:
                found.append(address)
    return found


def loopback_only(addresses):
    loopback = {"0100007F", "00000000000000000000000001000000"}
    return bool(addresses) and all(a in loopback for a in addresses)


def _post(port, path, data, key=None, timeout=60):
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", json.dumps(data).encode(), headers
    )
    with urllib.request.urlopen(request, timeout=timeout) as r:
        return r.status, json.loads(r.read() or b"{}")


def auth_probe(port, key):
    """Inference must be refused without the key and with a wrong key."""
    body = {"messages": [{"role": "user", "content": "Reply OK."}], "max_tokens": 1}
    result = {}
    for name, candidate in (("no_key", None), ("wrong_key", secrets.token_urlsafe(32))):
        try:
            status, _ = _post(port, "/v1/chat/completions", body, candidate, timeout=30)
        except urllib.error.HTTPError as exc:
            status = exc.code
        result[name] = status
    status, _ = _post(port, "/v1/chat/completions", body, key, timeout=120)
    result["valid_key"] = status
    result["enforced"] = result["no_key"] == 401 and result["wrong_key"] == 401 and status == 200
    return result


def _pdeathsig():
    os.setsid()
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        os._exit(127)
    if os.getppid() == 1:  # guard already gone
        os._exit(127)


def recover_stale():
    """Kill a server left by a dead session; only exact platform servers are touched.

    A server whose parent is a live guard belongs to a running session and is never
    killed: it is reported as ``live_session_present`` and the caller must refuse to
    start. (Callers hold the residency lock, so this is defence in depth.)
    """
    actions = []
    record = json.loads(RECORD.read_text()) if RECORD.exists() else None
    pids = set()
    if record:
        pids.add(record["server_pid"])
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and is_platform_server(int(entry.name)):
            pids.add(int(entry.name))
    live = False
    for pid in sorted(pids):
        if not is_platform_server(pid):
            continue
        guard_pid = parent_pid(pid)
        if guard_pid not in (None, 1) and is_live_guard(guard_pid):
            actions.append({"live_session_present": pid, "guard": guard_pid})
            live = True
            continue
        os.killpg(pid, signal.SIGKILL)
        deadline = time.monotonic() + 30
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        actions.append({"killed_stale_server": pid, "gone": not alive(pid)})
    if record and not live:
        RECORD.unlink()
        actions.append({"removed_stale_record": record.get("session")})
    return actions


def guard(session: Path, owner_pid: int, owner_start: int, purpose: str, inject: dict):
    from .residency import ResidencyManager

    session.mkdir(parents=True, exist_ok=True)
    stop_file = session / "STOP"
    status = {
        "state": "admitting",
        "purpose": purpose,
        "guard_pid": os.getpid(),
        "owner_pid": owner_pid,
        "injected": inject,
        "timeline": {},
    }
    t0 = time.monotonic()

    def write(**updates):
        status.update(updates)
        status["timeline"]["updated"] = round(time.monotonic() - t0, 2)
        atomic_json(session / "status.json", status)

    stop = {"requested": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(requested=True))
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    write()
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock = LOCK.open("a")
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() - t0 > LOCK_WAIT:
                return write(state="failed", reason="residency_lock_busy")
            time.sleep(0.5)
    status["timeline"]["lock_acquired"] = round(time.monotonic() - t0, 2)
    try:
        status["stale_recovery"] = recover_stale()
        if any("live_session_present" in a for a in status["stale_recovery"]):
            return write(state="failed", reason="live_session_present")
        before = meminfo()
        status["before_admission"] = {k: v / GIB for k, v in before.items()}
        if before["swap_used"] > SWAP_CEILING:
            return write(state="failed", reason="swap_ceiling")
        try:
            status["evicted"] = ResidencyManager(LOCK).clear_for_external(MIN_START_AVAILABLE)
        except (MemoryError, TimeoutError) as exc:
            return write(state="failed", reason="admission_refused", error=str(exc))
        status["timeline"]["admitted"] = round(time.monotonic() - t0, 2)
        key = ensure_key()
        mem = meminfo()
        baseline = {**mem, "oom_kill": oom_kills()}
        status["start"] = {k: v / GIB for k, v in mem.items()}
        try:
            context = int(json.loads((session / "context.json").read_text())["context"])
        except (OSError, ValueError, KeyError):
            context = 16384
        try:
            server_args = qualified_args(context)
        except ValueError as exc:
            return write(state="failed", reason="context_not_qualified", error=str(exc))
        command = [str(SERVER), "-m", str(FLASH_BLOB), *server_args]
        command += ["--port", str(PORT), "--api-key-file", str(KEY_FILE)]
        status["command"] = command
        ple_start, ple_len = ple_range(FLASH_BLOB)
        log = (session / "server.log").open("w")
        launched = time.monotonic()
        proc = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, preexec_fn=_pdeathsig
        )
        atomic_json(
            RECORD,
            {"server_pid": proc.pid, "guard_pid": os.getpid(), "session": str(session)},
        )
        write(state="loading", server_pid=proc.pid)
        result = _supervise(
            proc, session, baseline, launched, key, inject, stop, stop_file, owner_pid,
            owner_start, ple_start, ple_len, write, status,
        )  # fmt: skip
        reason, extremes, ready_at = result
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        stopped = time.monotonic()
        RECORD.unlink(missing_ok=True)
        write(state="reclaiming", reason=reason)
        reclaimed_at = None
        while time.monotonic() - stopped < RECLAIM_DEADLINE:
            if meminfo()["available"] >= mem["available"] - RECLAIM_TOLERANCE:
                reclaimed_at = time.monotonic() - stopped
                break
            time.sleep(0.5)
        after = meminfo()
        clean = reason == "stopped"
        write(
            state="stopped" if clean else "failed",
            reason=reason,
            exit_code=proc.returncode,
            ready_seconds=None if ready_at is None else ready_at,
            session_seconds=stopped - launched,
            min_available_GiB=extremes["min_available"] / GIB,
            max_swap_growth_GiB=extremes["max_swap_growth"] / GIB,
            max_ple_mapped_resident_GiB=extremes["max_ple"] / GIB,
            oom_kill_delta=oom_kills() - baseline["oom_kill"],
            reclaimed=reclaimed_at is not None,
            reclaim_seconds=reclaimed_at,
            after={k: v / GIB for k, v in after.items()},
            swap_used_after_GiB=after["swap_used"] / GIB,
        )
    except Exception as exc:  # the guard never leaves a server running on its own failure
        if RECORD.exists():
            recover_stale()
        write(state="failed", reason="guard_error", error=f"{type(exc).__name__}: {exc}")
    finally:
        lock.close()


def _supervise(proc, session, baseline, launched, key, inject, stop, stop_file, owner_pid,
               owner_start, ple_start, ple_len, write, status):  # fmt: skip
    ready_at = None
    extremes = {"min_available": baseline["available"], "max_swap_growth": 0, "max_ple": 0}
    last_health = last_row = last_status = last_map = 0.0
    with (session / "samples.jsonl").open("w") as samples:
        while True:
            now = time.monotonic()
            elapsed = now - launched
            sample = {**meminfo(), "oom_kill": oom_kills()}
            extremes["min_available"] = min(extremes["min_available"], sample["available"])
            extremes["max_swap_growth"] = max(
                extremes["max_swap_growth"], sample["swap_used"] - baseline["swap_used"]
            )
            reason = breach(sample, baseline, ready_at is not None, elapsed)
            if not reason and sample["available"] < OPERATIONAL_FLOOR:
                reason = "operational_floor"  # D207: stricter than the ADR-008 floor (20 GiB)
            injected = inject.get("breach_after_ready")
            if not reason and ready_at is not None and injected is not None:
                if elapsed - ready_at >= injected:
                    reason = "injected_breach"
            if reason:
                os.killpg(proc.pid, signal.SIGKILL)
                return reason, extremes, ready_at
            if proc.poll() is not None:
                return f"server_exited_{proc.returncode}", extremes, ready_at
            if not alive(owner_pid, owner_start):
                os.killpg(proc.pid, signal.SIGTERM)
                return "owner_lost", extremes, ready_at
            if stop["requested"] or stop_file.exists():
                os.killpg(proc.pid, signal.SIGTERM)
                return "stopped", extremes, ready_at
            row = {"t": round(elapsed, 2), **sample, **process_memory(proc.pid)}
            if ready_at is None and now - last_health >= 1:
                last_health = now
                if healthy(PORT):
                    addresses = listeners(PORT)
                    status["listen_addresses"] = addresses
                    if not loopback_only(addresses):
                        os.killpg(proc.pid, signal.SIGKILL)
                        return "not_loopback", extremes, ready_at
                    probe = auth_probe(PORT, key)
                    status["auth_probe"] = probe
                    if not probe["enforced"]:
                        os.killpg(proc.pid, signal.SIGKILL)
                        return "auth_not_enforced", extremes, ready_at
                    ready_at = time.monotonic() - launched
                    row["event"] = "ready"
                    write(state="ready", ready_seconds=ready_at)
            if now - last_map >= 15:
                last_map = now
                _, ple = mapped_resident(proc.pid, FLASH_BLOB, ple_start, ple_len)
                extremes["max_ple"] = max(extremes["max_ple"], ple)
                row["ple_mapped_resident"] = ple
            if "event" in row or now - last_row >= 1:
                last_row = now
                samples.write(json.dumps(row) + "\n")
                samples.flush()
            if now - last_status >= 5:
                last_status = now
                write(
                    min_available_GiB=extremes["min_available"] / GIB,
                    max_swap_growth_GiB=extremes["max_swap_growth"] / GIB,
                )
            time.sleep(0.25)


class StrategicRuntime:
    """Client handle for one guarded General session. Use as a context manager."""

    def __init__(self, purpose="operational", inject=None, sessions=SESSIONS, initiator=None,
                 context=16384):  # fmt: skip
        if purpose not in ("operational", "acceptance"):
            raise ValueError("purpose must be 'operational' or 'acceptance'")
        if purpose == "operational":
            models.model_for("strategic")  # raises while the role is disabled
            # 2026-11-19: "supervisor" (a strategic window started by the session's
            # deterministic supervisor) only under a recorded, expiring user authorization
            # (strategy/authority.py); "scheduler" and anything else stay refused (ADR-014)
            from .strategy import authority

            supervised = initiator == "supervisor" and authority.problem(
                initiator, count=False) is None
            if initiator not in models.STRATEGIC_INITIATORS and not supervised:
                raise PermissionError(
                    f"Strategic sessions initiated by {initiator!r} are not authorized; "
                    "only operator-initiated planning is enabled (ADR-014)"
                )
        self.purpose, self.inject, self.sessions = purpose, inject or {}, sessions
        self.initiator = initiator
        qualified_args(context)  # refuse an unqualified context before anything starts
        self.context = int(context)
        self.session = self.process = self.key = None

    def status(self):
        try:
            return json.loads((self.session / "status.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError, TypeError):
            return {}

    def start(self, timeout=LOCK_WAIT + LOAD_DEADLINE + 180):
        self.session = self.sessions / f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
        self.session.mkdir(parents=True)
        me = os.getpid()
        atomic_json(
            self.session / "initiator.json",
            {"purpose": self.purpose, "initiator": self.initiator, "pid": me,
             "user": os.environ.get("USER"), "argv": sys.argv[:6],
             "tty": os.isatty(0), "started": time.time()},
        )  # fmt: skip
        atomic_json(self.session / "context.json", {"context": self.context})
        env = {k: os.environ[k] for k in ("PATH", "LANG", "HOME") if k in os.environ}
        env["PYTHONPATH"] = str(ROOT / "src")
        command = [
            sys.executable, "-m", "pipeline_agents.strategic_runtime", "guard", str(self.session),
            str(me), str(process_start_time(me)), self.purpose, json.dumps(self.inject),
        ]  # fmt: skip
        log = (self.session / "guard.log").open("w")
        started = time.monotonic()
        self.process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        while time.monotonic() - started < timeout:
            state = self.status().get("state")
            if state == "ready":
                self.key = KEY_FILE.read_text().strip()
                self.switch_in_seconds = time.monotonic() - started
                return self.status()
            if state in ("failed", "stopped") or self.process.poll() is not None:
                break
            time.sleep(0.5)
        final = self.stop()
        raise StrategicUnavailable(f"General did not become ready: {final.get('reason')}")

    def chat(self, messages, max_tokens=8192, temperature=0.2, timeout=900, extra=None):
        if self.status().get("state") != "ready" or self.key is None:
            raise StrategicUnavailable(f"General not ready: {self.status().get('reason')}")
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        body.update(extra or {})
        try:
            _, response = _post(PORT, "/v1/chat/completions", body, self.key, timeout=timeout)
            return response
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                raise PermissionError("General refused the platform key") from exc
            raise StrategicUnavailable(f"General HTTP {exc.code}") from exc
        except (OSError, ValueError) as exc:  # URLError, resets, timeouts, truncated JSON
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and self.status().get("state") == "ready":
                time.sleep(0.5)
            reason = self.status().get("reason")
            raise StrategicUnavailable(f"General request failed ({exc}); guard: {reason}") from exc

    def stop(self, timeout=LOAD_DEADLINE):
        if self.process is None:
            return {}
        if self.process.poll() is None:
            (self.session / "STOP").write_text("stop requested by owner\n")
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.send_signal(signal.SIGTERM)
                try:
                    self.process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    self.process.kill()  # the kernel then kills the server (PDEATHSIG)
                    self.process.wait()
        final = self.status()
        if final.get("state") not in ("stopped", "failed"):
            final = {**final, "state": "failed", "reason": "guard_lost"}
        return final

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.final = self.stop()
        return False


if __name__ == "__main__":
    if sys.argv[1] == "guard":
        guard(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5],
              json.loads(sys.argv[6]))  # fmt: skip
