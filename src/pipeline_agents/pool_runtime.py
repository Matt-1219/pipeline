"""Guarded, platform-owned llama.cpp inference pool for operational models (M1, ADR-015).

The pool serves the configured manager model (managers, critics, referees) and the
coding-agent models from hash-pinned GGUF files (a path, or a blob of the local Ollama
store), which are opened read-only. A shared Ollama service is never reconfigured.

Process model, the same pattern as the qualified Strategic General guard::

    owner --spawns--> pool guard --spawns--> llama-server x N (PDEATHSIG)

- **Residency.** The guard holds the residency lock for the pool's life, so the
  pool is exclusive with the Strategic General and with Ollama loads made by the
  platform. Owned Ollama models are evicted through the client API; a foreign model
  is a refusal.
- **Admission.** Each server is admitted only if MemAvailable minus its projected
  demand (from metadata-only `llama-fit-params` measurements) stays at least
  ``POOL_FLOOR`` (``pool.floor_gib``, default 25 GiB) plus a margin. Swap use above
  ``SWAP_CEILING`` at the start is a refusal.
- **Ready.** Before a server is reported ready, its bind must be loopback-only and
  its API key enforced (401 without the key or with a wrong one).
- **Continuous guards:**
  - MemAvailable below the floor, swap growth over 2 GiB, or any new kernel OOM
    kill: SIGKILL every server and fail;
  - wall deadline reached, owner death or a stop request: clean stop.
- **Crash isolation.** A server that dies is restarted, at most ``max_restarts``
  times; the other servers keep serving.
- **Guard tests** use simulated breaches only (``inject``); physical memory is
  never exhausted.
"""

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import CONFIG, resolve
from .durable import atomic_json
from .flash_qualification import (
    GIB,
    LOAD_DEADLINE,
    LOCK,
    ROOT,
    SERVER,
    healthy,
    meminfo,
    oom_kills,
    process_memory,
)
from .strategic_runtime import (
    _pdeathsig,
    alive,
    auth_probe,
    ensure_key,
    listeners,
    loopback_only,
    parent_pid,
    process_start_time,
)

_POOL = CONFIG["pool"]
POOL_FLOOR = int(_POOL["floor_gib"] * GIB)
ADMISSION_MARGIN = int(_POOL["admission_margin_gib"] * GIB)
SWAP_GROWTH = int(_POOL["swap_growth_gib"] * GIB)
SWAP_CEILING = int(_POOL["swap_ceiling_gib"] * GIB)
MAX_CONTAINER_OOMS = 8  # more container-local OOMs than this in one session: stop (fail safe)
MAX_DEADLINE = int(_POOL["max_deadline_hours"] * 3600)
STATE = ROOT / "runs" / "pool"
KEY_FILE = STATE / "api-key"
RECORD = STATE / "servers.json"
SESSIONS = STATE / "sessions"
PORT_BASE = int(_POOL["port_base"])
BLOBS = resolve(CONFIG["paths"]["ollama_blobs"])
MIB = 2**20


@dataclass(frozen=True)
class PoolModel:
    blob_sha256: str
    # Metadata-only llama-fit-params projection (MiB), evidence/pool-projection:
    # weights (device + host), KV per 16K slot, compute (device + host).
    weights_mib: int
    kv_per_slot_mib: int
    compute_mib: int
    # Vision (2026-11-03): the CLIP projector shipped in the same Ollama manifest
    # (qwen3vl_merger). Hash-pinned; loaded only when a ServerSpec asks for vision.
    projector_sha256: str = ""
    projector_mib: int = 0  # projector weights + encoder compute (conservative, to be measured)
    # Document-tool models that are not in Ollama (2026-11-03: olmOCR-2) live in a
    # platform-owned directory; still hash-pinned and verified before every start.
    path: str = ""
    projector_path: str = ""

    @property
    def blob(self):
        return Path(self.path) if self.path else BLOBS / f"sha256-{self.blob_sha256}"

    @property
    def projector(self):
        if self.projector_path:
            return Path(self.projector_path)
        return BLOBS / f"sha256-{self.projector_sha256}" if self.projector_sha256 else None


def _pool_model(entry: dict) -> "PoolModel":
    path = entry.get("path") or ""
    projector = entry.get("projector_path") or ""
    return PoolModel(
        entry.get("ollama_sha256") or entry.get("sha256") or "",
        int(entry["weights_mib"]), int(entry["kv_per_slot_mib"]), int(entry["compute_mib"]),
        entry.get("projector_sha256") or "", int(entry.get("projector_mib") or 0),
        str(resolve(path)) if path else "", str(resolve(projector)) if projector else "",
    )


# Pool-qualified models, from the configuration ([models] in pipeline.toml). A model not listed
# there is refused by ServerSpec.validate: the pool serves configured, pinned models only.
MODELS = {name: _pool_model(entry) for name, entry in CONFIG["models"].items()}


# Speculative modes and the pinned models that carry the needed head (D63). The MTP head
# is part of the same blob, so the hash pin covers it.
SPECULATIVE = {"": tuple(MODELS),
               "draft-mtp": tuple(n for n, e in CONFIG["models"].items()
                                  if "draft-mtp" in (e.get("speculative") or ()))}
SPEC_MARGIN_MIB = 2048


@dataclass(frozen=True)
class ServerSpec:
    name: str
    model: str
    parallel: int = 1
    ctx_per_slot: int = 16384
    checkpoints: int = 8
    reasoning_budget: int = -1  # server default for requests that do not set one
    vision: bool = False  # load the model's pinned projector (page images for verification)
    # Speculative decoding (D63): "" (off) or "draft-mtp", the multi-token-prediction head
    # shipped inside the same pinned GGUF (qwen3.8:27b has one nextn layer). Lossless: every
    # drafted token is verified by the full model, so the output distribution is unchanged;
    # no second model file is loaded. draft_max bounds the drafted tokens per step.
    speculative: str = ""
    draft_max: int = 3
    # D110: llama-server's host-memory prompt cache (MiB; 0 = off, as qualified for Flash
    # Next). With more conversations than slots, a conversation that lost its slot is restored
    # from it instead of re-evaluating its whole prompt. Unified memory: counted in the plan.
    cache_ram_mib: int = 0

    def validate(self):
        if self.model not in MODELS:
            raise PermissionError(f"{self.model} is not a pool-qualified model")
        if self.vision and not MODELS[self.model].projector_sha256:
            raise PermissionError(f"{self.model} has no pinned vision projector")
        if not (self.name.replace("-", "").isalnum() and 1 <= self.parallel <= 8):
            raise ValueError("server names are alphanumeric/hyphen; parallel is 1-8")
        # D149: up to 64K per slot (qwen3.8:27b is trained for 262,144 tokens). The memory
        # plan (predicted_bytes) scales the KV cache with the slot, and the pool's memory,
        # swap and OOM guards are unchanged, so a larger slot is admitted only if it fits.
        if not 2048 <= self.ctx_per_slot <= 65536 or not 0 <= self.checkpoints <= 32:
            raise ValueError("context per slot must be 2K-64K and checkpoints 0-32")
        if self.speculative not in SPECULATIVE or not 1 <= self.draft_max <= 16:
            raise ValueError(f"speculative must be one of {sorted(SPECULATIVE)}; draft_max 1-16")
        if not 0 <= self.cache_ram_mib <= 16384:
            raise ValueError("cache_ram_mib is 0-16384")
        if self.speculative and self.model not in SPECULATIVE[self.speculative]:
            raise PermissionError(f"{self.model} is not qualified for {self.speculative}")

    def predicted_bytes(self):
        m = MODELS[self.model]
        slots = self.parallel * self.ctx_per_slot / 16384
        vision = m.projector_mib if self.vision else 0
        # D63: the MTP draft context (nextn weights, one attention layer of KV per slot and
        # its compute buffer). Conservative until measured; see evidence/mtp-bench-1111.
        spec = SPEC_MARGIN_MIB if self.speculative else 0
        return int((m.weights_mib + m.kv_per_slot_mib * slots + m.compute_mib + vision + spec
                    + self.cache_ram_mib) * MIB)


def predicted_bytes(topology):
    return sum(s.predicted_bytes() for s in topology)


def server_command(spec: ServerSpec, port: int):
    spec.validate()
    command = [
        str(SERVER), "-m", str(MODELS[spec.model].blob),
        "-c", str(spec.parallel * spec.ctx_per_slot), "-np", str(spec.parallel),
        "--no-kv-unified", "-ngl", "all", "--ctx-checkpoints", str(spec.checkpoints),
        "--cache-ram", str(spec.cache_ram_mib), "--no-webui", "--metrics", "--fit", "off",
        "--host", "127.0.0.1", "--port", str(port), "--api-key-file", str(KEY_FILE),
    ]  # fmt: skip
    if spec.reasoning_budget >= 0:
        command += ["--reasoning-budget", str(spec.reasoning_budget)]
    if spec.vision:
        command += ["--mmproj", str(MODELS[spec.model].projector)]
    if spec.speculative:
        command += ["--spec-type", spec.speculative, "--spec-draft-n-max", str(spec.draft_max)]
    return command


def _cmdline(pid):
    raw = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    return [a.decode(errors="replace") for a in raw if a]


def is_pool_server(pid):
    """True only for this platform's pool llama-server on a pool-qualified blob."""
    try:
        args, uid = _cmdline(pid), os.stat(f"/proc/{pid}").st_uid
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False
    if uid != os.getuid() or args[:1] != [str(SERVER)] or "--port" not in args:
        return False
    i = args.index("--port") + 1
    port = args[i] if i < len(args) else ""
    in_range = port.isdigit() and PORT_BASE <= int(port) < PORT_BASE + 100
    return in_range and any(str(m.blob) in args for m in MODELS.values())


def is_live_pool_guard(pid):
    try:
        args = _cmdline(pid)
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False
    return "pipeline_agents.pool_runtime" in args and "guard" in args


def recover_stale():
    """Kill pool servers left by a dead guard; never a live guard's servers."""
    actions, pids = [], set()
    record = json.loads(RECORD.read_text()) if RECORD.exists() else None
    if record:
        pids |= {s["pid"] for s in record.get("servers", {}).values() if s.get("pid")}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and is_pool_server(int(entry.name)):
            pids.add(int(entry.name))
    live = False
    for pid in sorted(pids):
        if not is_pool_server(pid):
            continue
        guard = parent_pid(pid)
        if guard not in (None, 1) and is_live_pool_guard(guard):
            actions.append({"live_pool_present": pid, "guard": guard})
            live = True
            continue
        os.kill(pid, signal.SIGKILL)
        deadline = time.monotonic() + 30
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        actions.append({"killed_stale_server": pid, "gone": not alive(pid)})
    if record and not live:
        RECORD.unlink()
        actions.append({"removed_stale_record": record.get("session")})
    return actions


def verify_blob(model: str, cache: Path = STATE / "verified.json", projector: bool = False):
    """Full SHA-256 of the blob (or the model's projector), cached by (path, size,
    mtime) so it is not re-hashed."""
    m = MODELS[model]
    blob, pinned = (m.projector, m.projector_sha256) if projector else (m.blob, m.blob_sha256)
    label = f"{model}:projector" if projector else model
    st = blob.stat()
    key = f"{blob}:{st.st_size}:{st.st_mtime_ns}"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    if known.get(key) == pinned:
        return {"model": label, "verified": True, "cached": True}
    digest = hashlib.sha256()
    with blob.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != pinned:
        raise PermissionError(f"{label} blob does not match its pinned SHA-256")
    known[key] = digest.hexdigest()
    cache.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(cache, known)
    return {"model": label, "verified": True, "cached": False}


class _Guard:
    def __init__(self, session, topology, owner, deadline, inject, max_restarts):
        self.session, self.topology, self.owner = session, topology, owner
        self.deadline, self.inject, self.max_restarts = deadline, inject, max_restarts
        self.t0 = time.monotonic()
        self.status = {
            "state": "admitting",
            "guard_pid": os.getpid(),
            "owner_pid": owner[0],
            "topology": [asdict(s) for s in topology],
            "servers": {},
            "events": [],
            "injected": inject,
        }
        self.procs, self.stop = {}, False
        self.baseline, self.min_available, self.max_growth = None, None, 0

    def write(self, **updates):
        self.status.update(updates)
        self.status["elapsed"] = round(time.monotonic() - self.t0, 2)
        atomic_json(self.session / "status.json", self.status)

    def event(self, kind, **data):
        self.status["events"].append(
            {"t": round(time.monotonic() - self.t0, 2), "kind": kind, **data}
        )
        self.write()

    def record(self):
        servers = {n: {"pid": p.pid} for n, p in self.procs.items()}
        atomic_json(
            RECORD, {"session": str(self.session), "guard_pid": os.getpid(), "servers": servers}
        )

    def launch(self, spec, port):
        log = (self.session / f"{spec.name}.log").open("a")
        proc = subprocess.Popen(
            server_command(spec, port), stdout=log, stderr=subprocess.STDOUT, preexec_fn=_pdeathsig
        )
        self.procs[spec.name] = proc
        entry = self.status["servers"].setdefault(spec.name, {"restarts": -1})
        entry.update(
            pid=proc.pid, port=port, model=spec.model, parallel=spec.parallel, state="loading"
        )
        entry["restarts"] += 1
        self.record()
        return proc

    def breach(self):
        sample = {**meminfo(), "oom_kill": oom_kills()}
        self.min_available = min(self.min_available, sample["available"])
        growth = sample["swap_used"] - self.baseline["swap_used"]
        self.max_growth = max(self.max_growth, growth)
        if sample["available"] < POOL_FLOOR:
            return "memory_floor"
        if growth > SWAP_GROWTH:
            return "swap_growth"
        if sample["oom_kill"] > self.baseline["oom_kill"]:
            # Q8: a sandbox killed for exceeding its own --memory cap is contained and
            # does not stop the pool; host or ambiguous kills still do (fail safe).
            from .oom_attribution import classify, snapshot

            now = snapshot()
            verdict, detail = classify(self.oom_snap, now)
            if verdict != "container_local" or self.container_ooms >= MAX_CONTAINER_OOMS:
                self.event("kernel_oom", verdict=verdict, **detail)
                return "kernel_oom"
            self.container_ooms += 1
            self.event("container_oom", **detail, count=self.container_ooms)
            self.baseline["oom_kill"], self.oom_snap = sample["oom_kill"], now
        return None

    def wait_ready(self, spec, port, key):
        started = time.monotonic()
        entry = self.status["servers"][spec.name]
        while time.monotonic() - started < LOAD_DEADLINE:
            reason = self.breach()
            if reason:
                return reason
            proc = self.procs[spec.name]
            if proc.poll() is not None:
                entry.update(state="exited", exit_code=proc.returncode)
                return f"server_exited_{spec.name}"
            if healthy(port):
                addresses, probe = listeners(port), auth_probe(port, key)
                ok = loopback_only(addresses) and probe["enforced"]
                entry.update(
                    state="ready" if ok else "rejected",
                    listen_addresses=addresses,
                    auth_probe=probe,
                    ready_seconds=round(time.monotonic() - started, 2),
                    rss_GiB=round(process_memory(proc.pid).get("VmRSS", 0) / GIB, 2),
                )
                if not ok:
                    os.kill(proc.pid, signal.SIGKILL)
                    return f"not_loopback_or_auth_{spec.name}"
                return None
            time.sleep(0.5)
        entry["state"] = "load_deadline"
        os.kill(self.procs[spec.name].pid, signal.SIGKILL)
        return f"load_deadline_{spec.name}"

    def kill_all(self, sig=signal.SIGKILL):
        for proc in self.procs.values():
            if proc.poll() is None:
                try:
                    os.kill(proc.pid, sig)
                except ProcessLookupError:
                    pass

    def run(self):
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        lock = LOCK.open("a")
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - self.t0 > 300:
                    return self.write(state="failed", reason="residency_lock_busy")
                time.sleep(0.5)
        try:
            self._run()
        except Exception as exc:
            self.kill_all()
            self.write(state="failed", reason="guard_error", error=f"{type(exc).__name__}: {exc}")
        finally:
            RECORD.unlink(missing_ok=True)
            lock.close()

    def _run(self):
        from .residency import ResidencyManager

        STATE.mkdir(parents=True, exist_ok=True)
        self.status["stale_recovery"] = recover_stale()
        if any("live_pool_present" in a for a in self.status["stale_recovery"]):
            return self.write(state="failed", reason="live_pool_present")
        demand = predicted_bytes(self.topology)
        self.status["predicted_GiB"] = round(demand / GIB, 2)
        before = meminfo()
        self.status["before_admission"] = {k: round(v / GIB, 2) for k, v in before.items()}
        if before["swap_used"] > SWAP_CEILING:
            return self.write(state="failed", reason="swap_ceiling")
        try:
            need = min(demand + POOL_FLOOR + ADMISSION_MARGIN, 110 * GIB)
            self.status["evicted"] = ResidencyManager(LOCK).clear_for_external(need)
        except (MemoryError, TimeoutError) as exc:
            return self.write(state="failed", reason="admission_refused", error=str(exc))
        models = sorted({s.model for s in self.topology})
        vision = sorted({s.model for s in self.topology if s.vision})
        self.status["verification"] = [verify_blob(m) for m in models] + [
            verify_blob(m, projector=True) for m in vision
        ]
        key = ensure_key(KEY_FILE)
        start = meminfo()
        from .oom_attribution import snapshot as oom_snapshot

        self.baseline = {**start, "oom_kill": oom_kills()}
        self.oom_snap, self.container_ooms = oom_snapshot(), 0
        self.min_available = start["available"]
        self.status["start"] = {k: round(v / GIB, 2) for k, v in start.items()}
        ports = {}
        for i, spec in enumerate(self.topology):
            ports[spec.name] = port = PORT_BASE + 1 + i
            if meminfo()["available"] - spec.predicted_bytes() < POOL_FLOOR + ADMISSION_MARGIN:
                self.kill_all()
                return self.finish(f"insufficient_memory_for_{spec.name}", start)
            self.write(state="loading", ports=ports)
            self.launch(spec, port)
            reason = self.wait_ready(spec, port, key)
            if reason:
                self.kill_all()
                return self.finish(reason, start)
            available = round(meminfo()["available"] / GIB, 2)
            self.event("server_ready", server=spec.name, available_GiB=available)
        ready_at = time.monotonic()
        self.write(state="ready", ready_seconds=round(ready_at - self.t0, 2), ports=ports)
        return self.finish(self.supervise(ready_at, ports, key), start)

    def supervise(self, ready_at, ports, key):
        injected_kill = dict(self.inject.get("kill_server_after_ready") or {})
        last_sample = 0.0
        with (self.session / "samples.jsonl").open("w") as samples:
            while True:
                now = time.monotonic()
                reason = self.breach()
                after = self.inject.get("breach_after_ready")
                if not reason and after is not None and now - ready_at >= after:
                    reason = "injected_breach"
                if reason:
                    self.kill_all()
                    return reason
                if not alive(*self.owner):
                    reason = "owner_lost"
                elif self.stop or (self.session / "STOP").exists():
                    reason = "stopped"
                elif now - self.t0 > self.deadline:
                    reason = "deadline"
                if reason:
                    self.kill_all(signal.SIGTERM)
                    return reason
                if injected_kill and now - ready_at >= injected_kill.get("after", 0):
                    victim = self.procs.get(injected_kill["name"])
                    if victim and victim.poll() is None:
                        os.kill(victim.pid, signal.SIGKILL)
                        self.event("injected_server_kill", server=injected_kill["name"])
                    injected_kill = {}
                self.restart_crashed(ports, key)
                if now - last_sample >= 2:
                    last_sample = now
                    row = {"t": round(now - self.t0, 1), **meminfo(), "oom_kill": oom_kills()}
                    row["rss"] = {
                        n: process_memory(p.pid).get("VmRSS", 0) for n, p in self.procs.items()
                    }
                    samples.write(json.dumps(row) + "\n")
                    samples.flush()
                    self.write(
                        min_available_GiB=round(self.min_available / GIB, 2),
                        max_swap_growth_GiB=round(self.max_growth / GIB, 3),
                    )
                time.sleep(0.25)

    def restart_crashed(self, ports, key):
        for spec in self.topology:
            proc = self.procs[spec.name]
            entry = self.status["servers"][spec.name]
            if proc.poll() is None or entry.get("state") == "failed":
                continue
            self.event("server_exited", server=spec.name, exit_code=proc.returncode)
            if entry["restarts"] >= self.max_restarts:
                entry["state"] = "failed"
                self.write(state="degraded")
                continue
            self.launch(spec, ports[spec.name])
            reason = self.wait_ready(spec, ports[spec.name], key)
            self.event("server_restarted", server=spec.name, ready=reason is None)
            self.write(state="ready" if reason is None else "degraded")

    def finish(self, reason, start):
        for proc in self.procs.values():
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.kill(proc.pid, signal.SIGKILL)
                proc.wait()
        stopped = time.monotonic()
        reclaimed = None
        while time.monotonic() - stopped < 120:
            if meminfo()["available"] >= start["available"] - 4 * GIB:
                reclaimed = time.monotonic() - stopped
                break
            time.sleep(0.5)
        after = meminfo()
        self.write(
            state="stopped" if reason in ("stopped", "deadline") else "failed",
            reason=reason,
            min_available_GiB=round(self.min_available / GIB, 2),
            max_swap_growth_GiB=round(self.max_growth / GIB, 3),
            oom_kill_delta=oom_kills() - self.baseline["oom_kill"],
            reclaimed=reclaimed is not None,
            reclaim_seconds=reclaimed,
            after={k: round(v / GIB, 2) for k, v in after.items()},
        )


class PoolRuntime:
    """Client handle for one guarded pool session (context manager)."""

    def __init__(self, topology, deadline=4 * 3600, inject=None, max_restarts=2, sessions=SESSIONS):
        if not 60 <= deadline <= MAX_DEADLINE:
            raise ValueError("pool sessions are bounded: deadline 60 s to 12 h")
        names = [s.name for s in topology]
        if not topology or len(names) != len(set(names)) or len(topology) > 12:
            raise ValueError("a topology needs 1-12 uniquely named servers")
        for spec in topology:
            spec.validate()
        self.topology, self.deadline, self.inject = list(topology), deadline, inject or {}
        self.max_restarts, self.sessions = max_restarts, sessions
        self.session = self.process = self.key = None

    def status(self):
        try:
            return json.loads((self.session / "status.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError, TypeError):
            return {}

    def start(self, timeout=None):
        timeout = timeout or 300 + LOAD_DEADLINE * len(self.topology) + 180
        stamp = time.strftime("%Y%m%dT%H%M%S")
        self.session = self.sessions / f"{stamp}-{uuid.uuid4().hex[:8]}"
        self.session.mkdir(parents=True)
        request = {
            "topology": [asdict(s) for s in self.topology],
            "deadline": self.deadline,
            "inject": self.inject,
            "max_restarts": self.max_restarts,
        }
        atomic_json(self.session / "request.json", request)
        me = os.getpid()
        env = {k: os.environ[k] for k in ("PATH", "LANG", "HOME") if k in os.environ}
        env["PYTHONPATH"] = str(ROOT / "src")
        command = [
            sys.executable, "-m", "pipeline_agents.pool_runtime", "guard", str(self.session),
            str(me), str(process_start_time(me)),
        ]  # fmt: skip
        log = (self.session / "guard.log").open("w")
        self.process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        started = time.monotonic()
        while time.monotonic() - started < timeout:
            state = self.status().get("state")
            if state == "ready":
                self.key = KEY_FILE.read_text().strip()
                self.ready_seconds = time.monotonic() - started
                return self.status()
            if state in ("failed", "stopped") or self.process.poll() is not None:
                break
            time.sleep(0.5)
        final = self.stop()
        raise RuntimeError(f"pool did not become ready: {final.get('reason')}")

    def endpoint(self, name):
        return f"http://127.0.0.1:{self.status()['ports'][name]}"

    def stop(self, timeout=180):
        if self.process is None:
            return {}
        if self.process.poll() is None:
            (self.session / "STOP").write_text("stop requested by owner\n")
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()  # PDEATHSIG then kills every server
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


def _guard_main(session: Path, owner_pid: int, owner_start: int):
    request = json.loads((session / "request.json").read_text())
    topology = [ServerSpec(**s) for s in request["topology"]]
    guard = _Guard(
        session, topology, (owner_pid, owner_start), request["deadline"], request["inject"],
        request["max_restarts"],
    )  # fmt: skip
    guard.run()


if __name__ == "__main__":
    if sys.argv[1] == "guard":
        _guard_main(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
