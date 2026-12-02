"""Long-lived owner of one guarded pool session (ADR-015/020).

The pool guard stops its servers when its owner process dies. When the pool is owned
by this small host process instead of the scheduler, a scheduler crash, which is the
recovery test, does not unload the models. The host publishes the session, ports and
readiness in ``<state>/pool.json``. It stops on SIGTERM, SIGINT or a ``STOP`` file,
when its own deadline passes, or when the guard ends. All memory, swap, OOM, loopback
and API-key guards are the pool guard's, unchanged.

    python -m pipeline_agents.pool_host STATE_DIR TOPOLOGY_JSON [DEADLINE_SECONDS] [--external]

``--external`` (``pool.mode = "external"``, experimental): no server is started. The host
publishes the OpenAI-compatible endpoints configured under ``[pool.endpoints]`` (one per server
of the topology) and stays alive as their owner record. The platform's memory, swap, OOM and
API-key guards do not apply to servers it does not own: see docs/SECURITY.md.
"""

import json
import os
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .durable import atomic_json
from .pool_runtime import KEY_FILE, PoolRuntime, ServerSpec


def read(state: Path):
    """The published pool record, plus the API key, or None if it is not ready."""
    try:
        record = json.loads((state / "pool.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if record.get("state") != "ready":
        return None
    if not _alive(record.get("pid")):
        return None  # a host killed without cleanup (SIGHUP, SIGKILL) left a stale record
    if record.get("external"):
        record["key"] = os.environ.get(record.get("api_key_env") or "", "") or "no-key"
        for url, model in (record.get("models") or {}).items():
            EXTERNAL_MODELS[url] = model
    else:
        record["key"] = KEY_FILE.read_text().strip()
    return record


# External endpoints: "url#server" -> the model name to send in each request (OpenAI-compatible
# servers such as Ollama or vLLM route by it; platform-owned llama.cpp servers serve one model).
EXTERNAL_MODELS: dict[str, str] = {}


def _alive(pid):
    """True if a process with this pid exists (2026-11-13: a pool host killed by a closed
    terminal left pool.json saying ready, and a waiting run trusted it)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def endpoint(record, server):
    if record.get("urls"):
        if server not in record["urls"]:
            raise KeyError(f"no external endpoint configured for server {server!r} "
                           "([pool.endpoints] in pipeline.toml)")
        return f"{record['urls'][server]}#{server}"  # the fragment names the server
    return f"http://127.0.0.1:{record['ports'][server]}"


def external_record(topology: list[dict], endpoints: dict, deadline: float) -> dict:
    """The published record of an external pool: one configured endpoint per server."""
    missing = [s["name"] for s in topology if s["name"] not in endpoints]
    if missing:
        raise ValueError(f"[pool.endpoints] lacks servers {missing} (one per topology server)")
    urls = {s["name"]: str(endpoints[s["name"]]["url"]).rstrip("/") for s in topology}
    # keyed by endpoint#server: two servers may share one URL (one Ollama, several models)
    models = {f"{urls[s['name']]}#{s['name']}": endpoints[s["name"]].get("model") or s["model"]
              for s in topology}
    started = time.time()
    return {"state": "ready", "external": True, "topology": topology, "urls": urls,
            "models": models, "ports": {}, "started": started, "deadline_at": started + deadline,
            "pid": os.getpid(), "session": "external", "api_key_env": ""}


def main_external(state: Path, topology_json: str, deadline=4 * 3600):
    from .config import CONFIG

    state.mkdir(parents=True, exist_ok=True)
    (state / "STOP").unlink(missing_ok=True)
    stop = {"flag": False}

    def handler(signum, _frame):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
    record = external_record(json.loads(topology_json), CONFIG["pool"]["endpoints"], deadline)
    record["api_key_env"] = CONFIG["pool"].get("api_key_env", "")
    atomic_json(state / "pool.json", record)
    reason = "stop"
    while not stop["flag"] and not (state / "STOP").exists():
        if time.time() >= record["deadline_at"]:
            reason = "deadline"
            break
        time.sleep(1)
    record.update(state="stopped", stop_reason=reason, stopped=time.time())
    atomic_json(state / "pool.json", record)
    return 0


def slot_context(record, server):
    """The context per slot of a server of the pool (D149), or None when not recorded."""
    for spec in (record or {}).get("topology") or ():
        if spec.get("name") == server:
            ctx = spec.get("ctx_per_slot")
            return int(ctx) if isinstance(ctx, int) else None
    return None


def main(state: Path, topology_json: str, deadline=4 * 3600):
    state.mkdir(parents=True, exist_ok=True)
    (state / "STOP").unlink(missing_ok=True)
    topology = [ServerSpec(**s) for s in json.loads(topology_json)]
    stop = {"flag": False}

    def handler(signum, _frame):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
    started = time.time()
    # deadline_at lets clients stop a stage cleanly before the pool's bounded window ends
    # (hier-demo-4 lost its last manager call to "Connection refused" at the deadline).
    record = {"state": "starting", "topology": [asdict(s) for s in topology],
              "started": started, "deadline_at": started + deadline,
              "pid": os.getpid()}  # fmt: skip
    atomic_json(state / "pool.json", record)
    pool = PoolRuntime(topology, deadline=deadline)
    try:
        pool.start()
    except Exception as exc:
        atomic_json(state / "pool.json", {**record, "state": "failed", "error": str(exc)[:500]})
        return 1
    status = pool.status()
    record.update(state="ready", session=str(pool.session), ports=status["ports"],
                  ready_seconds=round(pool.ready_seconds, 1))  # fmt: skip
    atomic_json(state / "pool.json", record)
    reason = "stop"
    while not stop["flag"] and not (state / "STOP").exists():
        if pool.process.poll() is not None:
            reason = "guard_ended"
            break
        time.sleep(1)
    final = pool.stop()
    keys = ("state", "reason", "min_available_GiB", "max_swap_growth_GiB", "oom_kill_delta",
            "reclaimed")  # fmt: skip
    record.update(state="stopped", stop_reason=reason, stopped=time.time(),
                  final={k: final.get(k) for k in keys})  # fmt: skip
    atomic_json(state / "pool.json", record)
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--external"]
    deadline = int(args[2]) if len(args) > 2 else 4 * 3600
    if "--external" in sys.argv[1:]:
        raise SystemExit(main_external(Path(args[0]), args[1], deadline))
    raise SystemExit(main(Path(args[0]), args[1], deadline))
