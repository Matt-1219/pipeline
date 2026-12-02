"""Long-duration observability (D165): is a run making progress, waiting, stalled, or unable
to proceed, and what did an unattended window achieve. Read-only, except the heartbeat a driver
writes and the samples the bounded monitor appends.

- **Heartbeat.** A driver process writes ``runtime/heartbeat.json`` every minute from a daemon
  thread: its pid and current phase (a scheduler pass, a replan, planning a queued goal,
  verifying, idle). It proves the process is alive and says what it is doing.
- **Samples.** ``driver monitor --seconds S`` appends one line a minute to
  ``runs/monitor/samples-YYYYMMDD.jsonl`` (about 0.5 MB a day): the pool record, each server's
  slots (processing, tokens decoded so far) and counters, available memory, swap, OOM kills.
  It is bounded by its time and stops on ``runs/monitor/STOP``.
- **Model health.** A slot that keeps processing while its decoded tokens and the server's
  token counter stay unchanged for MODEL_STALL_SECONDS is ``unresponsive``; one that decodes,
  however slowly, is ``working`` (or ``slow`` below SLOW_TOKENS_PER_SECOND): a long prompt or a
  long answer is not a stall.
- **Root state.** ``root_state`` puts each run root in one class: progressing, waiting (pool,
  operator, idle poll), stalled (with the reason), idle (queue empty), not running.
- **Summary.** ``driver summary --since T [ROOT ...]`` is the operator's page after a window:
  verified objectives, integrations, parked objectives, attempts consumed, failure categories,
  model utilization and idle time, memory and swap, throughput, checkpoints.
"""

import json
import os
import threading
import time
import urllib.request
from pathlib import Path

from ..durable import atomic_json

HEARTBEAT_SECONDS = 60
STALL_SECONDS = 900  # work in flight with no session activity this long: stalled
MODEL_STALL_SECONDS = 600  # a processing slot with no decode progress this long
SLOW_TOKENS_PER_SECOND = 2.0
SAMPLE_SECONDS = 60


# ---- heartbeat (driver process)


class Heartbeat:
    def __init__(self, root: Path, every=HEARTBEAT_SECONDS):
        self.path = Path(root) / "runtime" / "heartbeat.json"
        self.every, self.started = every, time.time()
        self.current, self.since = "starting", self.started
        self._stop = threading.Event()

    def phase(self, text):
        if text != self.current:
            self.current, self.since = text, time.time()
            self.write()

    def write(self):
        try:
            atomic_json(self.path, {"time": time.time(), "pid": os.getpid(),
                                    "phase": self.current, "since": self.since,
                                    "started": self.started})  # fmt: skip
        except OSError:
            pass

    def start(self):
        self.write()

        def beat():
            while not self._stop.wait(self.every):
                self.write()

        threading.Thread(target=beat, daemon=True, name="heartbeat").start()
        return self

    def stop(self, final="ended"):
        self._stop.set()
        self.current = final
        self.write()


def read_heartbeat(root: Path) -> dict | None:
    try:
        return json.loads((Path(root) / "runtime" / "heartbeat.json").read_text())
    except (OSError, ValueError):
        return None


# ---- samples (bounded monitor process)


def memory() -> dict:
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, value = line.split(":", 1)
            info[name] = int(value.split()[0]) // 1024
    except (OSError, ValueError):
        return {}
    oom = None
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("oom_kill "):
                oom = int(line.split()[1])
    except (OSError, ValueError):
        pass
    return {"avail_mib": info.get("MemAvailable"),
            "swap_used_mib": (info.get("SwapTotal", 0) - info.get("SwapFree", 0)),
            "oom_kills": oom}  # fmt: skip


def _get(url, key, timeout=5):
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode(errors="replace")


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return int(pid) > 0


def disk(path: Path) -> dict:
    """Free space of the file system holding ``path`` (GiB): a multi-day run's transcripts and
    test trees grow (runs/ was 19 GB on 2026-11-17)."""
    import shutil

    try:
        return {"disk_free_gib": round(shutil.disk_usage(path).free / 2**30, 1)}
    except OSError:
        return {}


def sample(pool_state: Path) -> dict:
    """One observation of the pool and the host (loopback only, the pool's own key)."""
    out = {"t": round(time.time(), 1), "pool": None, "servers": {}, **memory(),
           **disk(Path(pool_state).parent)}
    try:
        record = json.loads((Path(pool_state) / "pool.json").read_text())
    except (OSError, ValueError):
        return out
    out["pool"] = {"state": record.get("state"), "deadline_at": record.get("deadline_at"),
                   "alive": _alive(record.get("pid"))}  # fmt: skip
    if record.get("state") != "ready" or not out["pool"]["alive"]:
        return out
    from ..pool_runtime import KEY_FILE

    # the key beside the pool state (runs/pool/api-key), whatever checkout this code runs from
    for path in (Path(pool_state).parent / "pool" / "api-key", KEY_FILE):
        try:
            key = path.read_text().strip()
            break
        except OSError:
            continue
    else:
        return out
    for name, port in (record.get("ports") or {}).items():
        base = f"http://127.0.0.1:{int(port)}"
        server = {}
        try:
            slots = json.loads(_get(base + "/slots", key))
            server["slots"] = [{"id": s.get("id"), "processing": bool(s.get("is_processing")),
                                "decoded": _decoded(s)} for s in slots]  # fmt: skip
        except (OSError, ValueError):
            server["slots"] = None
        try:
            for line in _get(base + "/metrics", key).splitlines():
                for metric, field in (("llamacpp:requests_processing", "processing"),
                                      ("llamacpp:requests_deferred", "deferred"),
                                      ("llamacpp:tokens_predicted_total", "predicted")):
                    if line.startswith(metric + " "):
                        server[field] = float(line.split()[1])
        except (OSError, ValueError):
            pass
        out["servers"][name] = server
    return out


def _decoded(slot) -> int | None:
    nxt = slot.get("next_token")
    if isinstance(nxt, list):
        nxt = nxt[0] if nxt else {}
    value = (nxt or {}).get("n_decoded")
    return int(value) if isinstance(value, (int, float)) else None


def samples_path(out_dir: Path, when=None) -> Path:
    return Path(out_dir) / f"samples-{time.strftime('%Y%m%d', time.localtime(when))}.jsonl"


def run_monitor(out_dir: Path, pool_state: Path, seconds: int, every=SAMPLE_SECONDS,
                sleep=time.sleep) -> int:  # fmt: skip
    """Append a sample every ``every`` seconds for ``seconds`` (at most 7 days), or until
    ``out_dir/STOP`` exists. Returns the number of samples written."""
    if not 1 <= seconds <= 7 * 86400:
        raise ValueError("a monitor runs for 1 s to 7 days")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "STOP").unlink(missing_ok=True)
    end, n = time.monotonic() + seconds, 0
    while time.monotonic() < end and not (out_dir / "STOP").exists():
        row = sample(pool_state)
        with samples_path(out_dir, row["t"]).open("a") as fh:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        atomic_json(out_dir / "latest.json", row)
        n += 1
        sleep(min(every, max(0.0, end - time.monotonic())))
    return n


def load_samples(out_dir: Path, since=0.0, until=None) -> list[dict]:
    rows = []
    for path in sorted(Path(out_dir).glob("samples-*.jsonl")):
        with path.open() as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a line cut by a crash
                if row.get("t", 0) >= since and (until is None or row["t"] <= until):
                    rows.append(row)
    return rows


# ---- analysis


def model_health(samples: list[dict], server: str, now=None, window=None) -> str:
    """``idle``, ``working``, ``slow`` or ``unresponsive`` for one server over the last
    ``window`` seconds (MODEL_STALL_SECONDS) of samples (``unknown`` without enough of them)."""
    span = window or MODEL_STALL_SECONDS
    now = samples[-1]["t"] if (now is None and samples) else (now or time.time())
    window = [s for s in samples if now - s["t"] <= span
              and server in s.get("servers", {})]  # fmt: skip
    if len(window) < 2 or window[-1]["t"] - window[0]["t"] < span * 0.8:
        return "unknown"
    first, last = window[0]["servers"][server], window[-1]["servers"][server]
    busy = [any(sl["processing"] for sl in (s["servers"][server].get("slots") or []))
            for s in window]  # fmt: skip
    if not any(busy):
        return "idle"
    tokens = (last.get("predicted") or 0) - (first.get("predicted") or 0)
    decoded_moved = _decoded_progress(window, server)
    if all(busy) and tokens <= 0 and not decoded_moved:
        return "unresponsive"
    rate = tokens / max(1.0, window[-1]["t"] - window[0]["t"])
    return "slow" if (tokens > 0 and rate < SLOW_TOKENS_PER_SECOND and all(busy)) else "working"


def _decoded_progress(window, server) -> bool:
    seen = {}
    for s in window:
        for sl in s["servers"][server].get("slots") or []:
            if sl.get("processing") and sl.get("decoded") is not None:
                seen.setdefault(sl["id"], set()).add(sl["decoded"])
    return any(len(v) > 1 for v in seen.values())


def utilization(samples: list[dict]) -> dict:
    """Per server: share of samples with any slot busy, with every slot busy, with deferred
    requests, and tokens decoded (counter deltas; a server restart resets its counter). Host:
    minimum available memory, maximum swap, swap growth, OOM kills during the window."""
    out = {"samples": len(samples), "servers": {}}
    if not samples:
        return out
    names = sorted({n for s in samples for n in s.get("servers", {})})
    for name in names:
        rows = [s["servers"][name] for s in samples if name in s.get("servers", {})]
        slots = [r.get("slots") or [] for r in rows]
        tokens, prev = 0.0, None
        for r in rows:
            value = r.get("predicted")
            if value is None:
                continue
            if prev is not None:
                tokens += value - prev if value >= prev else value
            prev = value
        n = max(1, len(rows))
        out["servers"][name] = {
            "busy": round(sum(any(x["processing"] for x in sl) for sl in slots) / n, 3),
            "all_slots": round(sum(bool(sl) and all(x["processing"] for x in sl)
                                   for sl in slots) / n, 3),
            "deferred": round(sum((r.get("deferred") or 0) > 0 for r in rows) / n, 3),
            "tokens": int(tokens)}  # fmt: skip
    avail = [s["avail_mib"] for s in samples if s.get("avail_mib") is not None]
    swap = [s["swap_used_mib"] for s in samples if s.get("swap_used_mib") is not None]
    oom = [s["oom_kills"] for s in samples if s.get("oom_kills") is not None]
    out["host"] = {"min_avail_mib": min(avail) if avail else None,
                   "max_swap_mib": max(swap) if swap else None,
                   "swap_growth_mib": (max(swap) - swap[0]) if swap else None,
                   "oom_kills": (oom[-1] - oom[0]) if oom else None}  # fmt: skip
    free = [s["disk_free_gib"] for s in samples if s.get("disk_free_gib") is not None]
    out["host"]["min_disk_free_gib"] = min(free) if free else None
    out["host"]["disk_used_gib"] = round(free[0] - free[-1], 1) if free else None
    pooled = [s for s in samples if (s.get("pool") or {}).get("state") == "ready"]
    out["pool_ready_share"] = round(len(pooled) / len(samples), 3)
    return out


def _newest_session_activity(root: Path) -> float | None:
    """mtime of the newest model-session event file of the root (sessions and plans)."""
    newest = None
    for pattern in ("inference/*/events.jsonl", "plans/*/round-*/*/events.jsonl",
                    "plans/*/replan-*/round-*/*/events.jsonl", "plans/*/*/events.jsonl"):
        for path in Path(root).glob(pattern):
            try:
                m = path.stat().st_mtime
            except OSError:
                continue
            newest = m if newest is None or m > newest else newest
    return newest


def root_state(root: Path, now=None, samples=None) -> tuple[str, str]:
    """(state, detail) of a run root: ``progressing``, ``waiting``, ``stalled``, ``idle``,
    ``not running``. ``samples``: recent monitor samples, for model health."""
    from ..storage import Store
    from .parking import queue_view
    from .supervise import records

    now = time.time() if now is None else now
    root = Path(root)
    starts = [r for r in records(root) if r.get("event") == "start"]
    alive = bool(starts) and _alive(starts[-1].get("pid"))
    views = queue_view(root) if (root / "engineering.json").exists() else []
    parked = [v["key"] for v in views if v["state"] == "parked"]
    if not alive:
        ended = [r for r in records(root) if r.get("event") == "supervision_ended"]
        detail = f"supervision {ended[-1].get('outcome')}" if ended else "no supervision"
        return "not running", detail + (f"; parked: {', '.join(parked)}" if parked else "")
    beat = read_heartbeat(root)
    if beat and now - beat.get("time", 0) > 5 * HEARTBEAT_SECONDS:
        return "stalled", f"driver heartbeat {round(now - beat['time'])} s old"
    phase = (beat or {}).get("phase", "")
    inflight, held = [], None
    db = root / "runtime" / "state.db"
    if db.exists():
        store = Store(db)
        try:
            inflight = [f"{r['key']} {r['kind']}" for r in store.db.execute(
                "SELECT t.key, a.kind FROM assignments a JOIN tasks t ON t.id=a.task_id "
                "WHERE a.ended IS NULL AND a.agent!='scheduler'")]  # fmt: skip
            held = store.db.execute("SELECT kind, data FROM events WHERE kind IN "
                                    "('dispatch_held','scheduler_started','claimed') "
                                    "ORDER BY seq DESC LIMIT 1").fetchone()  # fmt: skip
        finally:
            store.close()
    if inflight or phase.startswith(("replanning", "planning")):
        last = _newest_session_activity(root)
        age = now - last if last else None
        what = ", ".join(inflight) or phase
        if age is not None and age < STALL_SECONDS:
            return "progressing", f"{what}; last model activity {round(age)} s ago"
        if samples:
            health = {n: model_health(samples, n, now) for n in
                      sorted({k for s in samples for k in s.get("servers", {})})}
            bad = [n for n, h in health.items() if h == "unresponsive"]
            if bad:
                return "stalled", f"{what}; model server(s) unresponsive: {', '.join(bad)}"
            if any(h in ("working", "slow") for h in health.values()):
                return "progressing", (f"{what}; models decoding (no session event for "
                                       f"{round(age or 0)} s)")
        return "stalled", f"{what}; no model activity for {round(age or 0)} s"
    if held is not None and held["kind"] == "dispatch_held":
        return "waiting", "pool: " + json.loads(held["data"]).get("health", "not ready")
    queued = [v["key"] for v in views if v["state"] == "queued"]
    waiting = [v["key"] for v in views if v["state"] == "waiting"]
    if queued:
        return "waiting", f"idle poll; queued: {', '.join(queued)}"
    if parked or waiting:
        parts = ([f"operator: parked {', '.join(parked)}"] if parked else []) + (
            [f"dependencies: {', '.join(waiting)}"] if waiting else [])  # fmt: skip
        return "waiting", "; ".join(parts)
    return "idle", "queue empty"


def summary(roots, since: float, monitor_dir: Path | None = None, now=None) -> str:
    """The operator's page for a window (markdown)."""
    import sqlite3

    from .losses import rejection_kind
    from .parking import queue_view

    now = time.time() if now is None else now
    hours = max(1e-9, (now - since) / 3600)
    fmt = "%Y-%m-%d %H:%M"
    lines = [f"# Pipeline summary {time.strftime(fmt, time.localtime(since))} - "
             f"{time.strftime(fmt, time.localtime(now))} ({hours:.1f} h)", ""]
    samples = load_samples(monitor_dir, since, now) if monitor_dir else []
    totals = {"verified": 0, "integrated": 0, "parked": 0, "units": 0, "interrupted": 0}
    for root in roots:
        root = Path(root)
        state, detail = root_state(root, now, samples)
        lines.append(f"## {root.name}: {state}" + (f" ({detail})" if detail else ""))
        views = queue_view(root) if (root / "engineering.json").exists() else []
        counts = {}
        for v in views:
            counts[v["state"]] = counts.get(v["state"], 0) + 1
        if counts:
            lines.append("- queue: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
        for v in views:
            if v["state"] in ("parked", "failed", "running", "replanning", "waiting"):
                lines.append(f"  - {v['key']} [{v['state']}]"
                             + (f": {v['detail'][:220]}" if v["detail"] else ""))
        if (root / "objectives.db").exists():
            con = sqlite3.connect(f"file:{root / 'objectives.db'}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            try:
                for r in con.execute("SELECT objective, commit_id, verified, created FROM "
                                     "verifications WHERE created>=? ORDER BY created",
                                     (since,)):  # fmt: skip
                    mark = "VERIFIED" if r["verified"] else "verification failed"
                    lines.append(f"- {mark}: {r['objective']} at {r['commit_id'][:12]} "
                                 f"({time.strftime('%H:%M', time.localtime(r['created']))}; "
                                 f"goal {_provenance(root, r['objective'])})")
                    totals["verified"] += bool(r["verified"])
                try:
                    totals["parked"] += con.execute("SELECT count(*) FROM parkings WHERE "
                                                    "parked>=?", (since,)).fetchone()[0]
                except sqlite3.OperationalError:
                    pass  # recorded before D163
                active = {r["key"] for r in con.execute(
                    "SELECT key FROM objectives WHERE state='active'")}
                for c in con.execute("SELECT objective, max(created) AS t FROM checkpoints "
                                     "GROUP BY objective"):  # fmt: skip
                    if c["objective"] in active:
                        lines.append(f"- checkpoint: {c['objective']} last "
                                     f"{round((now - c['t']) / 60)} min ago")
            finally:
                con.close()
        db = root / "runtime" / "state.db"
        if db.exists():
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            kinds, causes = {}, {}
            try:
                for e in con.execute("SELECT kind, data FROM events WHERE time>=? AND kind IN "
                                     "('integrated','rejected','worker_recovered',"
                                     "'infrastructure_interrupted','attempt_budget_exhausted',"
                                     "'dispatch_stopped','escalated')", (since,)):  # fmt: skip
                    kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
                    if e["kind"] == "rejected":
                        cat = rejection_kind((json.loads(e["data"]).get("feedback") or [""])[0])
                        causes[cat] = causes.get(cat, 0) + 1
                units = con.execute("SELECT kind, agent, count(*) AS n, sum(coalesce(ended,?)"
                                    "-started) AS s FROM assignments WHERE started>=? GROUP BY "
                                    "kind, agent", (now, since)).fetchall()  # fmt: skip
            finally:
                con.close()
            totals["integrated"] += kinds.get("integrated", 0)
            totals["interrupted"] += kinds.get("worker_recovered", 0) + kinds.get(
                "infrastructure_interrupted", 0)
            totals["units"] += sum(u["n"] for u in units if u["kind"] == "implement")
            if kinds:
                lines.append("- events: " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())))
            if causes:
                lines.append("- rejections by cause: " + ", ".join(
                    f"{k} {n}" for k, n in sorted(causes.items(), key=lambda kv: -kv[1])))
            for u in units:
                lines.append(f"- units: {u['kind']} by {u['agent']}: {u['n']} "
                             f"({round((u['s'] or 0) / 60)} min)")
        lines.append("")
    lines += supply_lines(roots, since)
    lines.append("## Totals")
    lines.append(f"- verified objectives {totals['verified']} "
                 f"({totals['verified'] / hours:.2f}/h), integrated items "
                 f"{totals['integrated']} ({totals['integrated'] / hours:.2f}/h), parked "
                 f"{totals['parked']}, implementation units {totals['units']}, "
                 f"interruptions {totals['interrupted']}")
    if samples:
        u = utilization(samples)
        for name, s in u["servers"].items():
            lines.append(f"- {name}: busy {s['busy']:.0%} (idle {1 - s['busy']:.0%}), all slots "
                         f"busy {s['all_slots']:.0%}, requests deferred {s['deferred']:.0%}, "
                         f"{s['tokens']:,} tokens (counted when requests complete)")
        h = u.get("host") or {}
        lines.append(f"- host: min available {h.get('min_avail_mib')} MiB, max swap "
                     f"{h.get('max_swap_mib')} MiB (growth {h.get('swap_growth_mib')}), OOM "
                     f"kills {h.get('oom_kills')}; disk free at least {h.get('min_disk_free_gib')}"
                     f" GiB ({h.get('disk_used_gib')} GiB used in the window); pool ready "
                     f"{u['pool_ready_share']:.0%} of {u['samples']} samples")
    else:
        lines.append("- no monitor samples for the window (start `driver monitor`)")
    return "\n".join(lines) + "\n"


def _provenance(root: Path, key: str) -> str:
    """D173: who supplied an objective's goal (human, claude, flash-operator, automatic)."""
    from .supply import provenance

    try:
        return provenance(json.loads((Path(root) / "goals" / f"{key}.json").read_text()))
    except (OSError, ValueError):
        return "unrecorded"


def supply_lines(roots, since: float) -> list[str]:
    """D173/D177: admissions by provenance, the reserve, and automatic generation rounds."""
    from . import supply

    roots = [Path(r) for r in roots]
    if not roots:
        return []
    main = roots[0].resolve().parent.parent
    names = {r.name for r in roots}
    admitted = {}
    for e in supply.ledger(main):
        if e.get("event") in ("done", "recovered") and e["time"] >= since and \
                e.get("root") in names:  # fmt: skip
            admitted[e.get("provenance", "?")] = admitted.get(e.get("provenance", "?"), 0) + 1
    reserve = {}
    for path, _goal in supply.reserved(main):
        if path.parent.name in names:
            reserve[path.parent.name] = reserve.get(path.parent.name, 0) + 1
    rounds, reserved = 0, 0
    for f in (main / "runs" / "goalgen").glob("*-auto-*/auto-round.json"):
        if f.stat().st_mtime >= since:
            rounds += 1
            try:
                reserved += len(json.loads(f.read_text()).get("reserved") or [])
            except (OSError, ValueError):
                pass
    return ["## Goal supply",
            "- admitted from the reserve: " + (", ".join(f"{k} {n}" for k, n in
                                                        sorted(admitted.items())) or "none"),
            "- reserve now: " + (", ".join(f"{k} {n}" for k, n in sorted(reserve.items()))
                                 or "empty"),
            f"- automatic generation rounds finished: {rounds}, goals reserved by them: "
            f"{reserved}", ""]
