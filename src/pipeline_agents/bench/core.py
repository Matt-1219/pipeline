"""Coding-model benchmarks (D212, 2026-11-21).

Three parts, used by the campaign's exclusive maintenance jobs (the 27B pool is down):

- ``tasks``: the pre-registered task set. Every goal of the four campaign roots that was verified
  against hidden tests and has at most two work items, replayed from the goal's recorded base
  commit. A deterministic split (sha256 of the key) puts about a third in the holdout. The
  registry (``bench/tasks-<date>.json``, tracked) holds identifiers and hashes only: the tests
  stay in the run roots, and the hidden part is never shown to a candidate.
- ``smoke``: the safe loading sequence of the user's directive (section 3.4) for ONE model:
  governor admission with the model's conservative projection; one pool host with only that
  server; the load peak; a short and a coding inference with decode and prefill rates; sustained
  memory; stop; reclamation confirmed. A run that reaches the governor's critical level is
  stopped and its configuration quarantined.
- ``run``: a suite. ``parallel`` sessions at once on one server (shared weights, one slot each),
  each an ``EngineerSession`` with the worker limits and tools (the production worker loop),
  scored by the goal's full acceptance tests (visible and hidden) in the sandbox.
"""

import hashlib
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import CONFIG
from ..durable import atomic_json

GIB = 2**30
# Run roots (names under <home>/runs) whose verified goals form the benchmark task set
# (``bench.roots`` in pipeline.toml).
ROOTS = tuple(CONFIG.get("bench", {}).get("roots", ()))
MAX_ITEMS = 2
READY_TIMEOUT = 900
LIVE_WAIT = 2 * 3600  # a live-server suite waits this long for the pool to return
SERVER = "cand"
SMOKE_PROMPT = "Reply with the single word OK."
CODING_PROMPT = ("Write a Python 3 function `median_abs_deviation(xs)` returning the median "
                 "absolute deviation of a non-empty list of floats (raise ValueError on an empty "
                 "list). Return only the code in one ```python block.")  # fmt: skip
TASK_NOTE = ("\n\nThe acceptance tests below were written and validated with the goal. Further "
             "tests of the same requirements, which you do not see, decide the task: implement "
             "every requirement as stated, not only what the visible tests exercise.")


def _sha(text) -> str:
    return hashlib.sha256(str(text).encode()).hexdigest()


# ---- 1. the task registry


def collect(main: Path, roots=ROOTS) -> list[dict]:
    from ..context_pack import HIDDEN_MARKER
    from ..engineering.objectives import Objectives
    from ..engineering.parking import objective_verified

    out = []
    for name in roots:
        root = Path(main) / "runs" / name
        if not (root / "objectives.db").exists():
            continue
        obj = Objectives(root / "objectives.db")
        try:
            for path in sorted((root / "goals").glob("*.json")):
                goal = json.loads(path.read_text())
                key = path.stem
                acceptance = str(goal.get("acceptance") or "")
                base_file = root / "goals" / f"{key}.base"
                if HIDDEN_MARKER not in acceptance or not base_file.exists():
                    continue
                if int(goal.get("max_items") or 99) > MAX_ITEMS:
                    continue
                if obj.objective(key, missing_ok=True) is None or not objective_verified(obj, key):
                    continue
                split = "holdout" if int(_sha(key), 16) % 3 == 0 else "dev"
                out.append({"id": f"{name}/{key}", "root": name, "key": key,
                            "base": base_file.read_text().strip(), "split": split,
                            "max_items": goal.get("max_items"),
                            "provenance": (goal.get("generated") or {}).get("provenance")
                            or goal.get("provenance"),
                            "description_sha256": _sha(goal.get("description")),
                            "acceptance_sha256": _sha(acceptance)})  # fmt: skip
        finally:
            obj.close()
    return out


def load_tasks(registry: Path, split=None) -> list[dict]:
    tasks = json.loads(Path(registry).read_text())["tasks"]
    return [t for t in tasks if split in (None, "all") or t["split"] == split]


# ---- pool control (the pool host is the only way a model is loaded)


def _meminfo() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        out[k] = int(v.split()[0]) * 1024
    return {"available": out["MemAvailable"], "swap_used": out["SwapTotal"] - out["SwapFree"]}


class Sampler(threading.Thread):
    """Memory every second while a model is loaded; stops the pool on the critical level."""

    def __init__(self, stop_pool, critical_gib=25.0):
        super().__init__(daemon=True)
        self.stop_pool, self.critical = stop_pool, critical_gib * GIB
        self.rows, self.halt, self.tripped = [], threading.Event(), None

    def run(self):
        while not self.halt.wait(1.0):
            m = _meminfo()
            self.rows.append({"t": time.time(), **m})
            recent = [r["available"] for r in self.rows[-10:]]
            if len(recent) >= 3 and statistics.median(recent) < self.critical and not self.tripped:
                self.tripped = f"median available {statistics.median(recent) / GIB:.1f} GiB"
                self.stop_pool()

    def min_available(self):
        return min((r["available"] for r in self.rows), default=None)


def start_pool(main: Path, topology: list, seconds: int, python=sys.executable):
    state = Path(main) / "runs" / "pool-host"
    (state / "STOP").unlink(missing_ok=True)
    log = (Path(main) / "runs" / "bench" / "pool.log").open("a")
    try:
        return subprocess.Popen([python, "-m", "pipeline_agents.pool_host", str(state),
                                 json.dumps(topology), str(seconds)], cwd=main, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
    finally:
        log.close()


def wait_ready(main: Path, proc, timeout=READY_TIMEOUT) -> dict | None:
    from ..pool_host import read

    state = Path(main) / "runs" / "pool-host"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return None
        record = read(state)
        if record is not None:
            return record
        time.sleep(2)
    return None


def stop_pool(main: Path, proc, wait=180):
    (Path(main) / "runs" / "pool-host" / "STOP").write_text("bench end")
    try:
        proc.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


def _chat(endpoint, key, prompt, max_tokens):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0.2}).encode()  # fmt: skip
    req = urllib.request.Request(f"{endpoint}/v1/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())
    msg = data["choices"][0]["message"]
    timings = data.get("timings") or {}
    # a reasoning model may spend the whole budget before answering: record how much of it
    # went to reasoning, so an empty answer is not read as a broken model (11-21 smokes)
    return {"seconds": round(time.time() - t0, 2), "text": (msg.get("content") or "")[:1500],
            "reasoning_chars": len(msg.get("reasoning_content") or ""),
            "finish_reason": data["choices"][0].get("finish_reason"),
            "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
            "decode_tps": timings.get("predicted_per_second"),
            "prefill_tps": timings.get("prompt_per_second")}


# ---- 2. smoke (the safe loading sequence)


def smoke(main: Path, model: str, parallel=1, ctx=32768, seconds=1800) -> dict:
    from ..campaign.governor import Governor, quarantine, quarantined
    from ..pool_host import endpoint
    from ..pool_runtime import ServerSpec

    main = Path(main).resolve()
    campaign = main / "runs" / "campaign"
    config = f"{model}:p{parallel}:c{ctx}"
    spec = ServerSpec(SERVER, model, parallel=parallel, ctx_per_slot=ctx)
    spec.validate()
    out = {"model": model, "parallel": parallel, "ctx": ctx, "config": config,
           "predicted_gib": round(spec.predicted_bytes() / GIB, 2), "time": time.time()}
    if quarantined(campaign, config):
        out["refused"] = "quarantined"
        return _save_smoke(main, out)
    gov = Governor(campaign)
    for _ in range(4):
        gov.sample()
        time.sleep(1)
    ok, why = gov.admit(config, spec.predicted_bytes(), measured=False)
    out["admission"] = why
    if not ok:
        out["refused"] = why
        return _save_smoke(main, out)
    before = _meminfo()
    out["available_before_gib"] = round(before["available"] / GIB, 2)
    topology = [{"name": SERVER, "model": model, "parallel": parallel, "ctx_per_slot": ctx}]
    proc = start_pool(main, topology, seconds)
    sampler = Sampler(lambda: (main / "runs" / "pool-host" / "STOP").write_text("critical"))
    sampler.start()
    t0 = time.time()
    try:
        record = wait_ready(main, proc)
        out["load_seconds"] = round(time.time() - t0, 1)
        out["min_available_load_gib"] = round((sampler.min_available() or 0) / GIB, 2)
        if record is None:
            out["error"] = "the pool did not become ready"
            return out
        ep, key = endpoint(record, SERVER), record["key"]
        out["inference"] = {"short": _chat(ep, key, SMOKE_PROMPT, 16),
                            "coding": _chat(ep, key, CODING_PROMPT, 700)}  # fmt: skip
        settle = time.time() + 30
        while time.time() < settle and not sampler.tripped:
            time.sleep(1)
        out["sustained_available_gib"] = round(_meminfo()["available"] / GIB, 2)
    except Exception as exc:  # noqa: BLE001 - recorded; the pool is stopped below
        out["error"] = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        stop_pool(main, proc)
        sampler.halt.set()
        out["min_available_gib"] = round((sampler.min_available() or 0) / GIB, 2)
        out["peak_used_gib"] = round((before["available"] - (sampler.min_available()
                                                              or before["available"])) / GIB, 2)
        deadline = time.time() + 120
        while time.time() < deadline and _meminfo()["available"] < before["available"] - 4 * GIB:
            time.sleep(2)
        after = _meminfo()
        out["available_after_gib"] = round(after["available"] / GIB, 2)
        out["reclaimed"] = after["available"] >= before["available"] - 4 * GIB
        out["swap_growth_gib"] = round((after["swap_used"] - before["swap_used"]) / GIB, 3)
        if sampler.tripped:
            out["tripped"] = sampler.tripped
            quarantine(campaign, config, f"bench smoke reached the critical level: "
                                         f"{sampler.tripped}")  # fmt: skip
        _save_smoke(main, out)
    return out


def _save_smoke(main, out):
    folder = Path(main) / "runs" / "bench" / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    atomic_json(folder / f"{out['model'].replace(':', '_')}-p{out['parallel']}-{stamp}.json", out)
    return out


# ---- 3. suites


def run_task(main: Path, task: dict, client, folder: Path) -> dict:
    """One candidate attempt at one task, scored by the goal's full acceptance tests."""
    from ..context_pack import visible_checks
    from ..engineering.adapter import WORKER_LIMITS
    from ..engineering.driver import config, layout_of
    from ..engineering.fastpath import scope_for
    from ..engineering.goalgen import _main_sources
    from ..engineering.session import EngineeringTask, EngineerSession
    from ..engineering.testrun import Profile, TestService
    from ..engineering.workspace import Workspace

    root = Path(main) / "runs" / task["root"]
    cfg = config(root)
    goal = json.loads((root / "goals" / f"{task['key']}.json").read_text())
    if _sha(goal.get("acceptance")) != task["acceptance_sha256"]:
        return {"task": task["id"], "status": "registry_mismatch"}
    base = task["base"]
    acceptance = str(goal["acceptance"])
    work = Path(main) / "runs" / "bench" / "work" / task["root"]
    work.mkdir(parents=True, exist_ok=True)
    tests = TestService(root / "repo.git", Profile.from_dict(cfg.get("profile")), work)
    scope = scope_for(_main_sources(root, base), goal["description"], goal.get("title", ""))
    eng = EngineeringTask(issue=goal["description"].rstrip() + TASK_NOTE, scope=tuple(scope),
                          acceptance=visible_checks(acceptance))  # fmt: skip
    ws = Workspace.from_repo(root / "repo.git", base, layout=layout_of(cfg))
    t0 = time.time()
    result = EngineerSession(ws, client, folder, eng, tests, WORKER_LIMITS, commit=base).run()
    seconds = round(time.time() - t0, 1)
    row = {"task": task["id"], "split": task["split"], "status": result.status,
           "seconds": seconds, "files": sorted(result.files),
           "steps": result.outcome.get("steps"), "prompt_tokens":
           result.outcome.get("prompt_tokens"), "completion_tokens":
           result.outcome.get("completion_tokens")}  # fmt: skip
    if not result.files:
        row.update(passed=0, failed=None, verified=False)
        return row
    report = tests.run(base, result.files, [], {"test_goal.py": acceptance})
    outcomes = list(report.outcomes.values())
    row.update(passed=outcomes.count("pass"), failed=len(outcomes) - outcomes.count("pass"),
               reported=report.reported,
               verified=bool(report.reported and outcomes and all(o == "pass" for o in outcomes)))
    return row


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (round(centre - half, 3), round(centre + half, 3))


def run_suite(main: Path, model: str, registry: Path, split="dev", trials=1, parallel=4,
              ctx=32768, reasoning=1024, seconds=4 * 3600, limit=None,
              live_server=None) -> dict:
    from ..campaign.governor import Governor
    from ..engineering.toolloop import PoolClient
    from ..pool_host import endpoint, slot_context
    from ..pool_runtime import ServerSpec

    main = Path(main).resolve()
    spec = ServerSpec(SERVER, model, parallel=parallel, ctx_per_slot=ctx,
                      reasoning_budget=reasoning)  # fmt: skip
    spec.validate()
    gov = Governor(main / "runs" / "campaign")
    for _ in range(4):
        gov.sample()
        time.sleep(1)
    if live_server:
        # a server of the running pool (its model is already loaded and admitted): no new
        # memory is asked for; the sessions share its slots with production work
        ok, why = gov.last["level"] == "normal", f"live pool server {live_server}"
    else:
        ok, why = gov.admit(f"{model}:p{parallel}:c{ctx}", spec.predicted_bytes(),
                            measured=False)  # fmt: skip
    stamp = time.strftime("%Y%m%dT%H%M%S")
    folder = main / "runs" / "bench" / "runs" / f"{stamp}-{model.replace(':', '_')}-p{parallel}"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"model": model, "parallel": parallel, "ctx": ctx, "reasoning": reasoning,
            "live_server": live_server,
            "split": split, "trials": trials, "registry": str(registry), "admission": why,
            "registry_sha256": _sha(Path(registry).read_text()), "started": time.time()}
    atomic_json(folder / "meta.json", meta)
    if not ok:
        return {**meta, "refused": why}
    tasks = load_tasks(registry, split)[:limit]
    jobs = [(t, n) for n in range(trials) for t in tasks]
    from ..pool_host import read

    server = live_server or SERVER
    proc = None if live_server else start_pool(main, [
        {"name": SERVER, "model": model, "parallel": parallel, "ctx_per_slot": ctx,
         "reasoning_budget": reasoning}], seconds)  # fmt: skip
    sampler = Sampler((lambda: None) if live_server else (
        lambda: (main / "runs" / "pool-host" / "STOP").write_text("critical")))
    sampler.start()
    rows = []
    lock = threading.Lock()
    try:
        if live_server:  # the live pool may be down for a Flash window: wait for it
            record, deadline = None, time.time() + LIVE_WAIT
            while record is None and time.time() < deadline:
                fresh = read(main / "runs" / "pool-host")
                if fresh is not None and live_server in (fresh.get("ports") or {}):
                    record = fresh
                else:
                    time.sleep(30)
        else:
            record = wait_ready(main, proc)
        if record is None:
            return {**meta, "error": "the pool did not become ready"}
        if live_server and live_server not in (record.get("ports") or {}):
            return {**meta, "error": f"the live pool has no server {live_server}"}

        def one(job):
            task, trial = job
            nonlocal record
            if live_server:  # a live pool goes down for Flash windows: wait, never fail a task
                deadline = time.time() + LIVE_WAIT
                while time.time() < deadline:
                    fresh = read(main / "runs" / "pool-host")
                    if fresh is not None and live_server in (fresh.get("ports") or {}):
                        record = fresh
                        break
                    time.sleep(30)
            client = PoolClient(endpoint(record, server), record["key"], temperature=0.2,
                                reasoning_budget=reasoning,
                                ctx_per_slot=slot_context(record, server))  # fmt: skip
            sub = folder / "sessions" / f"{task['id'].replace('/', '__')}-t{trial}"
            try:
                row = run_task(main, task, client, sub)
            except Exception as exc:  # noqa: BLE001 - one failed attempt, recorded
                row = {"task": task["id"], "status": "error",
                       "error": f"{type(exc).__name__}: {exc}"[:400], "verified": False}
            row["trial"] = trial
            with lock:
                rows.append(row)
                with (folder / "results.jsonl").open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
            return row

        with ThreadPoolExecutor(max_workers=parallel) as pool:
            list(pool.map(one, jobs))
    finally:
        if proc is not None:
            stop_pool(main, proc)
        sampler.halt.set()
    k = sum(1 for r in rows if r.get("verified"))
    summary = {**meta, "ended": time.time(), "attempts": len(rows), "verified": k,
               "rate": round(k / len(rows), 3) if rows else None, "wilson95": wilson(k, len(rows)),
               "min_available_gib": round((sampler.min_available() or 0) / GIB, 2),
               "tripped": sampler.tripped,
               "mean_seconds": round(statistics.fmean(r.get("seconds") or 0 for r in rows), 1)
               if rows else None}  # fmt: skip
    atomic_json(folder / "summary.json", summary)
    return summary
