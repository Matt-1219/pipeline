"""Contained Flash Next runtime qualification (ADR-008 protocol; user-approved 2026-11-01).

``watch`` holds the residency lock for its whole life, checks the preconditions,
launches upstream ``llama-server`` bound to 127.0.0.1 with the n-gram table lazily
memory-mapped, samples memory, and stops the server on any abort criterion or when
the stop file appears. ``measure`` runs the client-side measurements against that
server. ``measure-27b`` reloads qwen3.8:27b through the residency manager and asks
it the same planning prompt for comparison.

The limits below are the ADR-008 abort criteria. Do not loosen them to make a
qualification pass. This module never changes the shared Ollama service.
"""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .config import CONFIG, HOME, resolve
from .gguf_inventory import PLE_TABLE, _parse

GIB = 2**30
FLOOR = 20 * GIB  # kill when MemAvailable drops below this
SWAP_GROWTH = 2 * GIB  # kill when swap use grows by more than this
LOAD_DEADLINE = 600  # seconds until /health must be ok
MIN_START_AVAILABLE = 110 * GIB
MAX_WALL = 3600  # hard cap on the whole qualification
PORT = int(CONFIG["strategic"]["port"])
ROOT = HOME
SERVER = resolve(CONFIG["paths"]["llama_server"])
LOCK = ROOT / "runs" / "residency.lock"
OLLAMA = os.environ.get("PIPELINE_OLLAMA_URL", "http://127.0.0.1:11434")


def _strategic_blob() -> Path:
    """The strategic model's GGUF: ``roles.strategic.blob`` (a path) or its Ollama digest
    ``roles.strategic.blob_sha256`` in the configured Ollama blob store."""
    role = CONFIG["roles"]["strategic"]
    if role.get("blob"):
        return resolve(role["blob"])
    digest = role.get("blob_sha256") or "unconfigured"
    return resolve(CONFIG["paths"]["ollama_blobs"]) / f"sha256-{digest}"


FLASH_BLOB = _strategic_blob()

PLANNING_PROMPT = (
    "You are the strategic planner for a local multi-agent software platform that "
    "coordinates coding workers through a SQLite (WAL) coordination database and a "
    "protected Git repository with integration receipts. Objective: add a backup and "
    "restore drill covering the coordination database, the protected Git repository "
    "and the artifact manifest. Constraints: no network access, no privileged "
    "operations, no deletion of existing state, and every task must be verifiable by "
    "automated checks. Produce a plan of 3 to 6 tasks. Respond with only a JSON "
    'object of the form {"tasks": [{"id": "T1", "title": "...", "depends_on": [], '
    '"acceptance": ["..."], "risks": ["..."]}], "rationale": "..."} and no other text.'
)


def meminfo():
    values = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, rest = line.split(":", 1)
            values[key] = int(rest.split()[0]) * 1024
    return {
        "available": values["MemAvailable"],
        "swap_used": values["SwapTotal"] - values["SwapFree"],
        "cached": values["Cached"],
    }


def oom_kills():
    with open("/proc/vmstat") as f:
        for line in f:
            if line.startswith("oom_kill "):
                return int(line.split()[1])
    return 0


def process_memory(pid):
    out = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(("VmRSS:", "RssAnon:", "RssFile:", "RssShmem:")):
                    key, rest = line.split(":", 1)
                    out[key] = int(rest.split()[0]) * 1024
    except FileNotFoundError:
        pass
    return out


def breach(sample, baseline, ready, elapsed):
    """Return the abort reason for one sample, or None. Pure, for testing."""
    if sample["available"] < FLOOR:
        return "memory_floor"
    if sample["swap_used"] - baseline["swap_used"] > SWAP_GROWTH:
        return "swap_growth"
    if sample["oom_kill"] > baseline["oom_kill"]:
        return "kernel_oom"
    if not ready and elapsed > LOAD_DEADLINE:
        return "load_deadline"
    if elapsed > MAX_WALL:
        return "max_wall"
    return None


def mapped_resident(pid, path: Path, start, length):
    """Bytes of ``path`` the process has resident in its mappings, and of one range.

    Page-cache residency of the blob cannot be measured unprivileged: mincore()
    reports every page as resident for files the caller cannot write. The server's
    own mappings can be read: smaps Rss for the blob mappings, and pagemap present
    bits (PFNs are hidden, flags are not) over the n-gram table's address range.
    """
    page = os.sysconf("SC_PAGE_SIZE")
    target = str(path)
    total = in_range = 0
    try:
        with open(f"/proc/{pid}/smaps") as f:
            current = None
            for line in f:
                head = line.split()
                if "-" in head[0] and len(head) >= 5 and not head[0].endswith(":"):
                    lo, hi = (int(x, 16) for x in head[0].split("-"))
                    current = (lo, hi, int(head[2], 16)) if head[-1] == target else None
                    if current:
                        lo_f = max(start, current[2])
                        hi_f = min(start + length, current[2] + hi - lo)
                        if lo_f < hi_f:
                            in_range += _present(pid, lo + lo_f - current[2], hi_f - lo_f, page)
                elif current and head[0] == "Rss:":
                    total += int(head[1]) * 1024
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return total, in_range


def _present(pid, vaddr, length, page):
    first = vaddr // page
    count = (vaddr + length + page - 1) // page - first
    present = 0
    with open(f"/proc/{pid}/pagemap", "rb") as f:
        f.seek(first * 8)
        remaining = count
        while remaining:
            chunk = f.read(min(remaining, 1 << 20) * 8)
            if not chunk:
                break
            remaining -= len(chunk) // 8
            present += sum(1 for i in range(7, len(chunk), 8) if chunk[i] & 0x80)
    return present * page


def ple_range(blob: Path):
    """The byte range of the model's per-layer embedding table, the tensor served lazily
    (``--lazy-mode on``). A model without one has an empty range: nothing is tracked."""
    _, start, _, _, entries = _parse(blob)
    entry = next((e for e in entries if e["name"] == PLE_TABLE), None)
    if entry is None:
        return start, 0
    return start + entry["offset"], entry["stored_span_bytes"]


def http(url, data=None, timeout=900):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def preconditions():
    problems = []
    mem = meminfo()
    if mem["available"] < MIN_START_AVAILABLE:
        problems.append(f"MemAvailable {mem['available'] / GIB:.1f} GiB < 110 GiB")
    loaded = [m["name"] for m in http(OLLAMA + "/api/ps", timeout=10)["models"]]
    if loaded:
        problems.append(f"Ollama models loaded: {loaded}")
    busy = subprocess.run(
        ["pgrep", "-f", "pipeline (run|demo|evaluate)|sdk_runner|bin/llama-server"],
        capture_output=True,
        text=True,
    ).stdout.split()
    if busy:
        problems.append(f"platform or llama.cpp processes running: {busy}")
    return mem, loaded, problems


def watch(out: Path, port=PORT, ctx=16384):
    out.mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    stop_file.unlink(missing_ok=True)
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock = LOCK.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("residency lock is held: a platform model admission is in progress")
    mem, loaded, problems = preconditions()
    summary = {
        "protocol": "ADR-008",
        "blob": str(FLASH_BLOB),
        "limits": {
            "floor_GiB": FLOOR / GIB,
            "swap_growth_GiB": SWAP_GROWTH / GIB,
            "load_deadline_s": LOAD_DEADLINE,
            "max_wall_s": MAX_WALL,
            "min_start_available_GiB": MIN_START_AVAILABLE / GIB,
        },
        "start": {**{k: v / GIB for k, v in mem.items()}, "ollama_loaded": loaded},
        "preconditions_ok": not problems,
        "problems": problems,
    }
    if problems:
        summary["outcome"] = "refused"
        (out / "watch-summary.json").write_text(json.dumps(summary, indent=2))
        sys.exit(f"preconditions failed: {problems}")
    command = [
        str(SERVER), "-m", str(FLASH_BLOB), "-c", str(ctx), "--lazy-mode", "on",
        "--load-mode", "mmap", "-ngl", "all", "--parallel", "1", "--fit", "off",
        "--cache-ram", "0", "--no-webui", "--host", "127.0.0.1", "--port", str(port),
    ]  # fmt: skip
    summary["command"] = command
    ple_start, ple_len = ple_range(FLASH_BLOB)
    summary["ple_table"] = {"offset": ple_start, "bytes": ple_len}
    baseline = {**mem, "oom_kill": oom_kills()}
    log = (out / "server.log").open("w")
    t0 = time.monotonic()
    proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    ready_at = reason = None
    extremes = {
        "min_available": mem["available"], "max_swap_growth": 0, "max_rss": 0,
        "max_blob_mapped": 0, "max_ple_mapped": 0,
    }
    last_health = last_ps = last_cache = last_row = 0.0
    foreign = []
    with (out / "samples.jsonl").open("w") as samples:
        while True:
            now = time.monotonic()
            elapsed = now - t0
            sample = {**meminfo(), "oom_kill": oom_kills()}
            proc_mem = process_memory(proc.pid)
            extremes["min_available"] = min(extremes["min_available"], sample["available"])
            extremes["max_swap_growth"] = max(
                extremes["max_swap_growth"], sample["swap_used"] - baseline["swap_used"]
            )
            extremes["max_rss"] = max(extremes["max_rss"], proc_mem.get("VmRSS", 0))
            reason = breach(sample, baseline, ready_at is not None, elapsed)
            if reason:
                os.killpg(proc.pid, signal.SIGKILL)
                break
            if proc.poll() is not None:
                reason = f"server_exited_{proc.returncode}"
                break
            if stop_file.exists():
                reason = "stopped_by_measurement"
                os.killpg(proc.pid, signal.SIGTERM)
                break
            row = {"t": round(elapsed, 2), **sample, **proc_mem}
            if ready_at is None and now - last_health >= 1:
                last_health = now
                if healthy(port):
                    ready_at = elapsed
                    row["event"] = "ready"
            if now - last_ps >= 5:
                last_ps = now
                try:
                    names = [m["name"] for m in http(OLLAMA + "/api/ps", timeout=5)["models"]]
                except Exception as exc:
                    names = [f"error: {exc}"]
                row["ollama_loaded"] = names
                if names:
                    foreign.append({"t": round(elapsed, 1), "models": names})
            if now - last_cache >= 15:
                last_cache = now
                blob_mapped, ple_mapped = mapped_resident(proc.pid, FLASH_BLOB, ple_start, ple_len)
                row.update(blob_mapped_resident=blob_mapped, ple_mapped_resident=ple_mapped)
                extremes["max_blob_mapped"] = max(extremes["max_blob_mapped"], blob_mapped)
                extremes["max_ple_mapped"] = max(extremes["max_ple_mapped"], ple_mapped)
            if "event" in row or "ple_mapped_resident" in row or now - last_row >= 1:
                last_row = now
                samples.write(json.dumps(row) + "\n")
                samples.flush()
            time.sleep(0.25)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    stopped = time.monotonic()
    time.sleep(20)  # let the driver and kernel reclaim memory
    after = meminfo()
    summary.update(
        outcome="completed" if reason == "stopped_by_measurement" else "aborted",
        reason=reason,
        ready_seconds=ready_at,
        wall_seconds=stopped - t0,
        exit_code=proc.returncode,
        min_available_GiB=extremes["min_available"] / GIB,
        max_swap_growth_GiB=extremes["max_swap_growth"] / GIB,
        max_server_rss_GiB=extremes["max_rss"] / GIB,
        max_blob_mapped_resident_GiB=extremes["max_blob_mapped"] / GIB,
        max_ple_mapped_resident_GiB=extremes["max_ple_mapped"] / GIB,
        oom_kill_delta=oom_kills() - baseline["oom_kill"],
        ollama_loads_during_run=foreign,
        after_stop={
            **{k: v / GIB for k, v in after.items()},
            "available_below_start_GiB": (mem["available"] - after["available"]) / GIB,
        },
    )
    (out / "watch-summary.json").write_text(json.dumps(summary, indent=2))
    lock.close()
    print(json.dumps({k: summary[k] for k in ("outcome", "reason", "ready_seconds")}))


def check_plan(text):
    """Deterministic structural checks of a planning answer; not a quality score."""
    result = {"valid_json": False}
    body = text.strip()
    if "```" in body:
        body = body.split("```")[1].removeprefix("json").strip()
    if "{" in body:
        body = body[body.index("{") : body.rindex("}") + 1]
    try:
        plan = json.loads(body)
        tasks = plan["tasks"]
        ids = [t["id"] for t in tasks]
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    result.update(valid_json=True, task_count=len(tasks))
    known = set(ids)
    deps = {t["id"]: list(t.get("depends_on") or []) for t in tasks}
    result["unique_ids"] = len(known) == len(ids)
    result["dependencies_known"] = all(d in known for ds in deps.values() for d in ds)
    done, pending = set(), list(ids)
    while True:  # Kahn-style peel; leftovers mean a cycle
        ready = [i for i in pending if all(d in done for d in deps[i] if d in known)]
        if not ready:
            break
        done.update(ready)
        pending = [i for i in pending if i not in done]
    result["acyclic"] = not pending
    result["acceptance_every_task"] = all(t.get("acceptance") for t in tasks)
    result["within_3_to_6"] = 3 <= len(tasks) <= 6
    checks = ("unique_ids", "dependencies_known", "acyclic", "acceptance_every_task")
    result["passed"] = all(result[k] for k in checks + ("within_3_to_6",))
    return result


def _filler(chars):
    text = (ROOT / "docs" / "ARCHITECTURE.md").read_text()
    while len(text) < chars:
        text += text
    return text[:chars]


def measure(out: Path, port=PORT):
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + LOAD_DEADLINE + 30
    while not healthy(port):
        if time.monotonic() > deadline or (out / "watch-summary.json").exists():
            sys.exit("server never became healthy")
        time.sleep(2)
    results = {"inference": "actual_local", "runtime": "llama.cpp v0.8.0 llama-server"}

    def completion(name, prompt, n):
        t = time.monotonic()
        r = http(
            base + "/completion",
            {"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": False},
        )
        results[name] = {
            "wall_seconds": time.monotonic() - t,
            "timings": r.get("timings"),
            "tokens_predicted": r.get("tokens_predicted"),
            "tokens_evaluated": r.get("tokens_evaluated"),
            "text_head": r.get("content", "")[:300],
        }
        (out / "progress.json").write_text(json.dumps(results, indent=2))

    try:
        props = http(base + "/props", timeout=30)
        results["props"] = {
            k: props.get(k) for k in ("model_path", "total_slots", "build_info", "modalities")
        }
        results["props"]["n_ctx"] = props.get("default_generation_settings", {}).get("n_ctx")
        results["props"]["has_chat_template"] = bool(props.get("chat_template"))
        story = "Write a short technical note about write-ahead logging in SQLite.\n"
        completion("decode_cold", story, 256)
        completion("decode_warm", story, 256)
        long_prompt = _filler(12000) + "\nSummarize the above in one line:"
        completion("prefill", long_prompt, 16)
        completion("prefill_repeat", long_prompt, 16)
        t = time.monotonic()
        r = http(
            base + "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": PLANNING_PROMPT}],
                "max_tokens": 4096,
                "temperature": 0.2,
            },
        )
        message = r["choices"][0]["message"]
        results["planning"] = {
            "wall_seconds": time.monotonic() - t,
            "finish_reason": r["choices"][0].get("finish_reason"),
            "usage": r.get("usage"),
            "timings": r.get("timings"),
            "content": message.get("content"),
            "reasoning_chars": len(message.get("reasoning_content") or ""),
            "check": check_plan(message.get("content") or ""),
        }
    except Exception as exc:
        results["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        (out / "measurements.json").write_text(json.dumps(results, indent=2))
        (out / "STOP").write_text("measurement finished\n")
    print(json.dumps({"error": results["error"]} if "error" in results else {"ok": True}))


def measure_27b(out: Path):
    from .adapters.openhands import RESIDENCY_LOCK
    from .models import model_for
    from .residency import ResidencyManager

    model = model_for("manager")
    plan = ResidencyManager(RESIDENCY_LOCK).acquire(model, "manager")
    t = time.monotonic()
    r = http(
        OLLAMA + "/api/chat",
        {
            "model": model,
            "stream": False,
            "messages": [{"role": "user", "content": PLANNING_PROMPT}],
            "options": {"num_ctx": 16384, "num_predict": 4096, "temperature": 0.2},
        },
        timeout=1200,
    )
    message = r.get("message", {})
    eval_s = (r.get("eval_duration") or 0) / 1e9
    result = {
        "inference": "actual_local",
        "model": model,
        "residency_plan_reason": plan.reason,
        "wall_seconds": time.monotonic() - t,
        "done_reason": r.get("done_reason"),
        "eval_count": r.get("eval_count"),
        "prompt_eval_count": r.get("prompt_eval_count"),
        "decode_tok_s": r["eval_count"] / eval_s if eval_s else None,
        "content": message.get("content"),
        "reasoning_chars": len(message.get("thinking") or ""),
        "check": check_plan(message.get("content") or ""),
    }
    (out / "planning-27b.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["check"]))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="flash_qualification")
    parser.add_argument("command", choices=["watch", "measure", "measure-27b"])
    parser.add_argument("out", type=Path)
    # 2026-11-19: the same protocol at another context (abort criteria unchanged)
    parser.add_argument("--ctx", type=int, default=16384)
    args = parser.parse_args(argv)
    if args.command == "watch":
        watch(args.out, ctx=args.ctx)
        return
    {"measure": measure, "measure-27b": measure_27b}[args.command](args.out)


if __name__ == "__main__":
    main()
