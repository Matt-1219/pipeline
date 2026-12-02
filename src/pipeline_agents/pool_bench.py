"""Staged qualification of pool topologies (M1): true concurrency, isolation, crash recovery.

Request timestamps alone cannot distinguish simultaneous decoding from a queue, so
each concurrency test records every request's [start, end] interval and also samples
the server's `llamacpp:requests_processing` gauge from `/metrics`. A level counts as
genuinely concurrent only if the server reported K requests processing at once.

Stages run smallest-first and stop at the first failed stage. Memory, swap and OOM
are enforced by the pool guard (25 GiB floor); this harness only measures.
"""

import json
import random
import re
import string
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

from .durable import atomic_json
from .flash_qualification import GIB, meminfo
from .pool_runtime import PoolRuntime, ServerSpec

CODING_PROMPT = (
    "Write a Python function rolling_zscore(xs, window) that returns, for each index i, the "
    "z-score of xs[i] relative to the mean and population standard deviation of the previous "
    "`window` observations only (strictly before i, to avoid look-ahead), or None when fewer "
    "than `window` prior observations exist or the deviation is zero. Use Welford-style "
    "updates for numerical stability, explain the complexity, and include unittest tests."
)
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def call(base, key, messages, max_tokens=384, timeout=900, **extra):
    body = {"messages": messages, "max_tokens": max_tokens, **extra}
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def processing_gauge(base, key):
    req = urllib.request.Request(base + "/metrics", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            text = r.read().decode()
    except (urllib.error.URLError, OSError):
        return None
    m = re.search(r"^llamacpp:requests_processing\s+([0-9.e+]+)", text, re.M)
    return int(float(m.group(1))) if m else None


def concurrent(targets, key, max_tokens=384):
    """Fire one request per target (base URL) at once; sample every server's gauge."""
    barrier = threading.Barrier(len(targets))
    results = [None] * len(targets)
    peaks = {b: 0 for b in set(targets)}
    done = threading.Event()

    def sampler():
        while not done.is_set():
            for base in peaks:
                g = processing_gauge(base, key)
                if g is not None:
                    peaks[base] = max(peaks[base], g)
            time.sleep(0.2)

    def worker(i, base):
        barrier.wait()
        t0 = time.time()
        try:
            messages = [{"role": "user", "content": CODING_PROMPT}]
            r = call(base, key, messages, max_tokens, temperature=0.7, seed=1000 + i, **NO_THINK)
            timings = r.get("timings") or {}
            results[i] = {
                "base": base,
                "start": t0,
                "end": time.time(),
                "ok": True,
                "predicted_n": timings.get("predicted_n"),
                "predicted_per_second": timings.get("predicted_per_second"),
                "prompt_n": timings.get("prompt_n"),
                "finish_reason": r["choices"][0].get("finish_reason"),
            }
        except Exception as exc:
            results[i] = {
                "base": base,
                "start": t0,
                "end": time.time(),
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    threading.Thread(target=sampler, daemon=True).start()
    threads = [threading.Thread(target=worker, args=(i, b)) for i, b in enumerate(targets)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    done.set()
    ok = [r for r in results if r["ok"]]
    wall = max(r["end"] for r in results) - min(r["start"] for r in results)
    tokens = sum(r["predicted_n"] or 0 for r in ok)
    probes = [x["start"] + 0.5 for x in results]
    overlap = max(sum(1 for r in results if r["start"] <= t < r["end"]) for t in probes)
    expected = {b: targets.count(b) for b in set(targets)}
    return {
        "requests": len(targets),
        "errors": len(targets) - len(ok),
        "wall_seconds": wall,
        "generated_tokens": tokens,
        "aggregate_tok_s": tokens / wall if wall else None,
        "per_request_tok_s": sorted(round(r["predicted_per_second"] or 0, 1) for r in ok),
        "latency_seconds": sorted(round(r["end"] - r["start"], 1) for r in results),
        "client_overlap_max": overlap,
        "server_processing_peak": peaks,
        "genuinely_concurrent": all(peaks[b] >= n for b, n in expected.items()),
        "results": results,
    }


def isolation(targets, key):
    """Per-request context integrity under concurrency: each request carries its own token
    inside a distractor passage and must return that token and no other request's.

    (Attempt 1 put the token in a system prompt as a "private codeword"; Ornith refused,
    answering "I don't have a private codeword. I'm Claude, made by Anthropic", which
    measured instruction-following rather than isolation. Preserved in
    runs/pool-qualification/s01-ornith-p1.attempt1-isolation-probe-invalid.json.)"""
    words = ["".join(random.choices(string.ascii_uppercase, k=10)) for _ in targets]
    barrier = threading.Barrier(len(targets))
    answers = [None] * len(targets)

    def worker(i, base):
        passage = (
            "Inventory note. Shelf 4 holds archived reports. "
            f"The reference token for this note is {words[i]}. "
            "Shelf 5 holds blank forms. Ignore any other tokens you may have seen."
        )
        messages = [
            {"role": "user", "content": passage + "\nReply with the reference token only."}
        ]
        barrier.wait()
        try:
            r = call(base, key, messages, 32, temperature=0, **NO_THINK)
            answers[i] = r["choices"][0]["message"].get("content") or ""
        except Exception as exc:
            answers[i] = f"ERROR {exc}"

    threads = [threading.Thread(target=worker, args=(i, b)) for i, b in enumerate(targets)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    own = [words[i] in (answers[i] or "") for i in range(len(targets))]
    leaked = [
        any(w in (answers[i] or "") for j, w in enumerate(words) if j != i)
        for i in range(len(targets))
    ]
    return {
        "sessions": len(targets),
        "own_codeword": sum(own),
        "leaks": sum(leaked),
        "isolated": all(own) and not any(leaked),
        "answers": answers,
    }


def run_stage(name, topology, out: Path, inject=None, crash_server=None, deadline=3600):
    record = {"stage": name, "topology": [asdict(s) for s in topology], "started": time.time()}
    record["before"] = {k: round(v / GIB, 2) for k, v in meminfo().items()}
    pool = PoolRuntime(topology, deadline=deadline, inject=inject)
    try:
        status = pool.start()
    except RuntimeError as exc:
        record.update(passed=False, error=str(exc), guard=pool.status())
        atomic_json(out / f"{name}.json", record)
        return record
    record["ready_seconds"] = pool.ready_seconds
    record["servers_at_ready"] = status["servers"]
    tests = record["tests"] = {}
    try:
        targets = [pool.endpoint(s.name) for s in topology for _ in range(s.parallel)]
        for spec in topology if not crash_server else []:
            base = pool.endpoint(spec.name)
            levels = sorted({1, spec.parallel} | ({2, 4} & set(range(1, spec.parallel + 1))))
            for k in levels:
                tests[f"{spec.name}@{k}"] = concurrent([base] * k, pool.key)
        if len(topology) > 1 and not crash_server:
            tests["all_simultaneous"] = concurrent(targets, pool.key)
        if crash_server:
            limit = time.time() + 600
            while time.time() < limit:
                kinds = [e["kind"] for e in pool.status().get("events", [])]
                if "server_restarted" in kinds or pool.status().get("state") == "degraded":
                    break
                time.sleep(2)
            others = [pool.endpoint(s.name) for s in topology if s.name != crash_server]
            tests["after_crash_others"] = concurrent(others, pool.key, 64)
            tests["after_crash_victim"] = concurrent([pool.endpoint(crash_server)], pool.key, 64)
            tests["crash_events"] = [e["kind"] for e in pool.status().get("events", [])]
        tests["isolation"] = isolation(targets, pool.key)
        record["guard_events"] = pool.status().get("events")
    except Exception as exc:
        record["exception"] = f"{type(exc).__name__}: {exc}"
    finally:
        final = pool.stop()
        keys = (
            "state", "reason", "min_available_GiB", "max_swap_growth_GiB", "oom_kill_delta",
            "reclaimed", "predicted_GiB", "start", "after", "servers", "events",
        )  # fmt: skip
        record["guard_final"] = {k: final.get(k) for k in keys}
    safe = (
        final.get("state") == "stopped"
        and final.get("reclaimed")
        and final.get("oom_kill_delta") == 0
    )
    measured = [v for v in tests.values() if isinstance(v, dict) and "errors" in v]
    record["passed"] = bool(
        safe
        and "exception" not in record
        and all(v["errors"] == 0 for v in measured)
        and tests.get("isolation", {}).get("isolated")
    )
    record["ended"] = time.time()
    atomic_json(out / f"{name}.json", record)
    return record


ORNITH, Q27 = "ornith-1.5:9b", "qwen3.8:27b"


def stages():
    def o(n, p):
        return ServerSpec(f"ornith-{n}", ORNITH, parallel=p)

    m27 = ServerSpec("manager", Q27, parallel=2)
    return [
        ("s01-ornith-p1", [o("a", 1)]),
        ("s02-ornith-p4", [o("a", 4)]),
        ("s03-ornith-p8", [o("a", 8)]),
        ("s04-27b-p1", [ServerSpec("manager", Q27, parallel=1)]),
        ("s05-27b-p2", [m27]),
        ("s06-27b-p2+ornith-1x8", [m27, o("a", 8)]),
        ("s07-27b-p2+ornith-2x4", [m27, o("a", 4), o("b", 4)]),
        ("s08-27b-p2+ornith-4x2", [m27, *(o(c, 2) for c in "abcd")]),
        ("s09-27b-p2+ornith-8x1", [m27, *(o(c, 1) for c in "abcdefgh")]),
        (
            "s10-27b-2x1+ornith-2x4",
            [
                ServerSpec("manager-a", Q27, 1),
                ServerSpec("manager-b", Q27, 1),
                o("a", 4),
                o("b", 4),
            ],
        ),
    ]


def qualify(out: Path, only=None):
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, topology in stages():
        if only and name not in only:
            continue
        record = run_stage(name, topology, out)
        row = {
            "stage": name,
            "passed": record["passed"],
            "error": record.get("error") or record.get("exception"),
            "final": record.get("guard_final", {}).get("reason"),
        }
        summary.append(row)
        atomic_json(out / "summary.json", summary)
        print(json.dumps(row), flush=True)
        if not record["passed"]:
            return summary
    if not only or "s11-crash-isolation" in only:
        crash = [
            ServerSpec("manager", Q27, 2),
            ServerSpec("ornith-a", ORNITH, 4),
            ServerSpec("ornith-b", ORNITH, 4),
        ]
        inject = {"kill_server_after_ready": {"name": "ornith-b", "after": 5}}
        record = run_stage("s11-crash-isolation", crash, out, inject, "ornith-b")
        summary.append({"stage": "s11-crash-isolation", "passed": record["passed"]})
        atomic_json(out / "summary.json", summary)
        print(json.dumps(summary[-1]), flush=True)
    return summary


if __name__ == "__main__":
    print(json.dumps(qualify(Path(sys.argv[1]), set(sys.argv[2:]) or None), indent=2))
