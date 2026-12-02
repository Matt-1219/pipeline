"""Local model artifact, resource admission, and bounded inference measurements."""

import json
import threading
import time
import urllib.request
from pathlib import Path

import psutil

ENDPOINT = "http://127.0.0.1:11434"
HEADROOM = 16 * 2**30
PINNED_OPERATIONAL_MODELS = {
    # Primary operational model (ADR-006): Q4_K_M, dense 27.3B, verified 2026-11-01.
    "qwen3.8:27b": "aaee06c39dcf2437cde036998d960e1fc1494b8191be7cc9657d01e509097813",
    # Coding-worker candidate under evaluation, not a default.
    "ornith-1.5:9b": "e5df7dcdd8a263994df62d610317e07be0d6af23f96fcbd8543273058fce575e",
}
# Provenance only: digests of models used by preserved historical evidence. Never
# admitted for new inference.
HISTORICAL_MODEL_DIGESTS = {
    "qwen3.5:35b-a3b": "3460ffeede5453ead027dbd2f821b12ad0aa3de54630971993babdb2165221f7",
}


def api(route, data=None, timeout=15):
    request = urllib.request.Request(
        ENDPOINT + route,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def ensure_operational_model(model):
    from .models import RETIRED_MODELS

    if model in RETIRED_MODELS:
        raise PermissionError(f"Model {model} is retired: {RETIRED_MODELS[model]}")
    if model not in PINNED_OPERATIONAL_MODELS:
        raise PermissionError("Model is not qualified for operational inference")
    tag = next((m for m in api("/api/tags")["models"] if m["name"] == model), None)
    if not tag or tag["digest"] != PINNED_OPERATIONAL_MODELS[model]:
        raise PermissionError("Installed model differs from the pinned artifact")
    loaded = api("/api/ps")["models"]
    demand = (
        2 * 2**30 if any(m["digest"] == tag["digest"] for m in loaded) else tag["size"] + 2 * 2**30
    )
    if psutil.virtual_memory().available < HEADROOM + demand:
        raise MemoryError("Inference rejected to preserve unified-memory headroom")
    return tag


def artifacts(output: Path):
    tags = api("/api/tags")["models"]
    memory = psutil.virtual_memory()
    result = {
        "observed_at": time.time(),
        "memory_total_bytes": memory.total,
        "available_bytes": memory.available,
        "reserve_bytes": HEADROOM,
        "models": [],
    }
    for tag in tags:
        details = api("/api/show", {"model": tag["name"]})
        info = details.get("model_info", {})
        result["models"].append(
            {
                **tag,
                "architecture_metadata": {
                    k: v
                    for k, v in info.items()
                    if not k.startswith("tokenizer") and not k.startswith("quantize.imatrix")
                },
                "capabilities": details.get("capabilities"),
            }
        )
    flash = next((m for m in tags if "flash-next" in m["name"]), None)
    if flash:
        result["strategic_admission"] = {
            "model": flash["name"],
            "digest": flash["digest"],
            "artifact_bytes": flash["size"],
            "full_residency_artifact_estimate_bytes": flash["size"],
            "available_after_reserve_bytes": max(0, memory.available - HEADROOM),
            "qualified": False,
            "runtime_load_attempted": False,
            "decision": "disabled_pending_memory_qualification",
            "reason": "Artifact alone exceeds full-residency admission budget; runtime "
            "allocation, KV/recurrent state and workspace buffers add demand. "
            "Artifact size is a conservative estimate, not measured peak RSS. "
            "No strategic swapping or autonomous strategic inference is implemented.",
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    return result


class ResourceSamples:
    def __init__(self, output: Path, interval=1):
        self.output, self.interval = output, interval
        self.stopped = threading.Event()
        self.thread = None

    def __enter__(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self):
        with self.output.open("a") as file:
            while not self.stopped.is_set():
                mem = psutil.virtual_memory()
                sample = {
                    "time": time.time(),
                    "available_bytes": mem.available,
                    "used_bytes": mem.used,
                    "swap_used_bytes": psutil.swap_memory().used,
                    "disk_free_bytes": psutil.disk_usage(str(self.output.parent)).free,
                }
                try:
                    sample["models"] = api("/api/ps", timeout=2)["models"]
                except Exception as exc:
                    sample["server_error"] = str(exc)
                file.write(json.dumps(sample) + "\n")
                file.flush()
                self.stopped.wait(self.interval)

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join(timeout=5)


def benchmark(model: str, output: Path):
    if "flash" in model.lower():
        raise PermissionError("Strategic inference disabled until memory qualification")
    ensure_operational_model(model)
    if psutil.virtual_memory().available < HEADROOM + 8 * 2**30:
        raise MemoryError("Insufficient memory headroom for worker benchmark")
    started = time.monotonic()
    with ResourceSamples(output.with_suffix(".samples.jsonl")):
        result = api(
            "/api/chat",
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain in 150 words how dependency ordering detects "
                        "cycles in a directed graph.",
                    }
                ],
                "stream": False,
                "think": False,
                "options": {"num_ctx": 8192, "num_predict": 256, "temperature": 0},
            },
            timeout=180,
        )
    report = {k: v for k, v in result.items() if k not in ("message", "context")}
    report["wall_seconds"] = time.monotonic() - started
    for key in ("eval", "prompt_eval"):
        duration = result.get(key + "_duration", 0)
        report[key + "_tokens_per_second"] = (
            result.get(key + "_count", 0) * 1e9 / duration if duration else None
        )
    report["resident_models"] = api("/api/ps")["models"]
    report["interpretation"] = "Single bounded request, 8K context. Not a concurrency benchmark."
    output.write_text(json.dumps(report, indent=2))
    return report


def concurrency_benchmark(model: str, output: Path, levels=(1, 2, 4, 6, 8), num_predict=256):
    """Client-side concurrency against the existing server configuration.

    Does not change server settings. Uses the operational 16K context so a resident
    model is not reloaded. Aborts a level if available memory reaches the reserve.
    """
    from concurrent.futures import ThreadPoolExecutor

    if "flash" in model.lower():
        raise PermissionError("Strategic inference disabled until memory qualification")
    if not levels or max(levels) > 8 or num_predict > 512:
        raise ValueError("Concurrency benchmark is bounded to 8 sessions and 512 tokens")
    ensure_operational_model(model)
    topics = [
        "cycle detection",
        "topological sorting",
        "lease fencing",
        "write-ahead logs",
        "idempotency keys",
        "git ref transactions",
        "container isolation",
        "backpressure",
    ]

    def one(i):
        started = time.monotonic()
        try:
            r = api(
                "/api/chat",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"Explain {topics[i]} in 200 words."}],
                    "stream": False,
                    "think": False,
                    "options": {"num_ctx": 16384, "num_predict": num_predict, "temperature": 0},
                },
                timeout=600,
            )
            return {
                "wall_seconds": time.monotonic() - started,
                "eval_count": r.get("eval_count", 0),
                "eval_seconds": r.get("eval_duration", 0) / 1e9,
                "prompt_eval_seconds": r.get("prompt_eval_duration", 0) / 1e9,
                "load_seconds": r.get("load_duration", 0) / 1e9,
            }
        except Exception as exc:
            return {"wall_seconds": time.monotonic() - started, "error": str(exc)}

    report = {
        "model": model,
        "server_config": "unchanged (OLLAMA_NUM_PARALLEL unset)",
        "num_ctx": 16384,
        "num_predict": num_predict,
        "levels": [],
    }
    with ResourceSamples(output.with_suffix(".samples.jsonl")):
        for n in levels:
            if psutil.virtual_memory().available < HEADROOM + 2 * 2**30:
                report["aborted"] = f"available memory below reserve before level {n}"
                break
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=n) as pool:
                runs = list(pool.map(one, range(n)))
            wall = time.monotonic() - started
            ok = [r for r in runs if "error" not in r]
            walls = sorted(r["wall_seconds"] for r in ok)
            report["levels"].append(
                {
                    "concurrency": n,
                    "errors": len(runs) - len(ok),
                    "batch_wall_seconds": wall,
                    "generated_tokens": sum(r["eval_count"] for r in ok),
                    "aggregate_tokens_per_second": sum(r["eval_count"] for r in ok) / wall,
                    "per_request_decode_tps_median": (
                        sorted(r["eval_count"] / r["eval_seconds"] for r in ok if r["eval_seconds"])
                        or [None]
                    )[len(ok) // 2]
                    if ok
                    else None,
                    "request_wall_min_median_max": [walls[0], walls[len(walls) // 2], walls[-1]]
                    if walls
                    else None,
                    "min_available_GiB_after": psutil.virtual_memory().available / 2**30,
                    "requests": runs,
                }
            )
            atomic_write(output, report)
    report["interpretation"] = (
        "Client-side concurrency with the existing server configuration. Requests beyond the "
        "server's parallel slots queue; rising latency with flat aggregate throughput means "
        "serialization. Short generations; not a sustained or long-context benchmark."
    )
    atomic_write(output, report)
    return report


def atomic_write(path: Path, value):
    from .durable import atomic_json

    atomic_json(path, value)
