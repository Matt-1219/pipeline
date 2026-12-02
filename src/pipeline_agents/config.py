"""Deployment configuration: models, hierarchy, pool, paths and policies.

Everything machine- or deployment-specific is read here, once, from a TOML file:

1. ``$PIPELINE_CONFIG`` if set;
2. otherwise ``<home>/pipeline.toml`` if it exists;
3. otherwise the built-in defaults below, which are the **full-scale** configuration
   (two regional managers and six concurrent coding agents on a 128 GB unified-memory host).

The home directory (``$PIPELINE_HOME``; otherwise the source checkout when running from one;
otherwise the current directory) holds all durable state under ``<home>/runs``.

Only the keys a file sets override the defaults; tables merge recursively. The loaded
configuration is validated at import, so a bad file fails before any process starts.
``python -m pipeline_agents.config`` prints the effective configuration.
"""

import copy
import json
import os
import sys
import tomllib
from pathlib import Path

GIB = 2**30

DEFAULTS: dict = {
    "paths": {
        # llama.cpp's llama-server (and llama-fit-params beside it); relative to home
        "llama_server": "runtimes/llama.cpp/build/bin/llama-server",
        # Ollama's blob store: models may be referenced by their Ollama sha256 digest
        "ollama_blobs": "/usr/share/ollama/.ollama/models/blobs",
        # Optional: a directory of documents (PDF, text, Markdown, notebooks) for research
        # retrieval. Empty: research retrieval is unavailable and planners work without it.
        "research_library": "",
        # Optional: an operator-maintained bibliography index for research_registry seeding
        "research_index": "",
    },
    "roles": {
        # The strategic planner (on demand, exclusive: the pool is stopped while it runs).
        "strategic": {"model": "qwen3.8-flash-next:125b-a6b-q4_K_M", "backend": "llama.cpp",
                      "timeout": 1800, "enabled": True, "blob": "", "blob_sha256": ""},
        "manager": {"model": "qwen3.8:27b", "timeout": 900},
        "worker": {"model": "ornith-1.5:9b", "timeout": 900},
        "reviewer": {"model": "qwen3.8:27b", "timeout": 600},
    },
    "hierarchy": {
        # Regional managers: planners, reviewers and referees. At least two are required:
        # a plan is never reviewed by the manager that wrote it.
        "managers": [
            {"name": "manager-research", "specialization": "research and mathematics"},
            {"name": "manager-engineering", "specialization": "engineering and experiments"},
        ],
        "planner": "manager-engineering",
        "plan_reviewer": "manager-research",
        # Coding agents (at most 8). ``model`` is optional (default: roles.worker.model);
        # agents sharing a model share one server, one slot per agent.
        "workers": [
            {"name": "worker-1", "specialization": "builder: primary implementation"},
            {"name": "worker-2", "specialization": "builder: independent implementation"},
            {"name": "worker-3", "specialization": "builder: interfaces and integration"},
            {"name": "worker-4", "specialization": "builder: performance optimization"},
            {"name": "worker-5", "specialization": "verification: independent test construction"},
            {"name": "worker-6", "specialization": "verification: specification conformance"},
            {"name": "worker-7", "specialization": "verification: edge cases and simulation"},
            {"name": "worker-8", "specialization": "verification: adversarial testing"},
        ],
        # Concurrent coding agents (the first N workers of the roster)
        "worker_slots": 6,
        # Combined decode admission: a manager stream costs 4 units, a worker stream 1
        "decode_budget": 6,
        "decode_cost": {"manager": 4, "worker": 1},
        # Optional: manager -> [workers] (default: workers dealt round-robin to the managers).
        # Used by cross-region peer review.
        "regions": {},
    },
    # Who reviews a coding agent's candidate (review_routing.py): "manager" (the live-verified
    # default), "peer" (another coding agent; a manager settles repeated rejections) or
    # "peer_then_manager" (both must approve the same candidate).
    "review": {
        "policy": "manager",
        "prefer_cross_model": True,
        "prefer_cross_region": True,
        "escalate_after": 2,
        "reassign_after_rejection": True,
        # coding-agent attempts before a manager implements the task itself (default: 1 under
        # "manager", 3 under the peer policies)
        "worker_attempts": None,
    },
    # Pool-qualified models. A model is referenced by ``path`` (a GGUF file) or by
    # ``ollama_sha256`` (a blob of the local Ollama store). The memory projection (MiB) comes
    # from a metadata-only llama-fit-params run: weights, KV cache per 16K-token slot, compute.
    # ``sha256`` pins a ``path`` file (verified before every start; empty: not pinned).
    "models": {
        "qwen3.8:27b": {
            "ollama_sha256": "f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d",
            "weights_mib": 15770, "kv_per_slot_mib": 1173, "compute_mib": 597,
            "projector_sha256": "ac3714bfdddeca31351f2752bf1a63f266f4df87c0b68c895e44945ca704448e",
            "projector_mib": 1200, "speculative": ["draft-mtp"]},
        "ornith-1.5:9b": {
            "ollama_sha256": "852922174ee4f76621df26105333f1dfe2171cdfb60ebe5a4b013836681a8a77",
            "weights_mib": 5357, "kv_per_slot_mib": 562, "compute_mib": 581,
            "projector_sha256": "2635637dd72b4d39a97331373a73366b69a0a6a14151b2a1da0a97b311e2461f",
            "projector_mib": 1200, "server": "ornith"},
    },
    "pool": {
        # "managed": platform-owned llama.cpp servers (memory admission, hash pins, guards).
        # "external": OpenAI-compatible endpoints you run yourself (experimental; no
        # memory guards, see docs/CONFIGURATION.md).
        "mode": "managed",
        "floor_gib": 25,            # stop every server if MemAvailable falls below this
        "admission_margin_gib": 2,
        "swap_growth_gib": 2,
        "swap_ceiling_gib": 4,
        "port_base": 18100,
        "manager_parallel": 2,      # manager server slots (one stream decodes at a time)
        "manager_ctx": 49152,       # tokens per manager slot in engineering runs
        "worker_ctx": 32768,        # tokens per worker slot
        "manager_reasoning": 3072,
        "worker_reasoning": 2048,
        "manager_speculative": "draft-mtp",  # "" to disable (model must support it)
        "manager_draft_max": 3,
        "manager_cache_ram_mib": 8192,
        "max_deadline_hours": 12,
        # external mode only: server name -> {url, model}; one entry per topology server
        # ("manager" and each coding-agent model's server, see `pipeline driver topology`)
        "endpoints": {},
        # external mode only: allow non-loopback URLs (must be https)
        "allow_remote": False,
        # external mode only: environment variable holding the API key (empty: no key)
        "api_key_env": "",
    },
    "memory_governor": {
        # campaign/dispatch memory levels (GiB of MemAvailable)
        "warning_gib": 35, "critical_gib": 25, "emergency_gib": 20, "recovery_gib": 45,
    },
    "strategic": {
        # Who may start a strategic session. "operator" only by default; adding
        # "scheduler" lets an unattended session start strategic windows (requires an
        # authorization record as well; see docs/SECURITY.md).
        "initiators": ["operator"],
        "port": 18080,
    },
    "campaign": {
        # Optional external operator tick (e.g. a coding assistant run headless). Empty:
        # disabled. A list of argv strings; {state} and {main} are substituted.
        "operator_tick_command": [],
        "operator_tick_hours": 4,
    },
    "sandbox": {
        "engineering_image": "pipeline-eng-sandbox:1",
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) and key != "endpoints":
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _checkout() -> Path | None:
    candidate = Path(__file__).resolve().parents[2]
    pyproject = candidate / "pyproject.toml"
    if pyproject.exists() and 'name = "pipeline-agents"' in pyproject.read_text():
        return candidate
    return None


def home() -> Path:
    if os.environ.get("PIPELINE_HOME"):
        return Path(os.environ["PIPELINE_HOME"]).expanduser().resolve()
    return _checkout() or Path.cwd().resolve()


def config_path() -> Path | None:
    if os.environ.get("PIPELINE_CONFIG"):
        return Path(os.environ["PIPELINE_CONFIG"]).expanduser().resolve()
    candidate = home() / "pipeline.toml"
    return candidate if candidate.exists() else None


class ConfigError(ValueError):
    pass


def validate(cfg: dict) -> dict:
    h = cfg["hierarchy"]
    managers = [m["name"] for m in h["managers"]]
    workers = [w["name"] for w in h["workers"]]
    if len(managers) < 2 or len(set(managers)) != len(managers):
        raise ConfigError("hierarchy.managers needs at least two distinct managers")
    if h["planner"] not in managers or h["plan_reviewer"] not in managers:
        raise ConfigError("hierarchy.planner and plan_reviewer must name configured managers")
    if h["planner"] == h["plan_reviewer"]:
        raise ConfigError("the plan reviewer must not be the planner")
    if not 1 <= len(workers) <= 8 or len(set(workers)) != len(workers):
        raise ConfigError("hierarchy.workers: 1-8 distinct coding agents")
    if any(not w.startswith("worker-") for w in workers):
        raise ConfigError("coding agent names start with 'worker-'")
    if not 1 <= int(h["worker_slots"]) <= len(workers):
        raise ConfigError("hierarchy.worker_slots must be between 1 and the number of workers")
    models = cfg["models"]
    for role in ("manager", "worker", "reviewer"):
        if cfg["roles"][role]["model"] not in models and cfg["pool"]["mode"] == "managed":
            raise ConfigError(f"roles.{role}.model {cfg['roles'][role]['model']!r} is not in "
                              "[models] (managed pools serve configured models only)")
    for name, m in models.items():
        if not (m.get("path") or m.get("ollama_sha256")):
            raise ConfigError(f"models.{name!r} needs a path or an ollama_sha256")
        if m.get("path") and len(m.get("sha256") or "") != 64:
            raise ConfigError(f"models.{name!r}: a path model needs its sha256 (64 hex digits); "
                              "the pool verifies every model file before it starts")
        for key in ("weights_mib", "kv_per_slot_mib", "compute_mib"):
            if not isinstance(m.get(key), int) or m[key] < 0:
                raise ConfigError(f"models.{name!r}.{key} (MiB, an integer) is required")
        server = m.get("server") or ""
        if server and not server.replace("-", "").isalnum():
            raise ConfigError(f"models.{name!r}.server must be alphanumeric/hyphen")
    if cfg["pool"]["mode"] not in ("managed", "external"):
        raise ConfigError("pool.mode is 'managed' or 'external'")
    from .review_routing import ReviewPolicy

    try:
        ReviewPolicy.from_config(cfg.get("review"))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"review: {exc}") from exc
    for manager, members in (h.get("regions") or {}).items():
        if manager not in managers or any(w not in workers for w in members):
            raise ConfigError("hierarchy.regions maps configured managers to configured workers")
    if not set(cfg["strategic"]["initiators"]) <= {"operator", "scheduler"}:
        raise ConfigError("strategic.initiators may contain 'operator' and 'scheduler' only")
    return cfg


def load(path: Path | None = None) -> dict:
    path = path if path is not None else config_path()
    cfg = DEFAULTS
    if path is not None:
        with open(path, "rb") as fh:
            cfg = _merge(DEFAULTS, tomllib.load(fh))
    return validate(copy.deepcopy(cfg))


HOME = home()
CONFIG_FILE = config_path()
CONFIG = load(CONFIG_FILE)


def resolve(path: str) -> Path:
    """A configured path: absolute, ``~``-expanded, or relative to the home directory."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else HOME / p


if __name__ == "__main__":
    print(f"# home: {HOME}\n# config file: {CONFIG_FILE or '(built-in defaults)'}",
          file=sys.stderr)
    print(json.dumps(CONFIG, indent=1))
