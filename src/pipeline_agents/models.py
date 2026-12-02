"""Model role assignments and residency classes, derived from ``config``.

The single source of truth for which model serves which role. Nothing else in the
platform names a model: change models in your ``pipeline.toml`` (see
docs/CONFIGURATION.md), not here.
"""

from dataclasses import dataclass

from .config import CONFIG

_ROLES = CONFIG["roles"]
_H = CONFIG["hierarchy"]

# The manager model: planners, plan reviewers, critics and referees.
PRIMARY = _ROLES["manager"]["model"]


@dataclass(frozen=True)
class Role:
    name: str
    model: str
    # Seconds for one bounded model conversation.
    conversation_timeout: int
    # Residency class: "resident" stays loaded while the platform runs, "on_demand" is
    # loaded per phase and may be evicted, "exclusive" requires every other model to be
    # unloaded first.
    residency: str
    enabled: bool = True
    note: str = ""
    # Serving runtime: Ollama, or a platform-owned llama.cpp server.
    backend: str = "ollama"


ROLES = {
    "strategic": Role(
        "strategic", _ROLES["strategic"]["model"], int(_ROLES["strategic"]["timeout"]),
        "exclusive", enabled=bool(_ROLES["strategic"].get("enabled", True)),
        note="Strategic planner on a platform-owned llama.cpp server; operator-initiated "
        "unless strategic.initiators says otherwise.",
        backend=_ROLES["strategic"].get("backend", "llama.cpp"),
    ),
    "manager": Role("manager", PRIMARY, int(_ROLES["manager"]["timeout"]), "resident"),
    "worker": Role("worker", _ROLES["worker"]["model"], int(_ROLES["worker"]["timeout"]),
                   "resident"),
    "reviewer": Role("reviewer", _ROLES["reviewer"]["model"], int(_ROLES["reviewer"]["timeout"]),
                     "resident"),
}

# Autonomy policy: who may start an operational strategic session. "scheduler"
# (unattended execution) must be added deliberately in the configuration.
STRATEGIC_INITIATORS = tuple(CONFIG["strategic"]["initiators"])

# Page reading (research documents): independent readers of page images (model, method
# label) and the model that checks an equation only one reader produced. Agreement counts
# only between readers of DIFFERENT model families (READER_FAMILIES). Configure readers you
# have under [research] in pipeline.toml; by default only the manager model reads pages.
_RESEARCH = CONFIG.get("research", {})
PAGE_READERS = tuple(tuple(r) for r in _RESEARCH.get("page_readers",
                                                      [[PRIMARY, "manager-vision"]]))
PAGE_VERIFIER = _RESEARCH.get("page_verifier", PRIMARY)
READER_FAMILIES = dict(_RESEARCH.get("reader_families", {"manager-vision": "manager",
                                                         "docling": "docling-codeformula"}))

# Worker models that may be evaluated, but are not defaults until measured.
WORKER_CANDIDATES = tuple(dict.fromkeys([_ROLES["worker"]["model"], PRIMARY]))

# The model of each logical coding agent. Agents sharing a model share one server (its
# weights loaded once, one slot per agent); the pool topology, the roster and the
# driver's server choice derive from this.
WORKER = _ROLES["worker"]["model"]
WORKER_ASSIGNMENT = {w["name"]: w.get("model") or WORKER for w in _H["workers"]}
# Pool server names of worker models (alphanumeric/hyphen, see pool_runtime.ServerSpec)
WORKER_SERVERS = {name: m["server"] for name, m in CONFIG["models"].items()
                  if m.get("server") and m["server"] != "manager"}

# Regional managers and their planning roles
MANAGERS = tuple(m["name"] for m in _H["managers"])
PLANNER = _H["planner"]
PLAN_REVIEWER = _H["plan_reviewer"]


def worker_server(model: str) -> str:
    """The pool server that serves a worker model."""
    if model in WORKER_SERVERS:
        return WORKER_SERVERS[model]
    if model in CONFIG["models"] or CONFIG["pool"]["mode"] == "external":
        # a server name derived from the model name (alphanumeric/hyphen)
        derived = "".join(c if c.isalnum() else "-" for c in model).strip("-")[:40]
        return "w-" + derived
    raise KeyError(f"{model} has no worker server (configure it under [models])")


# Models retired from new work (none by default). Retired models are refused by the
# residency and adapter layers.
RETIRED_MODELS: dict[str, str] = dict(CONFIG.get("retired_models", {}))


def model_for(role: str) -> str:
    entry = ROLES[role]
    if not entry.enabled:
        raise PermissionError(f"Role {role!r} is disabled: {entry.note}")
    return entry.model
