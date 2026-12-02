"""Pool topology and decode admission, from ``config`` (the manager server and one server
per distinct worker model).

- one **manager** server (``roles.manager.model``) with ``pool.manager_parallel`` slots,
  shared by every regional manager, critic and referee;
- one server per distinct coding-agent model, one slot per concurrent agent assigned to it.

``WORKER_SLOTS`` (``$PIPELINE_WORKER_SLOTS`` overrides the configuration) is the number of
concurrent coding agents. Decode admission (``DECODE_BUDGET``/``DECODE_COST``) bounds how
many streams decode at once: a dense manager model saturates its aggregate decode rate
with one stream on unified-memory hosts, so a manager stream costs more than a worker one.
"""

import os
from pathlib import Path

from .config import CONFIG, HOME
from .models import PRIMARY, WORKER

_POOL = CONFIG["pool"]
_H = CONFIG["hierarchy"]

ROOT_DIR = HOME
POOL_STATE = Path(os.environ.get("PIPELINE_POOL_STATE") or HOME / "runs" / "pool-host")
REASONING_BUDGET = int(_POOL["manager_reasoning"])
WORKER_SLOTS = int(os.environ.get("PIPELINE_WORKER_SLOTS", _H["worker_slots"]))
DECODE_BUDGET = int(os.environ.get("PIPELINE_DECODE_BUDGET", _H["decode_budget"]))
DECODE_COST = dict(_H["decode_cost"])
WORKER_REASONING_BUDGET = int(_POOL["worker_reasoning"])
MANAGER_CTX_PER_SLOT = int(_POOL["manager_ctx"])
WORKER_CTX_PER_SLOT = int(_POOL["worker_ctx"])
MANAGER_PARALLEL = int(_POOL["manager_parallel"])


def _manager_spec() -> dict:
    spec = {"name": "manager", "model": PRIMARY, "parallel": MANAGER_PARALLEL,
            "ctx_per_slot": MANAGER_CTX_PER_SLOT, "reasoning_budget": REASONING_BUDGET}
    speculative = _POOL.get("manager_speculative") or ""
    if speculative and speculative in (CONFIG["models"].get(PRIMARY, {}).get("speculative")
                                       or ()):
        spec.update(speculative=speculative, draft_max=int(_POOL["manager_draft_max"]))
    if int(_POOL.get("manager_cache_ram_mib") or 0):
        spec["cache_ram_mib"] = int(_POOL["manager_cache_ram_mib"])
    return spec


# The base topology: the manager server and the default worker model's server.
TOPOLOGY = [
    _manager_spec(),
    {"name": CONFIG["models"].get(WORKER, {}).get("server") or "worker", "model": WORKER,
     "parallel": WORKER_SLOTS, "reasoning_budget": WORKER_REASONING_BUDGET},
]
