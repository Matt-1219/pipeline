"""Model residency planning and switching on one unified-memory machine (ADR-007).

Not every model stays loaded. Role models are "resident" while the platform runs,
candidates are "on_demand", and the strategic model is "exclusive": it may load
only after every other model has been unloaded, and only once its role is enabled.

Safety rules:
- The Ollama service is shared. Only models this platform owns (its role models and
  worker candidates) are ever unloaded, and only through the normal client API
  (``keep_alive: 0``). Server configuration is never changed.
- A foreign resident model that blocks admission causes a refusal, never an eviction.
- Admission keeps the unified-memory reserve (``qualification.HEADROOM``).
- Switching takes an exclusive file lock so two coordinators cannot evict each other.
"""

import fcntl
import time
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from . import models

GIB = 2**30
# Admission estimate for an unloaded model beyond its artifact: KV cache at the 16K
# operational context, compute buffers and CUDA context. Once loaded, /api/ps sizes
# are used instead.
LOAD_OVERHEAD = 3 * GIB


def owned_models():
    return {r.model for r in models.ROLES.values()} | set(models.WORKER_CANDIDATES)


@dataclass
class Plan:
    model: str
    already_loaded: bool
    demand_bytes: int
    available_bytes: int
    reserve_bytes: int
    evict: list = field(default_factory=list)
    blocked_by_foreign: list = field(default_factory=list)
    admissible: bool = False
    reason: str = ""


def _eviction_rank(m):
    """Owned on-demand models go first, then resident ones; larger first."""
    role = next((r for r in models.ROLES.values() if r.model == m["name"]), None)
    return (role is not None and role.residency == "resident", -m.get("size", 0))


def plan(model, tags, loaded, available, reserve, exclusive=False):
    """Pure planning step: which owned models to evict so ``model`` fits.

    ``tags`` is /api/tags models, ``loaded`` is /api/ps models and ``available`` is
    MemAvailable in bytes. Evicting a model frees its reported resident size.
    """
    tag = next((t for t in tags if t["name"] == model), None)
    if tag is None:
        return Plan(model, False, 0, available, reserve, reason="model not installed")
    loaded_now = any(m["name"] == model for m in loaded)
    if loaded_now and not exclusive:
        return Plan(model, True, 0, available, reserve, admissible=True, reason="resident")
    demand = 0 if loaded_now else tag["size"] + LOAD_OVERHEAD
    others = [m for m in loaded if m["name"] != model]
    owned = owned_models()
    foreign = [m["name"] for m in others if m["name"] not in owned]
    p = Plan(model, loaded_now, demand, available, reserve, blocked_by_foreign=foreign)
    if exclusive:
        if foreign:
            p.reason = "exclusive load blocked by models this platform does not own"
            return p
        p.evict = [m["name"] for m in others]
        freed = sum(m.get("size", 0) for m in others)
        p.admissible = available + freed - demand >= reserve
        p.reason = "exclusive" if p.admissible else "insufficient memory even after eviction"
        return p
    if available - demand >= reserve:
        p.admissible, p.reason = True, "fits"
        return p
    freed = 0
    for m in sorted((m for m in others if m["name"] in owned), key=_eviction_rank):
        p.evict.append(m["name"])
        freed += m.get("size", 0)
        if available + freed - demand >= reserve:
            p.admissible, p.reason = True, "fits after evicting owned models"
            return p
    p.evict = []
    p.reason = "insufficient memory" + (" (foreign models resident)" if foreign else "")
    return p


class ResidencyManager:
    def __init__(self, lock_path: Path, api=None, available=None, reserve=None, poll=0.5):
        from . import qualification

        self.lock_path = lock_path
        self.api = api or qualification.api
        self.available = available or (lambda: psutil.virtual_memory().available)
        self.reserve = qualification.HEADROOM if reserve is None else reserve
        self.poll = poll

    def _unload(self, name, wait_seconds=60):
        self.api("/api/generate", {"model": name, "keep_alive": 0}, timeout=60)
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if all(m["name"] != name for m in self.api("/api/ps")["models"]):
                return
            time.sleep(self.poll)
        raise TimeoutError(f"{name} did not unload")

    def clear_for_external(self, min_available, wait_seconds=90):
        """Exclusive admission for a runtime outside Ollama (the strategic llama.cpp server).

        The caller must already hold the residency lock. Every owned model is unloaded
        through the client API; a resident foreign model is a refusal, never an
        eviction. Waits until MemAvailable reaches ``min_available``.
        """
        loaded = self.api("/api/ps")["models"]
        owned = owned_models()
        foreign = [m["name"] for m in loaded if m["name"] not in owned]
        if foreign:
            raise MemoryError(
                f"Exclusive load blocked by models this platform does not own: {foreign}"
            )
        evicted = []
        for m in loaded:
            self._unload(m["name"])
            evicted.append(m["name"])
        deadline = time.monotonic() + wait_seconds
        while self.available() < min_available:
            if time.monotonic() > deadline:
                raise MemoryError("Insufficient memory for the exclusive strategic runtime")
            time.sleep(self.poll)
        return evicted

    def acquire(self, model, role="worker"):
        """Make room for ``model`` and return the plan; refuse rather than overcommit."""
        if model in models.RETIRED_MODELS:
            raise PermissionError(f"Model {model} is retired")
        entry = models.ROLES.get(role)
        exclusive = entry is not None and entry.residency == "exclusive"
        if entry is not None and entry.backend != "ollama":
            raise PermissionError(f"Role {role!r} is served by {entry.backend}, not Ollama")
        if exclusive and not entry.enabled:
            raise PermissionError(f"Role {role!r} is disabled: {entry.note}")
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            p = plan(
                model,
                self.api("/api/tags")["models"],
                self.api("/api/ps")["models"],
                self.available(),
                self.reserve,
                exclusive=exclusive,
            )
            if not p.admissible:
                raise MemoryError(f"Residency refused for {model}: {p.reason}")
            for name in p.evict:
                self._unload(name)
            if p.evict and self.available() - p.demand_bytes < self.reserve:
                raise MemoryError(f"Residency refused for {model}: memory was not reclaimed")
            return p
