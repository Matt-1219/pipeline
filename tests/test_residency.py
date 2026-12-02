"""Residency planning and switching against a fake Ollama API (not inference evidence)."""

import pytest

from pipeline_agents import models
from pipeline_agents.residency import ResidencyManager, plan

GIB = 2**30
FLASH = "qwen3.8-flash-next:125b-a6b-q4_K_M"
TAGS = [
    {"name": "qwen3.8:27b", "size": 17 * GIB},
    {"name": "ornith-1.5:9b", "size": 6 * GIB},
    {"name": FLASH, "size": 112 * GIB},
    {"name": "someone-else:70b", "size": 40 * GIB},
]


class FakeOllama:
    def __init__(self, loaded, available, tags=TAGS):
        self.loaded = dict(loaded)
        self.free = available
        self.tags = tags
        self.unloaded = []

    def available(self):
        return self.free

    def api(self, route, data=None, timeout=15):
        if route == "/api/tags":
            return {"models": self.tags}
        if route == "/api/ps":
            return {"models": [{"name": n, "size": s} for n, s in self.loaded.items()]}
        if route == "/api/generate":
            # Only the standard client unload request is ever sent.
            assert data == {"model": data["model"], "keep_alive": 0}
            self.free += self.loaded.pop(data["model"])
            self.unloaded.append(data["model"])
            return {"done": True}
        raise AssertionError(route)


def manager(tmp_path, fake):
    return ResidencyManager(
        tmp_path / "residency.lock", api=fake.api, available=fake.available, reserve=16 * GIB
    )


def test_resident_model_needs_no_switch(tmp_path):
    fake = FakeOllama({"qwen3.8:27b": 18 * GIB}, 40 * GIB)
    p = manager(tmp_path, fake).acquire("qwen3.8:27b", "manager")
    assert p.already_loaded and not p.evict and not fake.unloaded


def test_load_fits_without_eviction(tmp_path):
    fake = FakeOllama({"qwen3.8:27b": 18 * GIB}, 60 * GIB)
    p = manager(tmp_path, fake).acquire("ornith-1.5:9b", "worker")
    assert p.admissible and not p.evict and not fake.unloaded


def test_owned_candidate_is_evicted_when_needed(tmp_path):
    fake = FakeOllama({"ornith-1.5:9b": 8 * GIB}, 30 * GIB)
    p = manager(tmp_path, fake).acquire("qwen3.8:27b", "worker")
    assert p.evict == ["ornith-1.5:9b"] and fake.unloaded == ["ornith-1.5:9b"]


def test_foreign_models_are_never_unloaded(tmp_path):
    fake = FakeOllama({"someone-else:70b": 40 * GIB}, 20 * GIB)
    with pytest.raises(MemoryError, match="foreign"):
        manager(tmp_path, fake).acquire("qwen3.8:27b", "manager")
    assert fake.unloaded == [] and "someone-else:70b" in fake.loaded


def test_strategic_role_is_never_admitted_through_ollama(tmp_path):
    # The General is served by the platform-owned llama.cpp runtime (ADR-011), never Ollama.
    fake = FakeOllama({"qwen3.8:27b": 18 * GIB}, 90 * GIB)
    with pytest.raises(PermissionError, match="llama.cpp"):
        manager(tmp_path, fake).acquire(FLASH, "strategic")
    assert fake.unloaded == []
    assert models.ROLES["strategic"].enabled  # enabled, yet still never via Ollama


def test_external_exclusive_admission_unloads_owned_only(tmp_path):
    fake = FakeOllama({"qwen3.8:27b": 18 * GIB, "ornith-1.5:9b": 6 * GIB}, 95 * GIB)
    assert manager(tmp_path, fake).clear_for_external(110 * GIB) == ["qwen3.8:27b", "ornith-1.5:9b"]
    assert fake.loaded == {} and fake.free == 119 * GIB
    fake = FakeOllama({"someone-else:70b": 40 * GIB}, 70 * GIB)
    with pytest.raises(MemoryError, match="does not own"):
        manager(tmp_path, fake).clear_for_external(110 * GIB)
    assert fake.unloaded == []


def test_full_gguf_residency_never_admissible():
    loaded = [{"name": "qwen3.8:27b", "size": 18 * GIB}, {"name": "ornith-1.5:9b", "size": 8 * GIB}]
    # 112 GiB artifact + overhead cannot fit a ~121 GiB pool while keeping a 16 GiB reserve.
    p = plan(FLASH, TAGS, loaded, 95 * GIB, 16 * GIB, exclusive=True)
    assert p.evict == ["qwen3.8:27b", "ornith-1.5:9b"] and not p.admissible
    foreign = loaded + [{"name": "someone-else:70b", "size": 1}]
    p = plan(FLASH, TAGS, foreign, 500 * GIB, 0, exclusive=True)
    assert not p.admissible and p.blocked_by_foreign == ["someone-else:70b"]


def test_exclusive_switch_mechanics_when_enabled(tmp_path, monkeypatch):
    """Mechanics only. Enabling the strategic role for real requires ADR-008 approval."""
    roles = dict(models.ROLES)
    roles["strategic"] = models.Role("strategic", FLASH, 1, "exclusive", enabled=True)
    monkeypatch.setattr(models, "ROLES", roles)
    tags = [t if t["name"] != FLASH else {**t, "size": 80 * GIB} for t in TAGS]
    fake = FakeOllama({"qwen3.8:27b": 18 * GIB}, 85 * GIB, tags)
    p = manager(tmp_path, fake).acquire(FLASH, "strategic")
    assert p.evict == ["qwen3.8:27b"] and fake.unloaded == ["qwen3.8:27b"]


def test_retired_model_cannot_be_admitted(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "RETIRED_MODELS", {"qwen3.5:35b-a3b": "retired by the operator"})
    fake = FakeOllama({}, 100 * GIB)
    with pytest.raises(PermissionError, match="retired"):
        manager(tmp_path, fake).acquire("qwen3.5:35b-a3b")
