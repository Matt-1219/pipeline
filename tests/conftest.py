"""Failure retention for the test suite (2026-11-19).

On 2026-11-18 one full-suite run had a single failure that did not reproduce, and only its
summary line was kept, so the failing test could not even be named. Every run now leaves a
durable record of each failure, whatever the command line:

- ``runs/testlogs/failures.jsonl`` (or ``$PIPELINE_TESTLOG_DIR``): one line per failed phase
  with the test id, phase, duration, full traceback, captured output, the run id, the
  run's random seed, the environment (Python, host load, available memory, git HEAD) and
  the command that reruns that test alone;
- ``runs/testlogs/sessions.jsonl``: one line per run (id, seed, counts, failed ids, wall
  time), so "930 passed" and "1 failed" runs can be told apart afterwards.

Each test starts with ``random`` seeded from the run seed and its own id
(``PIPELINE_TEST_SEED`` reproduces a run's seeds). Nothing here changes a test's outcome.
"""

import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_RUN = {"failed": [], "counts": {}}


def _log_dir() -> Path:
    path = Path(os.environ.get("PIPELINE_TESTLOG_DIR") or ROOT / "runs" / "testlogs")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _append(name, entry):
    try:
        with (_log_dir() / name).open("a") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    except OSError:  # a read-only checkout must not fail the run
        pass


def _available_gib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 2**20, 1)
    except OSError:
        return None
    return None


def _head():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def pytest_sessionstart(session):
    seed = os.environ.get("PIPELINE_TEST_SEED") or str(int(time.time() * 1000) % 2**31)
    _RUN.update(id=os.environ.get("PIPELINE_TEST_RUN") or
                f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}",
                seed=int(seed), started=time.time(), head=_head(),
                args=list(session.config.invocation_params.args))  # fmt: skip


@pytest.fixture(autouse=True)
def _seeded(request):
    digest = hashlib.sha256(f"{_RUN.get('seed', 0)}:{request.node.nodeid}".encode()).hexdigest()
    random.seed(int(digest[:12], 16))
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    key = f"{report.when}:{report.outcome}"
    _RUN["counts"][key] = _RUN["counts"].get(key, 0) + 1
    if not report.failed:
        return
    _RUN["failed"].append(item.nodeid)
    try:
        load = os.getloadavg()
    except OSError:
        load = None
    _append("failures.jsonl", {
        "run": _RUN.get("id"), "time": time.time(), "test": item.nodeid, "phase": report.when,
        "duration": round(report.duration, 3), "seed": _RUN.get("seed"),
        "traceback": str(report.longrepr)[-20000:],
        "stdout": report.capstdout[-4000:], "stderr": report.capstderr[-4000:],
        "log": report.caplog[-4000:],
        "environment": {"python": sys.version.split()[0], "loadavg": load,
                        "available_gib": _available_gib(), "cpus": os.cpu_count(),
                        "head": _RUN.get("head"), "cwd": os.getcwd(),
                        "invocation": _RUN.get("args")},
        "rerun": f"PIPELINE_TEST_SEED={_RUN.get('seed')} .venv/bin/pytest -p no:cacheprovider "
                 f"-rf '{item.nodeid}'"})  # fmt: skip


def pytest_sessionfinish(session, exitstatus):
    _append("sessions.jsonl", {
        "run": _RUN.get("id"), "seed": _RUN.get("seed"), "head": _RUN.get("head"),
        "started": _RUN.get("started"), "seconds": round(time.time() - _RUN.get("started", 0), 1),
        "exit": int(exitstatus), "counts": _RUN["counts"], "failed": _RUN["failed"],
        "args": _RUN.get("args")})  # fmt: skip


@pytest.fixture(autouse=True)
def _private_pool_state(tmp_path_factory, monkeypatch):
    """D204: driver code takes pool leases under ``topology.POOL_STATE``. Tests never touch the
    real ``runs/pool-host`` (a live session's DRAINING file must not change a test's outcome,
    and a test must not leave lease files there)."""
    from pipeline_agents import topology

    monkeypatch.setattr(topology, "POOL_STATE", tmp_path_factory.mktemp("pool-host"))


@pytest.fixture(autouse=True)
def _private_strategy_store(tmp_path_factory, monkeypatch):
    """D274: driver code reads the strategy store (``StrategyStore()`` with no path) from
    ``has_ready_work`` and replans. Tests never open the live ``runs/strategy/strategy.db``; a
    test that needs a store at a path of its own still sets one."""
    from pipeline_agents.strategy import store

    monkeypatch.setattr(store, "STRATEGY_DB",
                        tmp_path_factory.mktemp("strategy") / "strategy.db")


# ---- research page readers of three model families (tests only)
# The default configuration has one page reader (the manager model), so no equation can be
# "agreed" across families (fail closed). These tests configure three readers of two families,
# with placeholder pinned files, as an operator would in [research] / [models].
TEST_PAGE_READERS = (("qwen3.8:27b", "qwen27b-vision"), ("olmocr-2:7b-q8", "olmocr2"),
                     ("gemma-4:31b-q8", "gemma4-31b"))
TEST_READER_FAMILIES = {"qwen27b-vision": "qwen", "olmocr2": "qwen", "gemma4-31b": "gemma",
                        "docling": "docling-codeformula"}


@pytest.fixture
def research_readers(monkeypatch):
    from pipeline_agents import models, pool_runtime

    monkeypatch.setattr(models, "PAGE_READERS", TEST_PAGE_READERS)
    monkeypatch.setattr(models, "READER_FAMILIES", dict(TEST_READER_FAMILIES))
    extra = {
        "olmocr-2:7b-q8": pool_runtime.PoolModel("a" * 64, 7723, 896, 700, "b" * 64, 2500,
                                                 "/models/olmocr.gguf", "/models/olmocr-mm.gguf"),
        "gemma-4:31b-q8": pool_runtime.PoolModel("c" * 64, 31124, 2000, 1500, "d" * 64, 2500,
                                                 "/models/gemma31.gguf", "/models/gemma31-mm.gguf"),
    }
    monkeypatch.setattr(pool_runtime, "MODELS", {**pool_runtime.MODELS, **extra})
    return TEST_PAGE_READERS


@pytest.fixture
def extra_worker_models(monkeypatch):
    """Two additional pinned worker models (placeholder files), as [models] entries would add."""
    from pipeline_agents import models, pool_runtime

    extra = {
        "gemma-4:26b-a4b-qat-q4": pool_runtime.PoolModel("e" * 64, 13770, 620, 3000,
                                                         path="/models/gemma26b.gguf"),
        "gemma-4:12b-it-q8": pool_runtime.PoolModel("f" * 64, 12083, 736, 2500,
                                                    path="/models/gemma12.gguf"),
    }
    monkeypatch.setattr(pool_runtime, "MODELS", {**pool_runtime.MODELS, **extra})
    monkeypatch.setattr(pool_runtime, "SPECULATIVE",
                        {**pool_runtime.SPECULATIVE, "": tuple(pool_runtime.MODELS) + tuple(extra)})
    monkeypatch.setattr(models, "WORKER_SERVERS", {**models.WORKER_SERVERS,
                                                   "gemma-4:26b-a4b-qat-q4": "gemma26b",
                                                   "gemma-4:12b-it-q8": "gemma12"})
    return extra
