import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from pipeline_agents.contracts import TaskSpec
from pipeline_agents.storage import Store


def spec(key="one", paths=("pkg",), deps=(), cap=None):
    return TaskSpec(key, "Implement one thing", paths, cap or key, "acceptance", deps)


def test_idempotent_creation_and_dependencies(tmp_path):
    s = Store(tmp_path / "state.db")
    one = s.create(spec())
    assert s.create(spec()) == one
    with pytest.raises(ValueError):
        s.create(spec(paths=("other",)))
    two = s.create(spec("two", ("other",), ("one",)))
    assert s.claim(two, "worker") is None
    with pytest.raises(KeyError):
        s.create(spec("missing", deps=("unknown",)))
    assert len(s.tasks()) == 2
    s.close()


def test_atomic_competing_claims_and_parent_paths(tmp_path):
    path = tmp_path / "state.db"
    s = Store(path)
    one = s.create(spec())
    two = s.create(spec("two", ("pkg/child.py",)))
    s.close()

    def claim(i):
        store = Store(path)
        try:
            return store.claim(one, str(i))
        finally:
            store.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(claim, range(8)))
    assert sum(x is not None for x in results) == 1
    s = Store(path)
    assert s.claim(two, "another") is None
    s.close()


def test_lease_fencing_and_restart(tmp_path):
    s = Store(tmp_path / "state.db")
    task = s.create(spec())
    gen = s.claim(task, "old", now=100, ttl=10)
    with pytest.raises(PermissionError):
        s.heartbeat(task, gen, now=111)
    s.recover(now=111)
    gen2 = s.claim(task, "new")
    assert gen2 > gen
    with pytest.raises(PermissionError):
        s.submit(task, gen, "base", "candidate")
    s.recover(restart=True)
    assert s.task(task)["state"] == "ready"
    assert s.task(task)["attempts"] == 2
    s.close()


def test_bounded_retry_and_persistent_memory(tmp_path):
    path = tmp_path / "state.db"
    s = Store(path)
    task = s.create(spec())
    for i in range(3):
        assert s.claim(task, "worker") is not None
        s.reject(task, [f"attempt {i}"])
    assert s.task(task)["state"] == "blocked"
    assert s.claim(task, "worker") is None
    assert not list(s.db.execute("SELECT * FROM claims"))
    s.remember(task, "Preserved fact", "commit:test")
    s.close()
    s = Store(path)
    assert list(s.db.execute("SELECT claim FROM knowledge"))[0]["claim"] == "Preserved fact"
    assert len(json.loads(s.task(task)["feedback"])) == 3
    s.close()


def interrupted_write(path):
    s = Store(path)
    s.db.execute("BEGIN IMMEDIATE")
    s.event(None, "must_rollback")
    os._exit(74)


def test_interrupted_transaction_rolls_back(tmp_path):
    path = tmp_path / "state.db"
    s = Store(path)
    s.event(None, "durable")
    s.close()
    p = multiprocessing.get_context("spawn").Process(target=interrupted_write, args=(path,))
    p.start()
    p.join(10)
    assert p.exitcode == 74
    s = Store(path)
    assert [x["kind"] for x in s.db.execute("SELECT kind FROM events")] == ["durable"]
    assert s.db.execute("PRAGMA integrity_check").fetchone()["integrity_check"] == "ok"
    s.close()
