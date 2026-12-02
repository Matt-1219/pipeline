"""Durable agents, memory snapshots, histories and fenced mailboxes (fixtures; no models)."""

import pytest

from pipeline_agents import agents as ag
from pipeline_agents.storage import Store


@pytest.fixture
def team(tmp_path):
    store = Store(tmp_path / "state.db")
    a = ag.Agents(store)
    a.ensure_roster()
    return store, a


def test_roster_matches_directive_and_is_idempotent(team):
    store, a = team
    rows = list(store.db.execute("SELECT name, role, model FROM agents ORDER BY name"))
    assert len(rows) == 10
    assert sum(r["role"] == "manager" and r["model"] == "qwen3.8:27b" for r in rows) == 2
    assert sum(r["role"] == "worker" and r["model"] == "ornith-1.5:9b" for r in rows) == 8
    assert a.ensure_roster() == a.ensure_roster()
    with pytest.raises(ValueError):
        a.register("worker-1", "manager", "x", "qwen3.8:27b")


def test_identity_memory_and_history_survive_restart(team, tmp_path):
    store, a = team
    a.remember("worker-6", "conventions", {"variance": "population"})
    snapshot = a.memory_snapshot("worker-6")
    a.remember("worker-6", "conventions", {"variance": "sample"})  # applies to next session
    assert snapshot == {"conventions": {"variance": "population"}}
    a.append_turn("worker-6", "s1", "user", "derive the HAC variance")
    store.close()
    store = Store(tmp_path / "state.db")
    b = ag.Agents(store)
    assert b.memory_snapshot("worker-6") == {"conventions": {"variance": "sample"}}
    assert [t["content"] for t in b.history("worker-6")] == ["derive the HAC variance"]


def test_mailbox_fencing_redelivery_dead_letter_and_deadlines(team):
    _, a = team
    m = a.send("manager-engineering", "worker-1", "request", {"task": "garch"})
    msg, token = a.receive("worker-1", now=1000.0, lease=10)
    assert msg["id"] == m and token == 1
    # lease expires; redelivered with a new token; the stale holder cannot ack
    msg2, token2 = a.receive("worker-1", now=2e10, lease=10)
    assert msg2["id"] == m and token2 == 2
    with pytest.raises(PermissionError):
        a.ack(m, token)
    a.ack(m, token2)
    assert a.receive("worker-1", now=2e10) is None
    dead = a.send("manager-engineering", "worker-2", "request", {})
    for i in range(ag.MAX_DELIVERIES):
        assert a.receive("worker-2", now=3e10 + i * 100, lease=1) is not None
    assert a.receive("worker-2", now=4e10) is None  # dead-lettered after max deliveries
    a.send("manager-research", "worker-3", "request", {}, deadline=1.0)
    assert a.receive("worker-3") is None  # expired
    assert dead


def test_backpressure_and_nonproductive_threads(team):
    _, a = team
    for _ in range(ag.MAX_QUEUE):
        a.send("manager-research", "worker-5", "request", {})
    with pytest.raises(ag.QueueFull):
        a.send("manager-research", "worker-5", "request", {})
    t = a.send("manager-research", "manager-engineering", "challenge", {"claim": "x"})
    for i in range(ag.MAX_THREAD_TURNS):
        sender, recipient = (("manager-engineering", "manager-research") if i % 2 == 0
                             else ("manager-research", "manager-engineering"))  # fmt: skip
        a.send(sender, recipient, "revision", {"i": i}, thread=t)
    assert a.thread_health(t)["nonproductive"]
    a.send("manager-research", "manager-engineering", "resolution", {}, thread=t)
    assert not a.thread_health(t)["nonproductive"]
