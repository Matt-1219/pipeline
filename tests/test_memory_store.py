"""D217: layered memory with provenance, exact invalidation, conflicts and bounded retrieval."""

import threading
import time

import pytest

from pipeline_agents.memory.store import MemoryStore
from pipeline_agents.repository import create_repository, git


def repo_with(tmp_path):
    repo = create_repository(tmp_path / "project", {"pkg/cache.py": "def get(k):\n    return 1\n",
                                                     "pkg/other.py": "X = 1\n"})
    return repo, git(repo, "rev-parse", "HEAD")


def test_an_entry_persists_and_another_agent_retrieves_it_after_a_context_loss(tmp_path):
    repo, head = repo_with(tmp_path)
    db = tmp_path / "memory.db"
    m1 = MemoryStore(db)
    out = m1.add(scope="root:eng-x", kind="fact", subject="cache.get", root="eng-x",
                 text="pkg/cache.py::get returns 1 for a missing key, never raises KeyError",
                 author="worker-1", provenance={"channel": 12}, repo=repo, commit=head,
                 paths=["pkg/cache.py"])  # fmt: skip
    assert out["status"] == "active" and not out["duplicate"]
    m1.close()  # the session ends; its context is gone
    m2 = MemoryStore(db)
    got = m2.retrieve(["root:eng-x"], "what does cache get return for a missing key",
                      repo=repo, commit=head, agent="worker-2", task="t2")  # fmt: skip
    assert [e["id"] for e in got] == [out["id"]] and got[0]["freshness"] == "current"
    assert "worker-1" in m2.render(got) and m2.stats()["serves"] == 1


def test_a_changed_file_makes_its_entries_stale_and_ranked_last(tmp_path):
    repo, head = repo_with(tmp_path)
    m = MemoryStore(tmp_path / "memory.db")
    old = m.add(scope="root:eng-x", kind="fact", subject="cache.get", root="eng-x",
                text="pkg/cache.py::get returns 1 for a missing key", author="worker-1",
                repo=repo, commit=head, paths=["pkg/cache.py"])["id"]  # fmt: skip
    other = m.add(scope="root:eng-x", kind="convention", subject="naming", root="eng-x",
                  text="constants in pkg/other.py are upper case", author="worker-2",
                  repo=repo, commit=head, paths=["pkg/other.py"])["id"]  # fmt: skip
    (tmp_path / "w").mkdir()
    git(repo, "worktree", "add", str(tmp_path / "w" / "c"), "HEAD")
    (tmp_path / "w" / "c" / "pkg" / "cache.py").write_text("def get(k):\n    raise KeyError(k)\n")
    git(tmp_path / "w" / "c", "commit", "-qam", "get raises")
    new = git(tmp_path / "w" / "c", "rev-parse", "HEAD")
    got = m.retrieve(["root:eng-x"], "cache get missing key", repo=repo, commit=new)
    assert [e["id"] for e in got] == [other, old]  # the stale one comes last
    assert got[1]["freshness"] == "stale"
    assert "POSSIBLY OUTDATED" in m.render(got) and m.stats()["stale_serves"] == 1


def test_duplicates_merge_and_a_disagreeing_entry_is_a_conflict_a_manager_settles(tmp_path):
    m = MemoryStore(tmp_path / "memory.db")
    # coding agents record conventions, not decisions (decisions are the curators')
    with pytest.raises(PermissionError):
        m.add(scope="root:r", kind="decision", subject="error order",
              text="TypeError checks come before ValueError checks", author="worker-1")
    a = m.add(scope="root:r", kind="convention", subject="error order",
              text="TypeError checks come before ValueError checks", author="worker-1")
    again = m.add(scope="root:r", kind="convention", subject="error order",
                  text="  TypeError checks come before  ValueError checks ", author="worker-3")
    assert again["duplicate"] and again["id"] == a["id"]
    b = m.add(scope="root:r", kind="convention", subject="Error order",
              text="ValueError checks come before TypeError checks", author="worker-2")
    assert b["status"] == "conflicted" and b["conflicts_with"] == a["id"]
    assert m.entry(a["id"])["status"] == "conflicted"
    assert "CONFLICTS" in m.render(m.retrieve(["root:r"], "error order"))
    with pytest.raises(PermissionError):
        m.resolve_conflict(a["id"], "worker-2")
    m.resolve_conflict(a["id"], "manager-engineering")
    assert m.entry(a["id"])["status"] == "active" and m.entry(b["id"])["status"] == "retired"


def test_nobody_overwrites_another_authors_entry(tmp_path):
    m = MemoryStore(tmp_path / "memory.db")
    a = m.add(scope="agent:worker-1", kind="pitfall", subject="run_tests",
              text="run_tests with no target also runs the acceptance tests", author="worker-1")
    with pytest.raises(PermissionError):
        m.supersede(a["id"], "worker-2", text="run_tests never runs the acceptance tests")
    new = m.supersede(a["id"], "worker-1",
                      text="run_tests with no target runs reached tests and the acceptance tests")
    assert m.entry(a["id"])["status"] == "retired" and m.entry(new["id"])["supersedes"] == a["id"]


def test_an_interrupted_write_leaves_nothing_and_concurrent_writes_do_not_duplicate(tmp_path,
                                                                                   monkeypatch):
    db = tmp_path / "memory.db"
    m = MemoryStore(db)
    real = m._log

    def crash(*a, **k):
        raise RuntimeError("killed mid-write")

    monkeypatch.setattr(m, "_log", crash)
    with pytest.raises(RuntimeError):
        m.add(scope="root:r", kind="fact", subject="s", text="a fact that never lands at all",
              author="worker-1")
    monkeypatch.setattr(m, "_log", real)
    assert m.db.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 0
    ids = []

    def writer():
        s = MemoryStore(db)
        ids.append(s.add(scope="root:r", kind="fact", subject="t",
                         text="the same finding written by many agents at once",
                         author="worker-x")["id"])
        s.close()

    threads = [threading.Thread(target=writer) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(set(ids)) == 1 and m.db.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 1


def test_retrieval_stays_bounded_and_relevant_at_volume(tmp_path):
    m = MemoryStore(tmp_path / "memory.db")
    for i in range(3000):
        m.add(scope="root:r", kind="fact", subject=f"topic {i}",
              text=f"note {i} about unrelated module number {i} and its helpers", author="w")
    m.add(scope="root:r", kind="fact", subject="effective n",
          text="effective_n at h = 1 is exactly the row count n", author="worker-6")
    t0 = time.time()
    got = m.retrieve(["root:r"], "what is effective_n at h = 1", budget=800)
    assert time.time() - t0 < 5.0
    assert got[0]["subject"] == "effective n" and sum(len(e["text"]) for e in got) <= 800


def test_a_finding_shared_by_one_session_reaches_the_next_agents_task(tmp_path):
    # D217 + D216: share_finding -> shared memory -> the MEMORY block of a later session
    from pipeline_agents import topology
    from pipeline_agents.memory import hooks
    from pipeline_agents.strategy.channel import Channel

    root = tmp_path / "runs" / "eng-x"
    root.mkdir(parents=True)
    repo = create_repository(root / "repo.git.src", {"pkg/cache.py": "def get(k):\n    return 1\n"})
    git(repo, "clone", "-q", "--bare", str(repo), str(root / "repo.git"))
    head = git(root / "repo.git", "rev-parse", "HEAD")
    a = Channel(topology.POOL_STATE.parent / "strategy.db", "worker-1", "eng-x", "obj", "i1",
                ["pkg/cache.py"])  # fmt: skip
    a.remember = lambda finding, refs, mid: hooks.remember_finding(root, "worker-1", head,
                                                                   finding, refs, mid)
    a.share("pkg/cache.py::get returns 1 for a missing key; it never raises KeyError",
            ["pkg/cache.py::get"])
    a.leave()
    a.close()  # worker-1's session ends
    block = hooks.block_for(root, "worker-4", head, "use cache get for missing keys", "i2")
    assert "never raises KeyError" in block and "worker-1" in block
    assert "POSSIBLY OUTDATED" not in block


def test_another_roots_entry_needs_terms_in_common_to_be_served(tmp_path):
    """D230 (live 11-21): agent memory follows the agent across roots; a lesson from another
    repository with nothing in common with the task is not served; one that shares terms is,
    and an entry of the task's own root always is."""
    store = MemoryStore(tmp_path / "m.db")
    try:
        store.add(scope="agent:worker-1", kind="pitfall", root="numkit", author="curation",
                  subject="numkit/realized-range: review rejection",
                  text="accept list or tuple inputs for high and low prices")
        store.add(scope="agent:worker-1", kind="pitfall", root="numkit", author="curation",
                  subject="numkit/x: review rejection",
                  text="a table replace must emit one change event for the replaced document")
        store.add(scope="agent:worker-1", kind="pitfall", root="tinydb", author="curation",
                  subject="tinydb/pop: review rejection", text="pop returns None when missing")
        query = "Table.replace emit one change event for the replaced document doc_id"
        got = store.retrieve(["agent:worker-1"], query, root="tinydb", agent="worker-1")
        subjects = {e["subject"] for e in got}
        assert subjects == {"numkit/x: review rejection", "tinydb/pop: review rejection"}
        assert len(store.retrieve(["agent:worker-1"], query, agent="worker-1")) == 3
    finally:
        store.close()
