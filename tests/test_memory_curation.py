"""D221: review rejections of a worker become pitfalls in its agent memory, once."""

import json
import sqlite3

from pipeline_agents.memory.curation import curate_pitfalls
from pipeline_agents.memory.store import MemoryStore


def _state(root):
    (root / "runtime").mkdir(parents=True)
    con = sqlite3.connect(root / "runtime" / "state.db")
    con.executescript("""
    CREATE TABLE tasks(id TEXT PRIMARY KEY, key TEXT);
    CREATE TABLE events(seq INTEGER PRIMARY KEY, time REAL, task_id TEXT, kind TEXT, data TEXT);
    CREATE TABLE assignments(id TEXT, task_id TEXT, kind TEXT, agent TEXT, started REAL);
    """)
    con.execute("INSERT INTO tasks VALUES('t1', 'item-a')")
    con.execute("INSERT INTO assignments VALUES('a1', 't1', 'implement', 'worker-3', 10)")
    feedback = "bug at pkg/a.py:12: requirement 2 says ints are accepted; the code raises TypeError"
    con.execute("INSERT INTO events(time, task_id, kind, data) VALUES(20, 't1', 'rejected', ?)",
                (json.dumps({"feedback": [feedback]}),))
    con.execute("INSERT INTO events(time, task_id, kind, data) VALUES(30, 't1', 'rejected', ?)",
                (json.dumps({"feedback": "Implementation failure: session ended [timeout]"}),))
    con.commit()
    con.close()


def test_rejections_become_pitfalls_once(tmp_path):
    root = tmp_path / "eng-x"
    _state(root)
    mem = tmp_path / "memory.db"
    assert curate_pitfalls(root, mem) == 1
    assert curate_pitfalls(root, mem) == 0  # already curated (the mark), never twice
    store = MemoryStore(mem)
    got = store.retrieve(["agent:worker-3"], "requirement ints TypeError")
    assert len(got) == 1 and got[0]["kind"] == "pitfall"
    assert got[0]["provenance"]["task"] == "item-a"
    assert "timeout" not in json.dumps(got)
