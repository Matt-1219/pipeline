"""D224: the exercise report reads only durable records."""

import sqlite3

from pipeline_agents.campaign.exercise import report


def test_units_agents_concurrency_and_verification(tmp_path):
    root = tmp_path / "runs" / "eng-x"
    (root / "runtime").mkdir(parents=True)
    o = sqlite3.connect(root / "objectives.db")
    o.executescript("""
    CREATE TABLE objectives(key TEXT, state TEXT, created REAL);
    CREATE TABLE items(key TEXT, objective TEXT, kind TEXT, state TEXT, task_key TEXT,
                       created REAL, updated REAL);
    CREATE TABLE verifications(id INTEGER PRIMARY KEY, objective TEXT, verified INT,
                               created REAL, commit_id TEXT);
    INSERT INTO objectives VALUES('obj', 'done', 0);
    INSERT INTO items VALUES('a', 'obj', 'feature', 'integrated', 'a', 0, 9);
    INSERT INTO items VALUES('b', 'obj', 'feature', 'integrated', 'b', 0, 9);
    INSERT INTO verifications(objective, verified, created, commit_id) VALUES('obj', 1, 10, 'c1');
    """)
    o.commit()
    s = sqlite3.connect(root / "runtime" / "state.db")
    s.executescript("""
    CREATE TABLE tasks(id TEXT, key TEXT);
    CREATE TABLE assignments(kind TEXT, agent TEXT, model TEXT, tier TEXT, started REAL,
                             ended REAL, outcome TEXT, task_id TEXT);
    INSERT INTO tasks VALUES('t1', 'a'), ('t2', 'b');
    INSERT INTO assignments VALUES('implement', 'worker-1', 'm', 'worker', 0, 5, 'ok', 't1');
    INSERT INTO assignments VALUES('implement', 'worker-2', 'm', 'worker', 1, 6, 'ok', 't2');
    INSERT INTO assignments VALUES('review', 'manager-research', 'q', 'manager', 6, 8, 'ok', 't1');
    """)
    s.commit()
    out = report(tmp_path, "eng-x", "obj")
    assert out["implementers"] == ["worker-1", "worker-2"] and out["peak_concurrent_units"] == 2
    assert out["wall_seconds"] == 8 and out["verification"]["verified"] == 1 and out["units"] == 3
