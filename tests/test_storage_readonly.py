"""D267: read-only access to the platform's apsw-held stores never goes through python's
sqlite3 inside a process that may hold them (live 11-24: a voluptuous state.db was corrupted)."""

import re
from pathlib import Path

import apsw

from pipeline_agents.storage import Store, readonly


def test_readonly_reads_a_store_held_open_in_the_same_process(tmp_path):
    store = Store(tmp_path / "state.db")
    try:
        store.db.execute("CREATE TABLE t(a INTEGER, b TEXT)")
        store.db.execute("INSERT INTO t VALUES(1, 'x')")
        con = readonly(tmp_path / "state.db")
        row = con.execute("SELECT a, b FROM t").fetchone()
        assert row[0] == 1 and row["b"] == "x" and dict(row) == {"a": 1, "b": "x"}
        con.close()
        store.db.execute("INSERT INTO t VALUES(2, 'y')")  # the store keeps working
        assert len(list(store.db.execute("SELECT a FROM t"))) == 2
    finally:
        store.close()
    con = readonly(tmp_path / "state.db")
    try:
        con.execute("INSERT INTO t VALUES(3, 'z')")
        raise AssertionError("a read-only connection wrote")
    except apsw.ReadOnlyError:
        pass
    finally:
        con.close()


def test_no_driver_side_module_opens_a_store_with_sqlite3():
    """The modules that run inside a driver or session beside apsw stores (adapter, curation,
    history, messages) do not call sqlite3.connect on state.db or objectives.db."""
    src = Path(__file__).resolve().parents[1] / "src" / "pipeline_agents"
    offenders = []
    for path in ("engineering/adapter.py", "memory/curation.py", "engineering/history.py",
                 "strategy/messages.py"):
        text = (src / path).read_text()
        for m in re.finditer(r"sqlite3\.connect\((.{0,120})", text):
            if "state" in m.group(1) or "objectives" in m.group(1) or "db" in m.group(1):
                offenders.append(f"{path}: {m.group(0)[:80]}")
    assert offenders == []
