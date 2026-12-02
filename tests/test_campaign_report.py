"""D225: the final report's facts come from records; memory minima are split by pool state."""

import json
import sqlite3

from pipeline_agents.campaign import report


def test_memory_minima_split_pool_and_pool_down(tmp_path):
    mon = tmp_path / "runs" / "monitor"
    mon.mkdir(parents=True)
    rows = [{"avail_mib": 70000, "pool": {"alive": True}, "swap_used_mib": 100},
            {"avail_mib": 33000, "pool": {"alive": False}, "swap_used_mib": 200}]
    (mon / "samples-20261122.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    out = report.memory_minima(tmp_path)["20261122"]
    assert out == {"min_available_pool_gib": 68.4, "min_available_pool_down_gib": 32.2,
                   "max_swap_gib": 0.2}


def test_verified_objectives_carry_their_provenance(tmp_path):
    root = tmp_path / "runs" / "eng-x"
    (root / "goals").mkdir(parents=True)
    (root / "goals" / "g.json").write_text(json.dumps({"provenance": "flash-strategic"}))
    con = sqlite3.connect(root / "objectives.db")
    con.execute("CREATE TABLE verifications(id INTEGER PRIMARY KEY, objective TEXT, "
                "verified INT, created REAL, commit_id TEXT)")
    con.execute("INSERT INTO verifications(objective, verified, created, commit_id) "
                "VALUES('g', 1, 100, 'abc'), ('h', 0, 100, 'def')")
    con.commit()
    out = report.verified_objectives(tmp_path, 50)
    assert [(o["objective"], o["provenance"]) for o in out] == [("g", "flash-strategic")]


def test_verified_objectives_tolerate_a_goal_whose_generated_is_not_a_dict(tmp_path):
    """Live 11-29: numkit-standardize-e6b.json records ``generated`` as a string; the final
    report job crashed on it. Non-dict ``generated`` is ignored; an unreadable goal has no
    provenance; neither stops the report."""
    root = tmp_path / "runs" / "eng-x"
    (root / "goals").mkdir(parents=True)
    (root / "goals" / "g.json").write_text(json.dumps({"generated": "{'run': 's'}",
                                                       "provenance": "claude"}))
    (root / "goals" / "h.json").write_text("{not json")
    con = sqlite3.connect(root / "objectives.db")
    con.execute("CREATE TABLE verifications(id INTEGER PRIMARY KEY, objective TEXT, "
                "verified INT, created REAL, commit_id TEXT)")
    con.execute("INSERT INTO verifications(objective, verified, created, commit_id) "
                "VALUES('g', 1, 100, 'abc'), ('h', 1, 100, 'def')")
    con.commit()
    out = report.verified_objectives(tmp_path, 50)
    assert sorted((o["objective"], o["provenance"]) for o in out) == [("g", "claude"),
                                                                      ("h", None)]
