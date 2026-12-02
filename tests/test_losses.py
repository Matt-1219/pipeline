"""`driver losses`: how rejected work ended and how implementation sessions read (read-only)."""

import json
import sqlite3

from pipeline_agents.engineering.losses import rejection_kind, report


def _root(tmp_path):
    root = tmp_path / "run"
    (root / "runtime").mkdir(parents=True)
    con = sqlite3.connect(root / "runtime" / "state.db")
    con.execute("CREATE TABLE events(seq INTEGER PRIMARY KEY, time REAL NOT NULL, task_id TEXT, "
                "kind TEXT NOT NULL, data TEXT NOT NULL)")
    for text in ("Implementation failure: Engineering session ended without a submission "
                 "[timeout: session time limit] after 30 tool calls",
                 "bug at pkg/a.py::f line 3: wrong",
                 "Independent acceptance checks failed:\nFAILED: 1 failed"):
        con.execute("INSERT INTO events(time, task_id, kind, data) VALUES(0, 't', 'rejected', ?)",
                    (json.dumps({"feedback": [text]}),))
    con.commit()
    con.close()

    def write(name, events):
        folder = root / "inference" / name
        folder.mkdir(parents=True)
        (folder / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")

    turn = {"type": "assistant", "usage": {"completion_tokens": 2000}, "seconds": 60}
    write("implement-a-1", [{"type": "start", "task_chars": 30000}, turn,
                            {"type": "tool", "name": "view", "args": {"target": "a"}},
                            {"type": "compact", "upto": 1}, turn,
                            {"type": "tool", "name": "view", "args": {"target": "a"}},
                            {"type": "end", "status": "timeout"}])
    small = {"type": "assistant", "usage": {"completion_tokens": 300}, "seconds": 20}
    write("implement-b-1", [{"type": "start", "task_chars": 5000}, small,
                            {"type": "tool", "name": "view",
                             "args": {"target": "a", "also": ["b"]}}, small,
                            {"type": "tool", "name": "edit", "args": {}}, small,
                            {"type": "tool", "name": "submit", "args": {}},
                            {"type": "end", "status": "finished"}])
    return root


def test_losses_classify_rejections_and_session_reading(tmp_path):
    out = report([_root(tmp_path)])
    assert out["rejections"] == {"no submission: timeout": 1, "review": 1, "gate": 1}
    impl = out["implementation"]
    assert impl["sessions"] == 2 and impl["submitted"] == 1
    assert impl["compacted"] == {"n": 1, "submitted": 0}
    assert impl["not_compacted"] == {"n": 1, "submitted": 1}
    assert impl["never_edited"] == 1 and impl["median_first_edit"] == 1
    assert impl["views"] == 3 and impl["batched_views"] == 1 and impl["capped_turns"] == 2
    assert report([tmp_path / "missing"])["implementation"]["sessions"] == 0


def test_rejection_kinds():
    assert rejection_kind("Review infrastructure failure: no verdict") == "review: no verdict"
    assert rejection_kind("Integration conflict: x") == "integration conflict"
    assert rejection_kind("PASSED: 3 passed\nOPERATOR ACCEPTANCE REGRESSION (D136): ...") == (
        "gate: operator-test regression")
    assert rejection_kind("") == "other"


def test_losses_count_planning_sessions(tmp_path):
    root = _root(tmp_path)
    folder = root / "plans" / "g" / "round-1-review"
    folder.mkdir(parents=True)
    folder.joinpath("events.jsonl").write_text("\n".join(json.dumps(e) for e in (
        {"type": "start"}, {"type": "compact", "upto": 1},
        {"type": "tool", "name": "search", "text": "Not run: your last tool call is reserved "
         "for submit_plan_review."},
        {"type": "end", "status": "finished"})) + "\n")
    out = report([root])["planning"]
    assert out["review"] == {"sessions": 1, "finished": 1, "compacted": 1, "forced_last_call": 1}
    assert out["plan"]["sessions"] == 0
