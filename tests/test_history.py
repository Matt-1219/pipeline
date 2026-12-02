"""D109: planned items are shown how earlier items of the same shape ended."""

import json
import sqlite3

from pipeline_agents.engineering.history import collect, similar
from pipeline_agents.engineering.objectives import Objectives
from pipeline_agents.repository import create_repository, git
from pipeline_agents.storage import Store


def test_history_reports_outcomes_of_items_of_the_same_shape(tmp_path):
    from pipeline_agents.contracts import TaskSpec

    root = tmp_path / "run"
    repo = create_repository(tmp_path / "src", {"pkg/a.py": "A = 1\n", "pkg/b.py": "B = 1\n"})
    git(root.parent, "clone", "-q", "--bare", str(repo), str(root / "repo.git"))
    base = git(repo, "rev-parse", "refs/heads/main")
    obj = Objectives(root / "objectives.db")
    obj.create("g", "goal")
    obj.set_acceptance("g", "def test_g():\n    pass\n", base)
    store = Store(root / "runtime" / "state.db")
    for key, scope, state in (("big", ["pkg/new.py", "pkg/a.py", "pkg/b.py"], "blocked"),
                              ("small", ["pkg/a.py", "tests/test_a.py"], "integrated")):
        spec = {"objective": "o", "scope": scope, "checks": "def test_x():\n    pass\n",
                "record": {"provenance": "planned"}}
        obj.add_item("g", key, key, "feature", spec)
        created = store.create(TaskSpec(key, "o", tuple(scope), f"m.{key}",
                                        "def test_x(): pass\n"))
        tid = created if isinstance(created, str) else created["id"]
        store.claim(tid, "w")
        store.db.execute("UPDATE tasks SET state=? WHERE id=?", (state, tid))
    store.close()
    obj.close()
    records = collect([root, tmp_path / "missing"])
    assert {(r["item"], r["outcome"]) for r in records} == {("big", "stalled"),
                                                             ("small", "one session")}
    files = {"pkg/a.py", "pkg/b.py"}
    note = similar({"scope": ["pkg/other.py", "pkg/a.py", "pkg/b.py"]}, files, records)
    assert "3 source file(s) including a new module" in note and "1 stalled (big)" in note
    assert similar({"scope": ["pkg/a.py", "pkg/b.py"]}, files, records) == ""
    assert json.dumps(records) and sqlite3
