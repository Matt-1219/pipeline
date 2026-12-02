"""Symbol registry, structural duplicate gate, interruption budget and schema migration.

Adapters are deterministic fixtures, not real-model evidence.
"""

import json

import apsw
import pytest
from test_pipeline import CHECKS, FixtureAdapter, PassingCheckFixture

from pipeline_agents.contracts import Candidate, Context, TaskSpec
from pipeline_agents.coordinator import Coordinator
from pipeline_agents.repository import create_repository
from pipeline_agents.storage import MAX_INTERRUPTIONS, Store
from pipeline_agents.worker_checks import DraftChecks

NORMALIZE = 'def normalize(value):\n    return " ".join(value.split()).lower()\n'


class CountingReviewer(FixtureAdapter):
    calls = 0

    def review(self, context, candidate):
        self.calls += 1
        return super().review(context, candidate)


class CopyingWorker(FixtureAdapter):
    def implement(self, context):
        self.seen_interfaces = context.interfaces
        return Candidate(
            {"service.py": NORMALIZE.replace("value", "text")},
            "Inspected text.py",
            "copied normalize",
        )




def test_interruptions_do_not_spend_revision_budget_but_are_bounded(tmp_path):
    s = Store(tmp_path / "s.db")
    task = s.create(TaskSpec("one", "task", ("a.py",), "a", CHECKS, max_attempts=1))
    for _ in range(MAX_INTERRUPTIONS):
        assert s.claim(task, "worker") is not None
        s.recover(restart=True)  # coordinator crash after claim
    t = s.task(task)
    assert (t["state"], t["attempts"], t["interruptions"]) == ("ready", 3, 3)
    assert s.claim(task, "worker") is None
    assert s.task(task)["state"] == "blocked"
    s.close()

    s = Store(tmp_path / "s2.db")
    task = s.create(TaskSpec("one", "task", ("a.py",), "a", CHECKS, max_attempts=1))
    s.claim(task, "worker")
    s.recover(restart=True)
    generation = s.claim(task, "worker")
    assert generation is not None  # the interrupted attempt was not charged
    s.reject(task, ["model defect"], generation)
    assert s.task(task)["state"] == "blocked"  # the one real attempt was charged
    s.close()


def test_integration_records_symbol_registry_and_context_interfaces(tmp_path):
    repo = create_repository(tmp_path / "project", {"text.py": NORMALIZE})
    c = Coordinator(
        tmp_path / "run",
        repo,
        FixtureAdapter("implementer"),
        FixtureAdapter("critic"),
        PassingCheckFixture(),
    )
    c.store.create(TaskSpec("one", "return 42", ("value.py",), "value", CHECKS))
    assert c.run()[0]["state"] == "integrated"
    head = c.store.tasks()[0]["candidate_commit"]
    rows = {
        (r["path"], r["signature"])
        for r in c.store.db.execute("SELECT * FROM symbols WHERE commit_hash=?", (head,))
    }
    assert rows == {("text.py", "normalize(value)"), ("value.py", "value()")}
    # ADR-025: the package holds the owned file; the unrelated text.py is not dumped in.
    context = c.context(c.store.tasks()[0], head)
    assert set(context.files) == {"value.py"} and context.interfaces == ()
    manifest = json.loads(c.store.db.execute(
        "SELECT manifest FROM context_packages ORDER BY created DESC").fetchone()["manifest"])
    assert [i["path"] for i in manifest["items"]] == ["value.py"]
    c.store.close()


def test_structural_copy_rejected_before_model_review(tmp_path):
    repo = create_repository(tmp_path / "project", {"text.py": NORMALIZE})
    worker, reviewer = CopyingWorker("implementer"), CountingReviewer("critic")
    c = Coordinator(tmp_path / "run", repo, worker, reviewer, PassingCheckFixture())
    c.store.create(TaskSpec("svc", "reuse normalize", ("service.py",), "svc", CHECKS, (), 1))
    result = c.run()
    assert result == [{"key": "svc", "state": "blocked", "attempts": 1}]
    assert reviewer.calls == 0
    # Relevance retrieval surfaces the existing helper (interface only) for reuse.
    assert worker.seen_interfaces == ("text.py:def normalize(value)",)
    assert "text.py:normalize" in c.store.tasks()[0]["feedback"]
    assert not list(c.store.db.execute("SELECT * FROM integrations"))
    c.store.close()


def test_draft_checks_report_structural_copy_without_execution(tmp_path):
    context = Context("t", "reuse", ("service.py",), "base", {"text.py": NORMALIZE}, {}, (), "x")
    checks = DraftChecks(tmp_path, context)
    result = checks.run({"service.py": NORMALIZE})
    assert not result["passed"] and result["duplicate_findings"]
    assert checks.verified_files is None
    assert not (tmp_path / "drafts").exists()


def test_v6_context_requests_are_rebuilt_for_declines_with_every_row_kept(tmp_path):
    """D64 schema v7: SQLite cannot widen a CHECK constraint, so the v6 table is rebuilt in
    the migration transaction. Built from a real v6 table (the old CHECK) with rows."""
    from pipeline_agents.storage import SCHEMA_V6

    s = Store(tmp_path / "state.db")
    task = s.create(TaskSpec("one", "task", ("a.py",), "a", CHECKS))
    s.db.execute("DROP TABLE context_requests")
    old = SCHEMA_V6[SCHEMA_V6.index("CREATE TABLE IF NOT EXISTS context_requests"):]
    s.db.execute(old[: old.index(";") + 1])
    for i, decision in enumerate(("granted", "escalated", None)):
        s.db.execute("INSERT INTO context_requests VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                     (f"r{i}", task, 1, "worker-1", '["x.py"]', "why", decision,
                      "manager-research" if decision else None, "d", 1.0 + i,
                      2.0 + i if decision else None))  # fmt: skip
    with pytest.raises(apsw.ConstraintError):
        s.db.execute("UPDATE context_requests SET decision='declined' WHERE id='r2'")
    s.db.execute("UPDATE metadata SET value='6' WHERE key='schema_version'")
    before = list(s.db.execute("SELECT * FROM context_requests ORDER BY id"))
    s.close()
    s = Store(tmp_path / "state.db")
    assert s.db.execute("SELECT value FROM metadata").fetchone()["value"] == "7"
    assert list(s.db.execute("SELECT * FROM context_requests ORDER BY id")) == before
    (step,) = [json.loads(r["data"]) for r in s.db.execute(
        "SELECT data FROM events WHERE kind='schema_migrated'")]  # fmt: skip
    assert step == {"from": "6", "to": "7", "context_requests": 3}
    s.decide_context_request("r2", "declined", "manager-research", "{}")  # now allowed
    with pytest.raises(apsw.ConstraintError):
        s.db.execute("UPDATE context_requests SET decision='bogus' WHERE id='r2'")
    assert s.db.execute("PRAGMA foreign_key_check").fetchall() == []
    sql = s.db.execute("SELECT sql FROM sqlite_master WHERE name='context_requests'").fetchone()
    assert "'declined'" in sql["sql"] and "REFERENCES tasks(id)" in sql["sql"]
    s.close()
    Store(tmp_path / "state.db").close()  # idempotent reopen
