import ast
import json
from dataclasses import asdict

import pytest

from pipeline_agents.contracts import Candidate, CheckResult, Finding, Review, TaskSpec
from pipeline_agents.coordinator import Coordinator
from pipeline_agents.integration import Integrator
from pipeline_agents.repository import (
    commit_candidate,
    create_repository,
    git,
    validate_path,
    worktree,
)
from pipeline_agents.storage import Store

CHECKS = """import unittest
from value import value
class Tests(unittest.TestCase):
 def test_value(self): self.assertEqual(value(), 42)
"""


class FixtureAdapter:
    """Deterministic infrastructure fixture; not inference qualification evidence."""

    def __init__(self, identity, buggy=False):
        self.identity, self.buggy = identity, buggy

    def implement(self, context):
        return Candidate(
            {"value.py": "def value():\n    return 42\n"},
            "Inspected all fixture files; no existing value capability.",
            "add value",
        )

    def review(self, context, candidate):
        return Review(
            not self.buggy,
            ()
            if not self.buggy
            else (Finding("bug", "value.py:value", "Seeded fixture rejection"),),
        )


class PassingCheckFixture:
    def check(self, workspace, checks):
        return CheckResult(True, "fixture", 0.0, {"inference": "mock"})


def prepared(tmp_path):
    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    s = Store(tmp_path / "state.db")
    task = s.create(TaskSpec("one", "return 42", ("value.py",), "value", CHECKS))
    gen = s.claim(task, "implementer")
    base = git(repo, "rev-parse", "main")
    path = tmp_path / "worker"
    worktree(repo, path, base)
    commit = commit_candidate(
        path,
        Candidate({"value.py": "def value():\n return 42\n"}, "searched fixture", "value"),
        ("value.py",),
    )
    s.submit(task, gen, base, commit)
    tree = git(repo, "rev-parse", commit + "^{tree}")
    s.db.execute(
        "INSERT INTO reviews VALUES(?,?,?,?,?,?)",
        ("r", task, gen, "critic", commit, json.dumps(asdict(Review(True)))),
    )
    s.db.execute(
        "INSERT INTO checks VALUES(?,?,?,?)",
        ("c", task, tree, json.dumps(asdict(CheckResult(True, "tests", 0)))),
    )
    s.db.execute("UPDATE tasks SET state='accepted' WHERE id=?", (task,))
    return s, repo, task, commit


@pytest.mark.parametrize("point", ["before_ref_transaction", "after_ref_transaction"])
def test_integration_recovery_no_duplicate(tmp_path, point):
    s, repo, task, candidate = prepared(tmp_path)
    integrator = Integrator(s, repo)

    def crash(where):
        if where == point:
            raise KeyboardInterrupt("fault injection")

    with pytest.raises(KeyboardInterrupt):
        integrator.integrate(task, crash)
    s.close()
    s = Store(tmp_path / "state.db")
    integrator = Integrator(s, repo)
    integrator.recover()
    integrator.integrate(task)
    assert git(repo, "rev-parse", "main") == candidate
    assert len(git(repo, "for-each-ref", "refs/pipeline/integrated").splitlines()) == 1
    assert s.task(task)["state"] == "integrated"
    integrator.recover()
    assert len(list(s.db.execute("SELECT * FROM events WHERE kind='integrated'"))) == 1
    s.close()


def test_acceptance_and_independence_gates(tmp_path):
    s, repo, task, _ = prepared(tmp_path)
    s.db.execute("UPDATE reviews SET reviewer='implementer'")
    with pytest.raises(PermissionError, match="Independent"):
        Integrator(s, repo).integrate(task)
    s.db.execute("UPDATE reviews SET reviewer='critic'")
    s.db.execute("UPDATE checks SET tree='wrong-tree'")
    with pytest.raises(PermissionError, match="exact-tree"):
        Integrator(s, repo).integrate(task)
    s.close()


def test_conflicting_main_is_not_overwritten(tmp_path):
    from pipeline_agents.integration import IntegrationConflict

    s, repo, task, _ = prepared(tmp_path)
    old = git(repo, "rev-parse", "main")
    other = git(repo, "commit-tree", old + "^{tree}", "-p", old, input="Independent main change\n")
    git(repo, "update-ref", "refs/heads/main", other, old)
    with pytest.raises(IntegrationConflict):
        Integrator(s, repo).integrate(task)
    assert git(repo, "rev-parse", "main") == other
    s.close()


@pytest.mark.parametrize(
    "path", ["../secret", "/etc/passwd", ".git/config", "pkg/../../escape", "pkg//x", "pkg/./x"]
)
def test_path_escapes_rejected(path):
    with pytest.raises((ValueError, PermissionError)):
        validate_path(path, ("pkg",))


def test_symlink_escape_rejected(tmp_path):
    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    path = tmp_path / "worker"
    worktree(repo, path, git(repo, "rev-parse", "main"))
    (path / "pkg").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        commit_candidate(path, Candidate({"pkg/escape": "bad"}, "search", "bad"), ("pkg",))
    assert not (tmp_path / "escape").exists()


def test_core_has_no_framework_imports():
    from pathlib import Path

    root = Path(__file__).parents[1] / "src/pipeline_agents"
    for name in ["contracts", "storage", "repository", "integration", "coordinator", "sandbox"]:
        tree = ast.parse((root / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(("openhands", "langgraph", "adapters"))
            if isinstance(node, ast.Import):
                assert not any(n.name.startswith(("openhands", "langgraph")) for n in node.names)


@pytest.mark.docker
def test_real_container_pipeline_and_restart(tmp_path):
    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    c = Coordinator(tmp_path / "run", repo, FixtureAdapter("implementer"), FixtureAdapter("critic"))
    c.store.create(TaskSpec("one", "return 42", ("value.py",), "value", CHECKS))
    result = c.run()
    assert result[0]["state"] == "integrated"
    assert c.run() == result
    assert len(list(c.store.db.execute("SELECT * FROM integrations"))) == 1
    c.store.close()


def test_model_outage_bounded(tmp_path):
    class Broken(FixtureAdapter):
        def implement(self, context):
            raise ConnectionError("Model server unavailable")

    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    c = Coordinator(
        tmp_path / "run",
        repo,
        Broken("implementer"),
        FixtureAdapter("critic"),
        PassingCheckFixture(),
    )
    c.store.create(TaskSpec("one", "return 42", ("value.py",), "value", CHECKS, max_attempts=2))
    result = c.run()
    assert result[0] == {"key": "one", "state": "blocked", "attempts": 2}
    assert not list(c.store.db.execute("SELECT * FROM integrations"))
    c.store.close()


def test_evidence_audit_detects_orphan_receipt_and_duplicate_event(tmp_path):
    """Fixture adapters (not inference evidence) exercise the read-only exporter."""
    from pipeline_agents.evidence import export_run

    root = tmp_path / "demo"
    repo = create_repository(root / "project", {"README.md": "fixture"})
    c = Coordinator(
        root / "runtime",
        repo,
        FixtureAdapter("implementer"),
        FixtureAdapter("critic"),
        PassingCheckFixture(),
    )
    c.store.create(TaskSpec("one", "return 42", ("value.py",), "value", CHECKS))
    assert c.run()[0]["state"] == "integrated"
    run = export_run(root)
    assert run["audit"]["invariants_hold"] and run["audit"]["all_tasks_integrated"]
    assert all(run["audit"]["per_task"]["one"].values())
    assert run["sqlite_integrity"] == [{"integrity_check": "ok"}]

    main = git(repo, "rev-parse", "main")
    git(repo, "update-ref", "refs/pipeline/integrated/not-a-task", main)
    assert export_run(root)["audit"]["orphan_receipts"] == ["not-a-task"]
    git(repo, "update-ref", "-d", "refs/pipeline/integrated/not-a-task")

    c.store.event(c.store.tasks()[0]["id"], "integrated", {"commit": main})
    audit = export_run(root)["audit"]
    assert not audit["invariants_hold"]
    assert not audit["per_task"]["one"]["single_integrated_event"]
    c.store.close()
