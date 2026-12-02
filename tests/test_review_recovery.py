"""Review-infrastructure retries, restart reuse of durable reviews and sandbox deadlines.

Adapters here are deterministic fixtures; they are not real-model evidence.
"""

import json
import subprocess
import time
import uuid
from dataclasses import asdict

import pytest
from test_pipeline import CHECKS, FixtureAdapter, PassingCheckFixture, prepared

from pipeline_agents import sandbox as sandbox_module
from pipeline_agents.contracts import Finding, Review, TaskSpec
from pipeline_agents.coordinator import REVIEW_INFRA_ATTEMPTS, Coordinator
from pipeline_agents.integration import Integrator
from pipeline_agents.repository import create_repository


class FlakyReviewer(FixtureAdapter):
    def __init__(self, identity, failures):
        super().__init__(identity)
        self.failures, self.calls = failures, 0

    def review(self, context, candidate):
        self.calls += 1
        if self.calls <= self.failures:
            raise TimeoutError("Bounded SDK conversation timed out")
        return super().review(context, candidate)


def coordinator(tmp_path, reviewer, max_attempts=3):
    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    c = Coordinator(
        tmp_path / "run", repo, FixtureAdapter("implementer"), reviewer, PassingCheckFixture()
    )
    task = c.store.create(
        TaskSpec("one", "return 42", ("value.py",), "value", CHECKS, max_attempts=max_attempts)
    )
    return c, task


def events(c, kind):
    return list(c.store.db.execute("SELECT * FROM events WHERE kind=?", (kind,)))


def test_review_infrastructure_failure_does_not_discard_candidate(tmp_path):
    reviewer = FlakyReviewer("critic", failures=REVIEW_INFRA_ATTEMPTS - 1)
    c, task = coordinator(tmp_path, reviewer, max_attempts=1)
    result = c.run()
    assert result == [{"key": "one", "state": "integrated", "attempts": 1}]
    assert len(events(c, "review_infrastructure_failure")) == REVIEW_INFRA_ATTEMPTS - 1
    assert reviewer.calls == REVIEW_INFRA_ATTEMPTS
    c.store.close()


def test_review_infrastructure_retries_are_bounded(tmp_path):
    reviewer = FlakyReviewer("critic", failures=100)
    c, task = coordinator(tmp_path, reviewer, max_attempts=1)
    result = c.run()
    assert result == [{"key": "one", "state": "blocked", "attempts": 1}]
    assert reviewer.calls == REVIEW_INFRA_ATTEMPTS
    assert "Review infrastructure failure" in c.store.task(task)["feedback"]
    assert not list(c.store.db.execute("SELECT * FROM integrations"))
    c.store.close()


def test_recorded_rejection_survives_restart_without_review_shopping(tmp_path):
    reviewer = FlakyReviewer("critic", failures=0)
    c, task = coordinator(tmp_path, reviewer)
    c.implement(c.store.task(task), lambda _: None)
    t = c.store.task(task)
    # Simulate a crash after a rejecting review was recorded but before reject().
    rejection = Review(False, (Finding("bug", "value.py:value", "recorded counterexample"),))
    c.store.db.execute(
        "INSERT INTO reviews VALUES(?,?,?,?,?,?)",
        (
            str(uuid.uuid4()),
            task,
            t["generation"],
            "critic",
            t["candidate_commit"],
            json.dumps(asdict(rejection)),
        ),
    )
    c.review(c.store.task(task))
    assert reviewer.calls == 0
    assert c.store.task(task)["state"] == "ready"
    assert "recorded counterexample" in c.store.task(task)["feedback"]
    assert len(events(c, "review_reused_after_restart")) == 1
    c.store.close()


def test_integration_refuses_candidate_with_any_recorded_rejection(tmp_path):
    s, repo, task, commit = prepared(tmp_path)
    rejection = Review(False, (Finding("bug", "value.py:value", "counterexample"),))
    s.db.execute(
        "INSERT INTO reviews VALUES(?,?,?,?,?,?)",
        ("r2", task, s.task(task)["generation"], "critic-2", commit, json.dumps(asdict(rejection))),
    )
    with pytest.raises(PermissionError, match="rejected"):
        Integrator(s, repo).integrate(task)
    assert s.task(task)["state"] == "accepted"
    s.close()


def test_deadline_is_reported_for_continuation(tmp_path):
    class Slow(FixtureAdapter):
        def implement(self, context):
            time.sleep(1.2)
            return super().implement(context)

    repo = create_repository(tmp_path / "project", {"README.md": "fixture"})
    c = Coordinator(
        tmp_path / "run", repo, Slow("implementer"), FixtureAdapter("critic"), PassingCheckFixture()
    )
    c.store.create(TaskSpec("one", "return 42", ("value.py",), "value", CHECKS))
    result = c.run(max_seconds=1)
    assert c.deadline_reached and result[0]["state"] == "review"
    c.store.close()


@pytest.mark.docker
def test_container_self_terminates_without_client_deadline(tmp_path, monkeypatch):
    """If the docker CLI never enforces its timeout, the in-container deadline still does."""
    workspace, checks = tmp_path / "workspace", tmp_path / "checks"
    workspace.mkdir()
    checks.mkdir()
    (checks / "test_hang.py").write_text(
        "import time, unittest\nclass T(unittest.TestCase):\n"
        " def test_hang(self): time.sleep(600)\n"
    )
    real_run = subprocess.run

    def run_without_client_timeout(args, **kwargs):
        kwargs.pop("timeout", None)
        return real_run(args, **kwargs)

    monkeypatch.setattr(sandbox_module.subprocess, "run", run_without_client_timeout)
    started = time.monotonic()
    result = sandbox_module.DockerSandbox(timeout=1).check(workspace, checks)
    assert not result.passed
    assert result.metadata["exit_code"] == 137
    assert time.monotonic() - started < 60


def test_check_result_parsing_is_ordered_and_fail_closed():
    from pipeline_agents.sandbox import parse_result

    ok = '{"tests": 6, "failures": 0, "errors": 0, "skipped": 0}'
    # Observed: stdout marker interleaved mid-line with stderr test progress.
    assert parse_result(0, f"test_long_chain ... PIPELINE_CHECK_RESULT={ok}\nok\n")[0]
    assert parse_result(0, f"ran\nPIPELINE_CHECK_RESULT={ok}\n")[0]
    assert not parse_result(1, f"PIPELINE_CHECK_RESULT={ok}\n")[0]
    assert not parse_result(0, f"PIPELINE_CHECK_RESULT={ok}\nPIPELINE_CHECK_RESULT={ok}\n")[0]
    assert not parse_result(0, "no marker\n")[0]
    bad = '{"tests": 6, "failures": 1, "errors": 0, "skipped": 0}'
    assert not parse_result(0, f"PIPELINE_CHECK_RESULT={bad}\n")[0]
    assert not parse_result(0, 'PIPELINE_CHECK_RESULT={"tests": 6,\n')[0]
