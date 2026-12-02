"""Regression tests for the 2026-11-09 audit of the Nov 4-7 autorun (D26-D29).

Fixture runner processes only: nothing here is inference evidence."""

import json
import subprocess
from pathlib import Path

import pytest

from pipeline_agents.context_pack import BUDGETS, _feedback
from pipeline_agents.contracts import Candidate, Context
from pipeline_agents.sandbox import compact_check_output, parse_result
from pipeline_agents.worker_checks import draft_ledger, last_draft_files, salvageable_draft

TRACEBACK = (
    "ERROR: test_reference_examples (test_acceptance.Examples.test_reference_examples)\n"
    "Traceback (most recent call last):\n"
    '  File "/workspace/numkit/regimes.py", line 76, in hmm_forward_loglik\n'
    "IndexError: list index out of range\n"
)


def verbose_run(n_ok=250, prints="PRINTED BY THE AGENT\n"):
    ok = "".join(f"test_{i} (test_mod.Case.test_{i}) ... ok\n" for i in range(n_ok))
    return (prints + "test_reference_examples (test_acceptance.Examples."
            "test_reference_examples) ... ERROR\n" + ok + "=" * 70 + "\n" + TRACEBACK
            + "-" * 70 + f"\nRan {n_ok + 1} tests in 0.01s\n\nFAILED (errors=1)\n\n"
            'PIPELINE_CHECK_RESULT={"tests": 251, "failures": 0, "errors": 1, "skipped": 0}')


def test_compact_output_keeps_the_agents_prints_and_the_traceback():
    """D26: the old 6,000-character tail lost the agent's own output under ~250 passing
    lines (16 Ornith sessions ran out of iterations re-reading it)."""
    raw = verbose_run()
    assert "PRINTED BY THE AGENT" not in raw[-6000:]  # the recorded failure mode
    view = compact_check_output(raw, 6000)
    assert "PRINTED BY THE AGENT" in view and "IndexError: list index out of range" in view
    assert "[250 passing test lines omitted]" in view and "... ok" not in view
    assert parse_result(1, raw)[0] is False  # the verdict still reads the full output


def test_compact_output_respects_its_limit_and_keeps_both_ends():
    raw = verbose_run(n_ok=0, prints="HEAD-MARK\n" + "x" * 9000 + "\n")
    view = compact_check_output(raw, 1200)
    assert len(view) <= 1200
    assert view.startswith("HEAD-MARK") and "characters omitted" in view
    assert view.endswith('"skipped": 0}')


def test_feedback_truncation_keeps_the_tail():
    """D27: worker feedback items were cut to their first 1,200 bytes, which for a check
    failure is the status-line listing; the traceback never reached the retry."""
    item = "Independent acceptance checks failed:\n" + "y" * 5000 + "\nIndexError: TAIL"
    chosen, stats = _feedback([item], BUDGETS["worker"], "worker")
    assert chosen[0].startswith("Independent acceptance checks failed")
    assert chosen[0].endswith("IndexError: TAIL") and stats["truncated"] == 1
    assert len(chosen[0].encode()) <= BUDGETS["worker"].feedback_item_bytes + 120


def write_draft(session, seq, passed, files, output="", duplicate=False):
    draft = None
    if not duplicate:
        draft = f"d{seq}"
        root = session / "drafts" / draft
        root.mkdir(parents=True)
        (root / "result.json").write_text(json.dumps({"passed": passed, "output": output}))
        (root / "files.json").write_text(json.dumps({"files": files, "test_source": ""}))
    with (session / "drafts.jsonl").open("a") as f:
        f.write(json.dumps({"seq": seq, "draft": draft, "passed": passed,
                            "duplicate": duplicate, "has_files": bool(files)}) + "\n")


GOOD = {"numkit/a.py": "def f():\n    return 1\n"}


def test_only_a_last_passing_draft_with_files_is_salvageable(tmp_path):
    """Salvage mirrors DraftChecks.verified: what submit_candidate(files={}) would send."""
    write_draft(tmp_path, 0, True, GOOD)
    assert salvageable_draft(tmp_path) == GOOD
    write_draft(tmp_path, 1, False, {"numkit/a.py": "broken"})
    assert salvageable_draft(tmp_path) is None  # a later failing draft revokes it
    write_draft(tmp_path, 2, True, GOOD)
    write_draft(tmp_path, 3, False, GOOD, duplicate=True)
    assert salvageable_draft(tmp_path) is None  # so does a duplicate rejection
    write_draft(tmp_path, 4, True, {})
    assert salvageable_draft(tmp_path) is None  # base-only runs submit nothing
    assert [e["seq"] for e in draft_ledger(tmp_path)] == [0, 1, 2, 3, 4]


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    from pipeline_agents import pool_runtime
    from pipeline_agents.adapters.openhands import OpenHandsAdapter

    key = tmp_path / "key"
    key.write_text("k")
    monkeypatch.setattr(pool_runtime, "KEY_FILE", key)
    return OpenHandsAdapter(tmp_path / "ev", role="implementer", timeout=60,
                            endpoint="http://127.0.0.1:1")


def fake_runner(monkeypatch, behave):
    from pipeline_agents.adapters import openhands

    def run(cmd, **kwargs):
        session = Path(json.loads(Path(cmd[-1]).read_text())["session"])
        return behave(session, kwargs)

    monkeypatch.setattr(openhands.subprocess, "run", run)


CONTEXT = Context("t1", "implement f", ("numkit/a.py",), "base", {}, {},
                  acceptance_checks="import unittest\n")


def test_timed_out_session_submits_its_passing_draft(adapter, monkeypatch):
    """D28: cycle 8 T1 (sharpe-uncertainty) passed its checks, then timed out; the task
    and its three dependants were blocked. The draft now reaches checks and review."""
    def behave(session, kwargs):
        write_draft(session, 0, True, GOOD)
        raise subprocess.TimeoutExpired("runner", kwargs["timeout"])

    fake_runner(monkeypatch, behave)
    candidate = adapter.implement(CONTEXT)
    assert candidate.files == GOOD and candidate.summary.startswith("Salvaged")
    assert "salvaged by the platform" in candidate.discovery and adapter.last_salvaged
    outcome = json.loads(next(adapter.evidence.glob("*/outcome.json")).read_text())
    assert outcome["timeout"] is True and outcome["salvaged"] is True


def test_failed_session_reports_cause_and_last_draft_failure(adapter, monkeypatch):
    """D29: retries were told only "inspect <runner.log>"."""
    def behave(session, kwargs):
        write_draft(session, 0, False, GOOD, output=verbose_run())
        (session / "runner.log").write_text(
            "ERROR Agent reached maximum iterations limit (6).\n")
        return subprocess.CompletedProcess(["runner"], 1)

    fake_runner(monkeypatch, behave)
    with pytest.raises(RuntimeError) as err:
        adapter.implement(CONTEXT)
    text = str(err.value)
    assert text.startswith("SDK conversation failed. [max_iterations]")
    assert "1 run_checks drafts (0 passed)" in text and "IndexError" in text
    assert "inspect " in text and "runner.log" in text  # failure attribution still finds it
    assert not adapter.last_salvaged
    assert adapter.last_draft == GOOD  # D66: kept for the escalation hand-off


def test_last_draft_files_is_the_last_draft_that_carried_files(tmp_path):
    """D66: passed or failed, the last draft with files; probes (no files) are skipped."""
    assert last_draft_files(tmp_path) is None
    write_draft(tmp_path, 0, False, GOOD)
    write_draft(tmp_path, 1, False, {})  # a probe after it
    assert last_draft_files(tmp_path) == GOOD
    write_draft(tmp_path, 2, False, {"numkit/a.py": "later"})
    assert last_draft_files(tmp_path) == {"numkit/a.py": "later"}


def test_timeout_without_a_passing_last_draft_still_fails_as_a_timeout(adapter, monkeypatch):
    def behave(session, kwargs):
        write_draft(session, 0, True, GOOD)
        write_draft(session, 1, False, GOOD, output=verbose_run())
        raise subprocess.TimeoutExpired("runner", kwargs["timeout"])

    fake_runner(monkeypatch, behave)
    with pytest.raises(TimeoutError, match=r"timed out\. \[session_timeout\]"):
        adapter.implement(CONTEXT)


def test_reviews_are_never_salvaged(adapter, monkeypatch):
    def behave(session, kwargs):
        write_draft(session, 0, True, GOOD)
        raise subprocess.TimeoutExpired("runner", kwargs["timeout"])

    fake_runner(monkeypatch, behave)
    with pytest.raises(TimeoutError, match=r"^Bounded SDK conversation timed out$"):
        adapter.review(CONTEXT, Candidate(GOOD, "d", "s"))


def test_tool_call_count_reads_the_event_kind_after_long_reasoning(tmp_path):
    """Cycle 20 (2026-11-10): the D29 report said "after 0 tool calls and 3 run_checks
    drafts" because the SDK writes "kind" after the reasoning text, beyond the 400-character
    prefix that was searched. Event layout as recorded by the OpenHands SDK."""
    from pipeline_agents.adapters.openhands import _tool_calls

    events = tmp_path / "sdk" / "conv" / "events"
    events.mkdir(parents=True)
    action = {"id": "a", "source": "agent", "reasoning_content": "x" * 1500,
              "action": {"paths": ["numkit/a.py"]}, "kind": "ActionEvent"}
    for i, e in enumerate([{"kind": "SystemPromptEvent"}, action, {"kind": "ObservationEvent"},
                           action]):
        (events / f"event-{i:05d}.json").write_text(json.dumps(e, separators=(",", ":")))
    (events / "event-99999.json").write_text("{truncated")  # a partial write is skipped
    assert _tool_calls(tmp_path) == 2
