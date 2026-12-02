"""OpenHands SDK adapter with a local-only, process-isolated conversation runner."""

import json
import os
import re
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from ..config import HOME
from ..context_pack import BUDGETS, render_model_context
from ..contracts import (
    Candidate,
    Context,
    ContextRequested,
    Finding,
    InfrastructureFailure,
    Review,
)
from ..models import PRIMARY, RETIRED_MODELS, ROLES
from ..sandbox import compact_check_output
from ..symbols import TWIN_SUFFIX
from ..worker_checks import draft_ledger, last_draft_files, salvageable_draft

# Connection-level failures in the SDK runner log: the server is down or restarting.
# Timeouts are not here: a slow model is charged (it is evidence about the model/task).
INFRASTRUCTURE = re.compile(
    r"APIConnectionError|Connection refused|ConnectError|ConnectionResetError|"
    r"RemoteProtocolError|ServiceUnavailableError|Server disconnected")

RESIDENCY_LOCK = HOME / "runs" / "residency.lock"
SALVAGE_SUMMARY = ("Salvaged: the last run_checks draft passed but the session ended before "
                   "submit_candidate.")

# How a candidate session ended without a submission, from the runner log (first match).
SESSION_CAUSES = (
    ("context_window", re.compile(r"ContextWindowExceeded|exceeds the available context size")),
    ("max_iterations", re.compile(r"maximum\s+iterations\s+limit|MaxIterationsReached")),
    ("call_timeout", re.compile(r"litellm\.Timeout|APITimeoutError")),
    ("stuck_loop", re.compile(r"loop detected")),
)
ADVICE = {
    "session_timeout": "the session time limit was reached: send complete files in your "
    "first run_checks call and submit with empty files as soon as checks pass",
    "context_window": "the conversation outgrew the context window: read only the line "
    "ranges you need, keep counterexample tests short and submit as soon as checks pass",
    "max_iterations": "the tool-call limit was reached: do not use run_checks to read "
    "source; send complete files early and submit with empty files once checks pass",
    "call_timeout": "one model call exceeded its time limit: reason briefly and keep files "
    "small",
    "stuck_loop": "the same failing action was repeated: change approach",
    "no_submit": "the conversation ended without submit_candidate: submit with empty files "
    "after run_checks passes",
}


ACCESS_NOTE = {
    "package": "Your manager curated this context package for the task; unrelated repository "
    "files are deliberately absent. If an essential definition is missing, call "
    "request_context with the paths and the reason instead of guessing. ",
    "manager": "This is a curated package. You have read-only repository tools (read_file, "
    "search_repo, list_paths) with a byte budget; retrieve only what the task needs. ",
    "reviewer": "This is the independent evidence for review. Read-only repository tools "
    "(read_file, search_repo, list_paths) are available with a byte budget. ",
}
ROLE_OF_ACCESS = {"package": "worker", "manager": "manager", "reviewer": "reviewer"}


def twin_note(paths):
    """Review instruction for a designated cross-check twin (D37): a reviewer rejected cycle
    1's twin because its parent "already exports both functions with identical algorithm".
    Similarity is the purpose; independence is checked by the deterministic differential."""
    twins = [p for p in paths if p.endswith(TWIN_SUFFIX) and not p.startswith("tests/")]
    if not twins:
        return ""
    parents = ", ".join(p[: -len(TWIN_SUFFIX)] + ".py" for p in twins)
    return (f" {', '.join(twins)} is the designated independent re-implementation of "
            f"{parents} for a differential cross-check: algorithmic similarity to it is "
            "required and is not a duplicate defect; report it only if it imports, calls or "
            "re-exports that module.")


def _tool_calls(session):
    """Agent actions in the recorded SDK events. The event kind is written after the
    reasoning text, so it is read from the parsed event (a 400-character prefix check
    reported "0 tool calls" for every real session; found in cycle 20, 2026-11-10)."""
    n = 0
    for f in session.glob("sdk/*/events/*.json"):
        try:
            n += json.loads(f.read_text(errors="replace")).get("kind") == "ActionEvent"
        except (OSError, ValueError, AttributeError):
            pass
    return n


def session_report(session, cause=None, digest_chars=520):
    """What the next attempt needs from a session that produced no submission: how it
    ended, how far it got, and the last draft's failure. Until 2026-11-09 the feedback was
    only "inspect <runner.log>", so 47 of 73 failed Nov 4-7 sessions had check results the
    retry never saw. Compact: the worker feedback budget is 1,200 bytes per item."""
    if cause is None:
        try:
            log = (session / "runner.log").read_text(errors="replace")[-20_000:]
        except OSError:
            log = ""
        cause = next((name for name, rx in SESSION_CAUSES if rx.search(log)), "no_submit")
    ledger = draft_ledger(session)
    parts = [f"[{cause}] after {_tool_calls(session)} tool calls and {len(ledger)} "
             f"run_checks drafts ({sum(e['passed'] for e in ledger)} passed). "
             f"Advice: {ADVICE[cause]}."]  # fmt: skip
    last = ledger[-1] if ledger else None
    if last and last["duplicate"]:
        parts.append("Last draft was rejected as a copy of existing functionality.")
    elif last and not last["passed"]:
        try:
            result = json.loads((session / "drafts" / last["draft"] / "result.json")
                                .read_text())  # fmt: skip
            parts.append("Last draft failed:\n" + compact_check_output(result.get("output", ""),
                                                                       digest_chars))
        except (OSError, ValueError):
            pass
    parts.append(f"(inspect {session}/runner.log)")
    return " ".join(parts)


def _tools(context):
    """Tool grant for the runner. Workers get none beyond checks; managers and reviewers get
    read-only repository retrieval at the base commit with a byte budget."""
    if context is None:
        return {}
    execution = context.execution or {}
    if not execution.get("repo"):  # legacy fixtures and benchmarks: unchanged conditions
        return {"request_context": False, "retrieval": None}
    if context.access == "package":
        return {"request_context": True, "retrieval": None}
    budget = BUDGETS[ROLE_OF_ACCESS[context.access]].retrieval_bytes
    return {"request_context": False, "retrieval": {"repo": execution["repo"],
            "commit": execution["commit"], "budget_bytes": budget}}  # fmt: skip


class OpenHandsAdapter:
    def __init__(
        self, evidence: Path, model=PRIMARY, role="worker", timeout=None, endpoint=None,
        call_timeout=450, reasoning_budget=None,
    ):  # fmt: skip
        if "flash" in model.lower():
            raise PermissionError(
                "Flash Next is the Strategic General on llama.cpp; it is not a coding role"
            )
        if model in RETIRED_MODELS:
            raise PermissionError(f"Model {model} is retired: {RETIRED_MODELS[model]}")
        self.platform_role = "worker" if role in ("worker", "implementer") else "reviewer"
        if timeout is None:
            timeout = ROLES[self.platform_role].conversation_timeout
        self.evidence, self.model, self.timeout = evidence, model, timeout
        # endpoint: base URL of a platform-owned pool server (ADR-015); None means Ollama.
        self.endpoint, self.call_timeout = endpoint, call_timeout
        # Per-request reasoning budget (llama-server `reasoning_budget_tokens`); None keeps
        # the pool server's default. Pool backend only.
        self.reasoning_budget = reasoning_budget
        self.identity = f"openhands/{model}/{role}"
        evidence.mkdir(parents=True, exist_ok=True)

    def _call(self, prompt: str, kind: str, context=None, candidate=None):
        from ..qualification import ensure_operational_model
        from ..residency import ResidencyManager

        if self.endpoint is None:
            # Machine-wide lock: every coordinator on this host switches models through it.
            ResidencyManager(RESIDENCY_LOCK).acquire(self.model, self.platform_role)
            artifact = ensure_operational_model(self.model)
        else:
            # The pool guard holds the residency lock and verified the pinned blob hash.
            from ..pool_runtime import KEY_FILE, MODELS

            artifact = {"digest": "pool-blob-sha256:" + MODELS[self.model].blob_sha256}
        if len(prompt.encode()) > 24_000:
            raise ValueError("Context exceeds the Phase B bounded prompt budget")
        # Reset per call: a timed-out session must not report the previous session's
        # retrievals (they were attributed to the new context package until 2026-11-09).
        self.last_retrievals, self.last_salvaged, self.last_draft = [], False, None
        session = self.evidence / uuid.uuid4().hex
        session.mkdir()
        request = session / "request.json"
        request.write_text(
            json.dumps(
                {
                    "model": self.model,
                    "prompt": prompt,
                    "timeout": self.timeout,
                    "session": str(session),
                    "kind": kind,
                    "context": asdict(context) if context else None,
                    "candidate": asdict(candidate) if candidate else None,
                    "endpoint": self.endpoint,
                    "call_timeout": self.call_timeout,
                    "reasoning_budget": self.reasoning_budget,
                    "tools": _tools(context),
                }
            )
        )
        env = {k: os.environ[k] for k in ("PATH", "LANG", "LD_LIBRARY_PATH") if k in os.environ}
        env.update(
            {
                "PYTHONPATH": str(Path(__file__).parents[2]),
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "OTEL_SDK_DISABLED": "true",
                "OPENHANDS_SUPPRESS_BANNER": "1",
                "DO_NOT_TRACK": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        if self.endpoint is not None:
            env["PIPELINE_POOL_KEY"] = KEY_FILE.read_text().strip()
        started = time.monotonic()
        with (session / "runner.log").open("w") as log:
            try:
                process = subprocess.run(
                    [sys.executable, "-m", "pipeline_agents.adapters.sdk_runner", str(request)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=self.timeout + 45,
                )
            except subprocess.TimeoutExpired:
                process = None
        if process is None:
            self._read_retrievals(session)
            salvaged = self._salvage(session, kind)
            (session / "outcome.json").write_text(json.dumps(
                {"timeout": True, "elapsed_seconds": time.monotonic() - started,
                 "salvaged": salvaged is not None}))  # fmt: skip
            if salvaged is not None:
                return salvaged
            if kind != "candidate":
                raise TimeoutError("Bounded SDK conversation timed out")
            self.last_draft = last_draft_files(session)  # D66: for the escalation hand-off
            raise TimeoutError("Bounded SDK conversation timed out. "
                               + session_report(session, "session_timeout"))
        meta = {
            "identity": self.identity,
            "elapsed_seconds": time.monotonic() - started,
            "exit_code": process.returncode,
            "inference": "actual_local",
            "framework": "openhands",
            "backend": "pool" if self.endpoint else "ollama",
            "model_digest": artifact["digest"],
        }
        self._read_retrievals(session)
        output = session / "response.json"
        if process.returncode or not output.exists():
            tail = (session / "runner.log").read_text(errors="replace")[-6000:]
            if INFRASTRUCTURE.search(tail):  # the model server, not the model, failed
                (session / "outcome.json").write_text(json.dumps(meta, indent=2))
                raise InfrastructureFailure(
                    f"model server unreachable; inspect {session}/runner.log")
            salvaged = self._salvage(session, kind)
            meta["salvaged"] = salvaged is not None
            (session / "outcome.json").write_text(json.dumps(meta, indent=2))
            if salvaged is not None:
                return salvaged
            if kind != "candidate":
                raise RuntimeError(f"SDK conversation failed; inspect {session}/runner.log")
            self.last_draft = last_draft_files(session)  # D66: for the escalation hand-off
            raise RuntimeError("SDK conversation failed. " + session_report(session))
        (session / "outcome.json").write_text(json.dumps(meta, indent=2))
        return json.loads(output.read_text())

    def _read_retrievals(self, session):
        retrievals = session / "retrievals.jsonl"
        self.last_retrievals = (
            [json.loads(x) for x in retrievals.read_text().splitlines() if x.strip()]
            if retrievals.exists() else []
        )  # fmt: skip
        self.last_session = session.name

    def _salvage(self, session, kind):
        """A candidate session that ended (time limit, iteration limit, context window,
        no finish call) after its last run_checks draft passed: submit that exact draft,
        labelled. Nov 4-7 autorun: 9 sessions discarded a passing draft, and 5 of those
        tasks were later blocked (3 quarantined items). Never for reviews; the draft still
        goes through the coordinator's independent checks and an isolated review."""
        if kind != "candidate":
            return None
        files = salvageable_draft(session)
        if files is None:
            return None
        self.last_salvaged = True
        return {"files": files, "summary": SALVAGE_SUMMARY,
                "discovery": "[salvaged by the platform: the session ended before "
                             "submit_candidate; discovery was not reported]"}

    def implement(self, context: Context) -> Candidate:
        prompt = (
            "Implement the bounded task from the context below. Inspect the supplied source and "
            "capability registry first; avoid duplicate implementations. "
            + (ACCESS_NOTE[context.access] if (context.execution or {}).get("repo") else "")
            + "Return complete changed "
            "files only, including useful unittest tests. Do not change public contracts or files "
            "outside owned paths. Address all revision feedback. "
            "You have no terminal or host tools. Use run_checks with your proposed files before "
            "submission; inspect failures and revise until checks pass. "
            "The coordinator will apply your candidate and independently execute acceptance tests. "
            "Use submit_candidate; after run_checks passes, submit with empty files to send "
            "that exact verified draft. submit_candidate with files runs the checks on those "
            "files first and submits them only if they pass. Both keep the files you sent earlier "
            "in this session: send only the files you add or change. Every tool result ends "
            "with your remaining tool-call budget. "
            "Keep implementation under 70 lines and tests under 40 lines. "
            "Omit lengthy docstrings. Required fields are: "
            "files (empty for the verified draft, or an object mapping relative path to full file "
            "text), discovery (specific existing "
            "functionality inspected), summary (brief change explanation).\nCONTEXT:\n"
            + render_model_context(context)
        )
        result = self._call(prompt, "candidate", context=context)
        if set(result) == {"context_request"}:
            request = result["context_request"]
            raise ContextRequested(request.get("paths", ()), request.get("reason", ""))
        if set(result) != {"files", "discovery", "summary"} or not isinstance(
            result["files"], dict
        ):
            raise ValueError("Invalid candidate response schema")
        if any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in result["files"].items()
        ):
            raise ValueError("Candidate files must be strings")
        return Candidate(**result)

    def review(self, context: Context, candidate: Candidate) -> Review:
        # No implementation conversation, summary, self-assessment, or private test results.
        prompt = (
            "You are an independent skeptical code reviewer. Inspect the specification, base "
            "source, existing capabilities and proposed changed files. Search for concrete bugs, "
            "duplicate functionality, interface conflicts and incorrect assumptions. Do not trust "
            "a proposed change merely because it looks plausible. Reject actual defects and "
            "explain a reproducible counterexample or exact contract conflict. "
            "Use run_checks to verify your counterexamples against the candidate; reviewers "
            "cannot change candidate files: run_checks takes only test_source, the candidate's "
            "files are already in place (never resend them). Do not claim an output without "
            "checking it. "
            "Approve correct changes without speculative objections. The candidate has already "
            "passed the platform's independent acceptance checks, including hidden differential "
            "tests against a reference and property tests: spend your effort on what tests cannot "
            "see (contract and interface conflicts, duplication, scope, unsafe or unclear code, "
            "unhandled specification cases). Budget: at most two run_checks calls with focused "
            "tests of at most 40 lines each, then submit. Use submit_review with fields "
            '{"approved": boolean, "findings": [{"category": "bug|duplicate|'
            'interface|assumption", "location": "path:symbol", "evidence": "specific evidence"}]}. '
            "An approved review must have no findings."
            + twin_note(context.paths)
            + (" " + ACCESS_NOTE["reviewer"] if (context.execution or {}).get("repo") else "")
            + "\nCONTEXT:\n"
            + render_model_context(replace(context, feedback=()))
            + "\nPROPOSED_FILES:\n"
            + json.dumps(candidate.files)
        )
        result = self._call(prompt, "review", context=context, candidate=candidate)
        if set(result) != {"approved", "findings"} or type(result["approved"]) is not bool:
            raise ValueError("Invalid review response schema")
        # Model output is untrusted: a finding with missing or extra keys is an invalid
        # review (ValueError), never a crash. Run B: Ornith sent a "summary" key.
        keys = {"category", "location", "evidence"}
        if not isinstance(result["findings"], list) or any(
            not isinstance(x, dict) or set(x) != keys for x in result["findings"]
        ):
            raise ValueError("Invalid review finding schema")
        findings = tuple(Finding(**x) for x in result["findings"])
        if any(
            not f.location
            or not f.evidence
            or f.category not in {"bug", "duplicate", "interface", "assumption"}
            for f in findings
        ):
            raise ValueError("Review findings require categorized, located evidence")
        return Review(result["approved"], findings)
