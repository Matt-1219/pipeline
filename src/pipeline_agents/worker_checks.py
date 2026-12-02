"""Restricted draft/counterexample execution, reusable by any worker adapter."""

import hashlib
import json
import re
import uuid
from dataclasses import asdict
from pathlib import Path

from .contracts import Candidate, Context
from .durable import atomic_json
from .repository import validate_path
from .sandbox import DockerSandbox, compact_check_output
from .symbols import duplicates_from_index, structural_duplicates


def fingerprint(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


# Tool parameters a small model sometimes nests inside `files` (Nov 4-7 run: 5 Ornith drafts
# rejected as "Out-of-scope candidate path: security_risk" or "...: test_source"). None of
# them can be a repository path: a path has a directory or an extension.
MISPLACED_ARGUMENTS = ("test_source", "security_risk", "summary", "discovery", "message")


_FAILED = re.compile(r"^(FAIL|ERROR): \S+ \(([\w.]+)\)", re.M)
_ACCEPTANCE_OK = re.compile(r"\(test_acceptance\.[\w.]+\)[^\n]*\.\.\. ok$", re.M)


def own_test_verdict(output, files):
    """D55 (2026-11-10): one line stating that every platform acceptance test passes and only
    tests the candidate wrote or changed fail, or "" in any other case. In cycles 22 and 23 a
    27B implementation that matched the reference was held back until its session ended by
    its own new unit test (a hand-computed expected value 0.5 off; a ValueError the contract
    does not require). The run still fails: the candidate's tests join main's suite."""
    own = {Path(p).stem for p in files if p.startswith("tests/") and p.endswith(".py")}
    failing = [m[2] for m in _FAILED.finditer(output or "")]
    modules = {name.split(".", 1)[0] for name in failing}
    if not failing or not own or not modules <= own:
        return ""
    if not _ACCEPTANCE_OK.search(output):  # the claim needs acceptance tests that ran and passed
        return ""
    names = ", ".join(sorted(set(failing))[:6])
    return ("VERDICT: every platform acceptance test passes; only tests in your own test files "
            f"fail ({names}). Their expected values are yours, not the platform's: check them "
            "against the reference examples in the acceptance checks before changing code that "
            "already passes the platform tests.\n")


def lift_misplaced_arguments(files, test_source=""):
    """(files, test_source, moved): tool arguments nested inside `files` are taken out.

    A nested `test_source` becomes the counterexample source when none was given; the other
    names are dropped (they carry no file content). Real paths are never touched, and path
    scope is still enforced by `validate_path` on what remains."""
    files, moved = dict(files or {}), []
    for key in MISPLACED_ARGUMENTS:
        if key in files and isinstance(files[key], str):
            value = files.pop(key)
            moved.append(key)
            if key == "test_source" and not (test_source or "").strip():
                test_source = value
    return files, test_source, moved


_EXCEPTION_LINE = re.compile(r"^(?:\w+\.)*\w+(?:Error|Exception|Failure)\b.*$", re.M)

# D57 (2026-11-11). Of 119 Ornith tool calls in the 4-slot replay (evidence/replay-1110-16-p4)
# 24 (20%) were submit_candidate calls rejected before anything executed (16 of them carried
# complete files), 26 (22%) were run_checks calls without files (probes) and 7 (6%) were
# redundant context requests answered in-session; 6 of 16 first attempts ended at the
# six-call limit without a submission.
EXPLORATION_ALLOWANCE = 3  # probe/answer calls that do not use up implementation calls
REPEAT_THRESHOLD = 3  # consecutive drafts with one failure signature


class SubmissionFailedChecks(Exception):
    """A submission whose files were checked (D57) and failed: nothing was submitted."""

    def __init__(self, result):
        super().__init__("submitted files failed the checks")
        self.result = result


class StepBudget:
    """Tool-call accounting for one bounded candidate session (D57).

    The conversation's iteration cap is ``base`` implementation calls plus every exploration
    call (a run_checks probe without files, or a context request answered in-session) up to
    ``allowance``: exploration no longer uses up the calls that produce drafts. The cap is
    only ever raised, by at most ``allowance``; the session time limit is unchanged. Each
    tool result carries a footer with what is left, so a small model can plan its calls.
    OpenHands' own stuck detector compares actions verbatim (including the model's free-text
    ``discovery`` and thought), so six rejected submissions in a row were never "repeats"."""

    KINDS = ("draft", "probe", "answer", "rejected", "submitted", "request")

    def __init__(self, base=6, allowance=EXPLORATION_ALLOWANCE, time_limit=None, clock=None):
        import time

        self.base, self.allowance, self.time_limit = base, allowance, time_limit
        self.clock = clock or time.monotonic
        self.started = self.clock()
        self.steps = self.explored = self.rejected_streak = 0
        self.kinds = []

    @property
    def cap(self):
        return self.base + self.explored

    def record(self, kind):
        """Account for one tool call; returns how much to raise the conversation cap (0/1)."""
        if kind not in self.KINDS:
            raise ValueError(f"unknown step kind {kind!r}")
        self.steps += 1
        self.kinds.append(kind)
        self.rejected_streak = self.rejected_streak + 1 if kind == "rejected" else 0
        if kind in ("probe", "answer") and self.explored < self.allowance:
            self.explored += 1
            return 1
        return 0

    def footer(self):
        """Calls left, and for a timed session how many fit at the session's own pace: the
        27B's limit is time, not calls (cycles 20-24: 9 of 19 27B implementer sessions hit
        the 1,500 s limit at a median 166-300 s per call, 3 of them before any draft)."""
        left = max(0, self.cap - self.steps)
        text = f"[budget: {left} tool call{'s' if left != 1 else ''} left"
        if self.allowance:
            text += (f", of which up to {self.allowance - self.explored} may be run_checks "
                     "without files")  # fmt: skip
        effective, late = left, False
        if self.time_limit:
            elapsed = self.clock() - self.started
            text += f"; {int(elapsed)} of {int(self.time_limit)} s used"
            if self.steps and elapsed > 0:
                fit = max(0, int((self.time_limit - elapsed) // (elapsed / self.steps)))
                if fit < left:
                    text += f"; at your pace about {fit} more call{'s' if fit != 1 else ''} fit"
                    effective = fit
            drafted = any(k in ("draft", "submitted") for k in self.kinds)
            late = not drafted and elapsed >= 0.4 * self.time_limit
        if effective <= 2 or late:
            text += "; send complete files now: submit_candidate with files runs the checks"
        return text + "]"

    def as_record(self):
        return {"base": self.base, "allowance": self.allowance, "explored": self.explored,
                "steps": self.steps, "kinds": list(self.kinds)}  # fmt: skip


def failure_signature(output):
    """(failing test names, last exception line): equal for drafts that fail the same way."""
    failing = frozenset(m[0] for m in _FAILED.finditer(output or ""))
    errors = _EXCEPTION_LINE.findall(output or "")
    return (failing, errors[-1].strip()[:200] if errors else "")


class DraftChecks:
    def __init__(self, session: Path, context: Context, candidate: Candidate | None = None,
                 sandbox=None):  # fmt: skip
        self.session, self.context, self.candidate = session, context, candidate
        self.sandbox = sandbox
        self.calls = 0
        self.verified_files = None
        self.verified = None  # exact files of the latest passing implementer draft
        self.signatures = []  # failure signature of each failed draft with files, in order
        # D60: the implementer's working set. Every call's files replace or add to the files
        # sent before in this session; until 2026-11-11 each call ran only its own files on
        # the base, so a worker that resent just its fixed test lost its module (8 sessions
        # in three replays failed importing a module they had sent one call earlier).
        self.working = {}

    def run(self, files: dict[str, str], test_source=""):
        files, test_source, _ = lift_misplaced_arguments(files, test_source)
        ignored = []
        if self.candidate is not None and files:
            # D62: 54 of the 66 refused reviewer calls in 98 recorded reviews resent the
            # candidate's own files unchanged (26% of review time went into generating
            # refused calls). An identical copy changes nothing, so it runs against the
            # candidate; any file that differs is still refused.
            if any(self.candidate.files.get(p) != v for p, v in files.items()):
                raise PermissionError("Reviewers cannot modify candidate files")
            ignored, files = sorted(files), {}
        for path in files:
            validate_path(path, self.context.paths)
        sent, kept = dict(files), {}
        if self.candidate is None:
            kept = {p: v for p, v in self.working.items() if p not in sent}
            files = {**kept, **sent}
            self.working = dict(files)
        if (
            len(test_source.encode()) > 12_000
            or sum(len(v.encode()) for v in files.values()) > 100_000
        ):
            raise ValueError("Draft exceeds execution budget")
        execution = self.context.execution or {}
        if not files:
            duplicates = []
        elif "duplicate_index" in execution:
            duplicates = duplicates_from_index(execution["duplicate_index"], files)
        else:
            duplicates = structural_duplicates(self.context.files, files)
        if duplicates:
            self.calls += 1
            self.verified_files = None
            self.verified = None
            self._ledger(None, False, duplicate=True, sent=sent, kept=kept)
            return {
                "passed": False,
                "duplicate_findings": [asdict(f) for f in duplicates],
                "output": "Rejected before execution: copies existing functionality.",
            }
        if not self.context.acceptance_checks and not test_source.strip():
            raise ValueError(
                "Provide unittest counterexamples when no acceptance suite is supplied"
            )
        root = self.session / "drafts" / uuid.uuid4().hex
        workspace, checks = root / "workspace", root / "checks"
        workspace.mkdir(parents=True)
        checks.mkdir()
        # The workspace is the full base tree (or the referee overlay), never just the
        # files shown to the model: a curated prompt must not change what executes.
        if execution.get("repo"):
            from .repomap import archive

            archive(Path(execution["repo"]), execution["commit"], workspace)
            base = {}
        else:
            base = execution.get("overlay") or self.context.files
        contents = {
            **base,
            **(self.candidate.files if self.candidate else {}),
            **files,
        }
        for path, content in contents.items():
            validate_path(path, (path,))
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        if self.context.acceptance_checks:
            (checks / "test_acceptance.py").write_text(self.context.acceptance_checks)
        if test_source.strip():
            (checks / "test_counterexample.py").write_text(test_source)
        result = (self.sandbox or DockerSandbox()).check(workspace, checks)
        atomic_json(root / "result.json", asdict(result))
        # The proposed files, so a session that ends before submitting can be salvaged or
        # its last draft reported to the next attempt (adapters.openhands.session_outcome).
        atomic_json(root / "files.json", {"files": dict(files), "test_source": test_source})
        self.calls += 1
        self._ledger(root.name, result.passed, has_files=bool(files), sent=sent, kept=kept)
        if result.passed:
            self.verified_files = fingerprint(files)
            self.verified = dict(files)
        else:
            self.verified_files = None
            self.verified = None
        verdict = "" if result.passed else own_test_verdict(
            result.output, {**(self.candidate.files if self.candidate else {}), **files})
        if verdict and files and self.candidate is None:
            verdict = self._reference_triage(root, workspace, result.output, files) + verdict
        if files and not result.passed:
            verdict = self._repeat_note(result.output) + verdict
        elif files:
            self.signatures = []
        out = {
            "passed": result.passed,
            "output": verdict + compact_check_output(result.output, 6000),
            "metadata": result.metadata,
            "draft_id": root.name,
        }
        if kept:
            out["files_checked"] = {"sent_in_this_call": sorted(sent),
                                    "kept_from_earlier_calls": sorted(kept)}  # fmt: skip
        if ignored:
            out["note"] = ("The files you sent are identical to the candidate's and were not "
                           "needed: the candidate is already in place. Send only test_source.")
        return out

    def _reference_triage(self, root, workspace, output, files):
        """D58: rerun the candidate's own tests with the reference implementation in place of
        the candidate's module; return the per-test verdict line ("" if inconclusive)."""
        import shutil

        from .reference_triage import (
            APPEND_MARKER,
            failing_tests,
            note,
            reference_overlay,
            triage,
        )

        overlay, append = reference_overlay(self.context)
        own = {Path(p).stem for p in files if p.startswith("tests/") and p.endswith(".py")}
        own_failing = failing_tests(output, own)
        if not overlay or not own_failing:
            return ""
        ref_root = root / "reference"
        ref_ws, ref_checks = ref_root / "workspace", ref_root / "checks"
        shutil.copytree(workspace, ref_ws, symlinks=True)
        ref_checks.mkdir()
        for path, source in overlay.items():
            validate_path(path, (path,))
            target = ref_ws / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if append and target.exists():
                source = target.read_text() + APPEND_MARKER + source
            target.write_text(source)
        ref = (self.sandbox or DockerSandbox()).check(ref_ws, ref_checks)
        wrong, disagrees, broken = triage(own_failing, ref.output, output)
        atomic_json(ref_root / "triage.json", {"own_failing": own_failing, "wrong": wrong,
                                               "disagrees": disagrees, "broken": broken,
                                               "append": append,
                                               "reference_paths": sorted(overlay),
                                               "output": ref.output[-6000:]})  # fmt: skip
        return note(wrong, disagrees, broken)

    def _repeat_note(self, output):
        """D57: a semantic repeat detector. Drafts that keep failing the same tests with the
        same final error get one explicit line; the check result itself is unchanged."""
        signature = failure_signature(output)
        self.signatures.append(signature)
        recent = self.signatures[-REPEAT_THRESHOLD:]
        if len(recent) < REPEAT_THRESHOLD or not signature[0] or len(set(recent)) != 1:
            return ""
        names = ", ".join(sorted(signature[0])[:4])
        return (f"REPEATED FAILURE: your last {REPEAT_THRESHOLD} drafts failed the same tests "
                f"({names}) with the same error ({signature[1] or 'assertion'}). Your changes "
                "do not reach the cause: reread the failing assertion and its expected value "
                "against the specification and the reference examples, or request context, "
                "before another draft.\n")

    def submit(self, files: dict[str, str]):
        """D57: submit_candidate. Empty files, or the exact verified files, submit the verified
        draft as before. Any other files are checked first, exactly like run_checks (the same
        ledger, salvage and duplicate rules), and are submitted only if that check passes;
        otherwise SubmissionFailedChecks carries the check result and nothing is submitted.
        Until 2026-11-11 such files were rejected unchecked ("run_checks must pass").
        Returns (files to submit, check result or None)."""
        files, _, _ = lift_misplaced_arguments(files)
        if not files:
            return self.resolve_submission(files), None
        merged = {**self.working, **files} if self.candidate is None else files
        if self.verified is not None and fingerprint(merged) == self.verified_files:
            return dict(self.verified), None
        result = self.run(files)
        if not result["passed"]:
            raise SubmissionFailedChecks(result)
        return dict(self.verified), result

    def _ledger(self, draft_id, passed, duplicate=False, has_files=False, sent=(), kept=()):
        """Append-only record of every completed run_checks call, in order. Its last entry
        mirrors ``self.verified``: a session's submittable draft is the last entry exactly
        when that entry passed with files (``draft_ledger``). ``sent`` and ``kept`` are the
        paths this call carried and those the D60 working set added from earlier calls."""
        with (self.session / "drafts.jsonl").open("a") as f:
            f.write(json.dumps({"seq": self.calls, "draft": draft_id, "passed": passed,
                                "duplicate": duplicate, "has_files": has_files,
                                "sent": sorted(sent), "kept": sorted(kept)}) + "\n")

    def resolve_submission(self, files: dict[str, str]) -> dict[str, str]:
        """Return the exact verified files to submit, or explain the mismatch.

        Empty ``files`` submits the latest passing draft by reference, so a model never
        has to re-emit (and accidentally re-format) verified source.
        """
        if self.verified is None:
            raise PermissionError("run_checks must pass before submission")
        files, _, _ = lift_misplaced_arguments(files)
        if not files:
            return dict(self.verified)
        if fingerprint(files) == self.verified_files:
            return dict(files)
        differing = sorted(
            p for p in set(files) | set(self.verified) if files.get(p) != self.verified.get(p)
        )
        whitespace_only = all(
            "".join((files.get(p) or "").split()) == "".join((self.verified.get(p) or "").split())
            for p in differing
        )
        raise PermissionError(
            "Submitted files differ from the last passing draft in "
            + ", ".join(differing)
            + (" (whitespace only)" if whitespace_only else "")
            + ". Submit with empty files to use the verified draft exactly, or rerun checks."
        )


def draft_ledger(session: Path) -> list[dict]:
    path = session / "drafts.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def salvageable_draft(session: Path) -> dict[str, str] | None:
    """The files of the session's verified draft, if the conversation ended before
    submitting it: the last completed run_checks call passed with files. This is exactly
    what ``submit_candidate`` with empty files would have sent. The coordinator still runs
    the acceptance checks independently and an isolated reviewer still reviews it."""
    ledger = draft_ledger(session)
    if not ledger or not ledger[-1]["passed"] or not ledger[-1]["has_files"]:
        return None
    data = json.loads((session / "drafts" / ledger[-1]["draft"] / "files.json").read_text())
    return dict(data["files"]) or None


def last_draft_files(session: Path) -> dict[str, str] | None:
    """The files of the session's last run_checks draft that carried files, passed or not
    (D66). A session that ends without submitting (iteration or time limit) still leaves
    the worker's best attempt, and its failures are already in the attempt's feedback; the
    escalated manager gets the files to fix instead of starting over (cycle 27 T2: Ornith's
    last draft passed every test except one ic_decay case, and the 27B was told "the worker
    produced no candidate"). Information for the manager only: nothing is submitted."""
    for entry in reversed(draft_ledger(session)):
        if entry["has_files"]:
            try:
                data = json.loads((session / "drafts" / entry["draft"] / "files.json")
                                  .read_text())  # fmt: skip
            except (OSError, ValueError):
                return None
            return dict(data.get("files") or {}) or None
    return None


class CandidateSession:
    """Tool semantics of one candidate session (D57), independent of the agent framework:
    every method returns (observation text, cap extension, ...) and the adapter only applies
    the extension to its iteration limit. ``budget`` None keeps the pre-D57 accounting."""

    NOTHING_VERIFIED = ("Submission rejected: no run_checks draft has passed yet, so there is "
                        "nothing to submit by reference. Put your complete files in "
                        "submit_candidate's files: they are checked first and submitted only "
                        "if the checks pass.")  # fmt: skip

    def __init__(self, checks: DraftChecks, budget: StepBudget | None = None, log=None):
        self.checks, self.budget, self.log = checks, budget, log

    def _account(self, kind, text):
        extend = self.budget.record(kind) if self.budget else 0
        if self.log is not None:
            with Path(self.log).open("a") as f:
                f.write(json.dumps({"step": self.budget.steps if self.budget else None,
                                    "kind": kind, "extend": extend,
                                    "cap": self.budget.cap if self.budget else None}) + "\n")
        if self.budget:
            text = f"{text}\n{self.budget.footer()}"
        return text, extend

    def _scope(self, exc):
        """An out-of-scope path error names the paths the task may write (D57: 3 of 7 rejected
        submissions in the D57 replay guessed a test file name such as tests/test_tailrisk.py)."""
        text = str(exc)
        if "Out-of-scope candidate path" in text:
            text += ". This task may write only: " + ", ".join(self.checks.context.paths)
        return text

    def run_checks(self, files, test_source=""):
        has_files = bool(lift_misplaced_arguments(files, test_source)[0])
        try:
            result = self.checks.run(files, test_source)
        except Exception as exc:  # scope or budget errors are reported to the model
            result = {"passed": False, "error": self._scope(exc)}
        return self._account("draft" if has_files else "probe", json.dumps(result))

    def submit(self, files):
        """(text, extend, files to submit or None)."""
        try:
            submitted, _ = self.checks.submit(files)
        except SubmissionFailedChecks as exc:
            text = ("Not submitted: the checks of the submitted files failed. Fix the failures "
                    "below and submit again.\n" + json.dumps(exc.result))
            return (*self._account("draft", text), None)
        except (PermissionError, ValueError) as exc:
            nothing = self.checks.verified is None and not lift_misplaced_arguments(files)[0]
            text = self.NOTHING_VERIFIED if nothing else f"Submission rejected: {self._scope(exc)}"
            if self.budget and self.budget.rejected_streak >= 1:
                text += (" This is a repeated rejected submission: change the call, do not "
                         "resend it.")  # fmt: skip
            return (*self._account("rejected", text), None)
        return (*self._account("submitted", "Candidate submitted."), submitted)

    def answered(self, text):
        """A context request answered in-session (nothing a manager could add)."""
        return self._account("answer", text)

    def retrieval(self, text):
        return self._account("probe", text)
