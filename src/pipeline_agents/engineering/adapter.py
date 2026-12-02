"""Engineering tasks inside the existing authorities (ADR-044).

An engineering task is an ordinary task in the store: claimed with a fenced lease, checked
on its exact committed tree, reviewed in a fresh context, integrated by the one integrator.
Three things differ from a new-module task, and they are confined to this module:

- **Context.** No curated file package: the session reads the repository itself through
  graph-backed tools, so the context carries the request, the scope and the execution
  reference only (``engineering_context``). It is recorded as a package manifest like any
  other context, before any model call.
- **Session.** ``EngineerAdapter`` implements ``WorkerAdapter`` with the native tool loop
  (edit protocol, impact-selected tests) instead of whole-file submission.
- **Acceptance.** ``EngineeringGate`` has the sandbox's ``check`` interface but judges a
  change to an existing repository: the acceptance tests must pass, every test the task
  names must pass, and no test that passed on the base tree may fail (tests that already
  failed are not the candidate's fault and do not block it).

A task is an engineering task when its route's assignment carries an ``engineering``
record. ``TaskSpec`` and the store schema are unchanged.
"""

import hashlib
import json
import time
import uuid
from dataclasses import replace
from pathlib import Path

from ..context_pack import visible_checks
from ..contracts import Candidate, CheckResult, ChecksAmended, Context, Finding, Review
from ..durable import atomic_json
from ..repository import git
from .codegraph import GraphCache, is_test_path
from .disputes import (
    AMENDED_PREFIX,
    MAX_DISPUTES,
    Dispute,
    adjudicate,
    amendment_feedback,
    check_id_matches,
    disputable_tests,
    dispute_feedback,
    dispute_record,
    disputes_used,
    split_checks,
)
from .edits import unified_diff
from .failurepath import assess, decide, precheck, probes_missing
from .faultprobe import ProbeReport, probe_change
from .session import (
    FAILURE_REVIEWER_SYSTEM,
    EngineeringTask,
    EngineerSession,
    ReviewSession,
    fingerprint,
    review_workspace,
)
from .testrun import TestService, required_tests
from .toolloop import Limits
from .workspace import Layout, Workspace, in_scope, load_tree

KEY = "engineering"
MAX_CANDIDATE_BYTES = 4_000_000  # whole changed files; the diff itself is bounded per session

# D89: an implementer that has not changed anything by half its calls is told to start; from
# three quarters on it may only edit, test, inspect its diff, undo and submit (2026-11-13: the
# 27B implementer of tinydb-transactions read for 22 calls and 13 minutes without an edit).
EDIT_TOOLS = ("edit", "replace_symbol", "insert", "create_file", "rename_symbol", "move_symbol")
# rate floors (D110): uncontended medians measured from llama-server timings (Ornith 15-20
# tok/s on 2026-11-12/13; the 27B with its MTP draft about 17 alone, 10 with two streams)
BLOCKER_PREFIX = "Implementation blocked:"  # D159: an implementer's report_blocker


def _item_of(root: Path, task_id) -> tuple:
    """(item key, objective key) of a scheduler task of a run root; (None, None) unknown."""
    import apsw

    from ..storage import readonly

    try:  # D267: never python's sqlite3 inside a process that holds the store through apsw
        con = readonly(root / "runtime" / "state.db")
        row = con.execute("SELECT key FROM tasks WHERE id=?", (task_id,)).fetchone()
        con.close()
        if row is None:
            return None, None
        con = readonly(root / "objectives.db")
        obj = con.execute("SELECT objective FROM items WHERE key=?", (row[0],)).fetchone()
        con.close()
        return row[0], obj[0] if obj else None
    except apsw.Error:
        return None, None


def navigation_arm(session_name: str, budget):
    """D158 online A/B: ``budget`` for half of the sessions (by a hash of the session's
    folder name), else 0; 0 when the experiment is off."""
    if not budget:
        return 0
    return int(budget) if int(hashlib.sha256(session_name.encode()).hexdigest(), 16) % 2 else 0
WORKER_LIMITS = Limits(max_steps=40, max_seconds=1500, max_tokens=4096, call_timeout=600,
                       rate_floor=15.0,
                       context_tokens=22_000, final_tool="submit", commit_tools=EDIT_TOOLS,
                       commit_at=0.5, commit_offer=("run_tests", "diff", "undo",
                                                    "dispute_test", "report_blocker"))  # fmt: skip
MANAGER_LIMITS = Limits(max_steps=40, max_seconds=2400, max_tokens=6144, call_timeout=900,
                        rate_floor=10.0,
                        context_tokens=22_000, final_tool="submit", commit_tools=EDIT_TOOLS,
                        commit_at=0.5, commit_offer=("run_tests", "diff", "undo",
                                                    "dispute_test", "report_blocker"))  # fmt: skip
CONTINUATION_COMMIT_AT = 0.3  # D137
# D148 (2026-11-16): the D127 reading digest is not given to continuations. Measured on the
# recorded 27B implementation sessions: those whose context was compacted (old tool results
# elided, then re-read) submitted in 2 of 33 cases, those never compacted in 36 of 46; TinyDB
# task messages reached 36K characters, 9-11K of them this digest (D127 itself: no measured
# reduction in reading). The digest is still available (``session.previous_reading``).
CONTINUATION_READING_CHARS = 0
REVIEW_LIMITS = Limits(max_steps=14, max_seconds=1500, max_tokens=4096, call_timeout=900,
                       rate_floor=10.0,
                       context_tokens=22_000, final_tool="submit_review")  # fmt: skip


def engineering_record(assignment) -> dict | None:
    """The engineering record of a route's assignment (a dict or its JSON), or None."""
    if isinstance(assignment, str):
        try:
            assignment = json.loads(assignment or "{}")
        except ValueError:
            return None
    record = (assignment or {}).get(KEY)
    return record if isinstance(record, dict) else None


def engineering_context(repo: Path, task, spec, record, base, role, kind, feedback):
    """(Context, manifest, rendered) for an engineering task. Nothing from the repository
    is put in the prompt here: the session retrieves what it needs, within its budgets."""
    shown = ("protected", "targets", "failing_tests", "trace", "contract", "prerequisites",
             "provenance", "inherits", "requirements", "specifications", "planned_at",
             "plan", "plan_contracts", "binding_decisions", "earlier_reviews")
    briefing = {KEY: {k: record[k] for k in shown if k in record}}
    access = {"worker": "package", "manager": "manager", "reviewer": "reviewer"}[role]
    context = Context(
        task["id"], spec["objective"], tuple(spec["paths"]), base, {}, {},
        tuple(feedback), visible_checks(spec["checks"]), (), json.dumps(briefing), access,
        {"repo": str(repo), "commit": base, "profile": KEY})  # fmt: skip
    rendered = json.dumps({"objective": context.objective, "paths": context.paths,
                           "feedback": context.feedback, "briefing": briefing,
                           "acceptance_checks": context.acceptance_checks})  # fmt: skip
    manifest = {"package_id": uuid.uuid4().hex, "task_id": task["id"],
                "role": f"{KEY}-{role}", "kind": kind, "base_commit": base,
                "items": [{"path": p, "mode": "scope", "reason": "task scope"}
                          for p in spec["paths"]],
                "bytes": len(rendered.encode()),
                "estimated_tokens": -(-len(rendered.encode()) // 3),
                "sha256": hashlib.sha256(rendered.encode()).hexdigest()}  # fmt: skip
    return context, manifest, rendered


def handoff_diff(repo: Path, base: str, files: dict, limit=6000) -> str:
    """A previous attempt's changes as a diff against its base (for an escalation)."""
    before = {}
    for path in files:
        try:
            before[path] = git(repo, "show", f"{base}:{path}") + "\n"
        except RuntimeError:
            pass
    text = unified_diff(before, {p: t if t.endswith("\n") else t + "\n"
                                 for p, t in files.items()})  # fmt: skip
    return text if len(text) <= limit else text[:limit] + "\n...[diff truncated]..."


def inheritance_evidence(record: dict) -> str:
    """D144: what the review is told about work the platform applied before the implementer
    started (D97). 2026-11-16 (TinyDB replan 2): a review rejected inherited methods as
    outside the item although the platform had applied them whole. Scope stays enforced by
    files (the workspace refuses edits outside the item's scope); this only says where the
    content came from. Empty for items that inherit nothing."""
    inherits = [str(p.get("item", "")) for p in record.get("inherits") or () if p.get("item")]
    if not inherits:
        return ""
    return ("INHERITED WORK: this item replaced blocked item(s) " + ", ".join(inherits)
            + "; the platform applied their work to the item's workspace before the "
            "implementer started, so the change contains it. Judge that work like the rest of "
            "the change (a defect in it is a defect), but do not reject a part only because it "
            "came from the inherited work.")


def _ended(session: Path) -> bool:
    """True if the session's transcript closes with an ``end`` event."""
    try:
        lines = (session / "events.jsonl").read_text().splitlines()
        return bool(lines) and json.loads(lines[-1]).get("type") == "end"
    except (OSError, ValueError):
        return False


class EngineerAdapter:
    """``WorkerAdapter`` for engineering tasks. One instance serves one unit."""

    def __init__(self, evidence: Path, client, identity, tests: TestService | None,
                 layout: Layout | None = None, limits: Limits | None = None,
                 review_limits: Limits | None = None, graph_db: Path | None = None,
                 sensitive=(), adjudicator=None, navigation_ab=None, agent=None):  # fmt: skip
        self.evidence, self.client, self.identity = Path(evidence), client, identity
        self.agent = agent  # D216: the roster name (worker-3), for the channel
        # D158 online A/B (run config navigation_ab): half of the implementation sessions,
        # chosen by a hash of the session's folder (stable when it resumes), get
        # navigation_reasoning=navigation_ab; outcome.json records the arm
        self.navigation_ab = navigation_ab
        # path prefixes of safety machinery (D87): a change touching one gets a second,
        # failure-path review in a fresh context after the first approves
        self.sensitive = tuple(sensitive)
        self.tests, self.layout = tests, layout or Layout()
        self.limits = limits or WORKER_LIMITS
        self.review_limits = review_limits or REVIEW_LIMITS
        self.graph_db = graph_db
        # D94: a callable returning a 27B client for the adjudication of a test dispute, in a
        # fresh context (None: disputes are not offered)
        self.adjudicator = adjudicator
        self.evidence.mkdir(parents=True, exist_ok=True)
        self.last_retrievals, self.last_salvaged = [], False
        self.last_draft = self.last_session = self.last_review_outcome = None
        self._resubmit, self._reading = False, ""

    def _workspace(self, context, scope):
        e = context.execution
        if e.get("profile") != KEY or not e.get("repo"):
            raise ValueError("EngineerAdapter needs an engineering context")
        record = (json.loads(context.briefing or "{}").get(KEY)) or {}
        cache = GraphCache(self.graph_db)
        ws = Workspace.from_repo(Path(e["repo"]), e["commit"], scope=scope,
                                 protected=tuple(record.get("protected", ())),
                                 layout=self.layout, cache=cache)  # fmt: skip
        return ws, record, cache

    def _session_dir(self, context, kind, extra=""):
        """Stable for one attempt: the same task, base, role and feedback resume the same
        session after an interruption; a new charged attempt (new feedback) starts fresh."""
        key = hashlib.sha256(json.dumps([context.task_id, context.base_commit, kind,
                                         self.identity, list(context.feedback), extra]
                                        ).encode()).hexdigest()[:16]  # fmt: skip
        name, n = f"{kind}-{context.task_id[:8]}-{key}", 1
        # Resume only a session that was interrupted. One that ended (step or time limit,
        # stuck) is a finished attempt: its retry starts fresh (run eng-1112-a: the retry of
        # a review that had used its calls resumed the dead session and failed at once).
        while _ended(self.evidence / name):
            n += 1
            name = f"{kind}-{context.task_id[:8]}-{key}-{n}"
        self.last_session = name
        return self.evidence / name

    def _draft_score(self, context, files) -> dict | None:
        """D115: how many of the task's visible acceptance tests a draft passes (None without a
        sandbox or tests). A crashing run scores 0."""
        if self.tests is None or not context.acceptance_checks.strip():
            return None
        try:
            report = self.tests.run(context.base_commit, files, [],
                                    {"test_acceptance.py": context.acceptance_checks})
        except (RuntimeError, OSError, ValueError):
            return None
        return {"passed": report.counts["pass"] if report.reported else 0,
                "of": len(report.outcomes), "reported": report.reported}

    def _keep_best_draft(self, context, draft):
        """D115: the best-scoring draft of a task on its base is kept beside the latest."""
        score = draft.get("score")
        if not score:
            return
        path = self.evidence / f"best-draft-{context.task_id}.json"
        try:
            best = json.loads(path.read_text())
        except (OSError, ValueError):
            best = None
        if (best is None or best.get("base") != draft["base"]
                or score["passed"] > (best.get("score") or {}).get("passed", -1)):  # fmt: skip
            atomic_json(path, draft)

    def _continue_draft(self, context, ws, log):
        """D91: a fresh attempt after one that ended without submitting (time or step limits)
        starts from that attempt's draft, applied to its workspace, instead of from nothing
        (2026-11-13: a 27B session spent 40 minutes on tinydb-transactions and a retry would
        have started over). Only on the same base; a resumed session restores its own state.
        D120: a submitted candidate stays the draft (status ``submitted``); a retry after its
        rejection continues it with the findings. D127: the continuation also gets what the
        draft's session read outside its scope."""
        path = self.evidence / f"draft-{context.task_id}.json"
        self._resubmit, self._reading = False, ""
        if (log / "events.jsonl").exists() or not path.exists():
            return "", False
        try:
            draft = json.loads(path.read_text())
        except ValueError:
            return "", False
        if (draft.get("base") != context.base_commit or not draft.get("files")
                or draft.get("identity") != self.identity):  # fmt: skip
            # another implementer's draft (an escalation) is handed over as a diff, not applied
            return "", False
        note = ""
        try:  # D115: continue from the best draft when the latest one regressed
            best = json.loads((self.evidence / f"best-draft-{context.task_id}.json").read_text())
        except (OSError, ValueError):
            best = None
        latest_score = (draft.get("score") or {}).get("passed")
        if (best and best.get("base") == context.base_commit and best.get("files")
                and best.get("identity") == self.identity and latest_score is not None
                and (best.get("score") or {}).get("passed", -1) > latest_score):  # fmt: skip
            last = (f"passed {latest_score} of {draft['score']['of']} acceptance tests"
                    if draft["score"].get("reported", True) else
                    "did not run: its test run crashed or hung without reporting")
            note = (f"NOTE: your last attempt's draft {last}; an earlier attempt's passed "
                    f"{best['score']['passed']} of {best['score'].get('of', '?')}. You "
                    "continue from that better draft.\n")
            draft = best
        # D120: a submitted change that was rejected is continued with its findings
        self._resubmit = draft.get("status") == "submitted"
        # D127: what the session that made this draft read, so it need not be read again.
        # D148: off by default (CONTINUATION_READING_CHARS = 0): no measured reduction in
        # reading, and its 9-11K characters crowd the 22K-token context
        from .session import previous_reading

        self._reading = previous_reading(self.evidence / str(draft.get("session") or ""),
                                         ws, tuple(ws.scope or ()),
                                         budget=CONTINUATION_READING_CHARS) if (
            draft.get("session") and CONTINUATION_READING_CHARS > 0) else ""  # fmt: skip
        for p, text in draft["files"].items():
            if isinstance(text, str) and in_scope(p, ws.scope):
                ws.files[p] = text
        ws._graph = None
        diff = ws.diff()
        shown = diff if len(diff) <= 6000 else diff[:6000] + "\n...[diff truncated]..."
        return note + shown, True

    def _disputable(self, context, record):
        """D94: the planned tests this attempt may dispute: only for a planned item, with an
        adjudicator available, within MAX_DISPUTES per task."""
        if self.adjudicator is None or record.get("provenance") != "planned":
            return ()
        if disputes_used(context.feedback) >= MAX_DISPUTES:
            return ()
        return disputable_tests(context.acceptance_checks)

    AUTO_PER_ATTEMPT, AUTO_PER_TASK = 4, 8

    def _persistent_failures(self, context, disputable):
        """D100: disputable planned tests that failed in the last test run of each of the
        last two implement sessions of this task that ended without a submission, on this
        base: [(test, outcome, output)] in the order of the planned tests."""
        sessions = []
        for d in self.evidence.glob(f"implement-{context.task_id[:8]}-*"):
            try:
                result = json.loads((d / "result.json").read_text())
                base = json.loads((d / "checkpoint.json").read_text())["workspace"]["base_commit"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            runs = sorted((d / "evaluations").glob("*.json"))
            if result.get("status") != "submitted" and base == context.base_commit and runs:
                sessions.append(((d / "events.jsonl").stat().st_mtime, runs[-1]))
        if len(sessions) < 2:
            return []
        failing = []
        for _, run in sorted(sessions)[-2:]:
            record = json.loads(run.read_text())
            acceptance = record.get("acceptance") or {}
            failing.append({name: o for name in disputable for t, o in acceptance.items()
                            if check_id_matches(t, name) and o != "pass"})  # fmt: skip
            output = ((record.get("report") or {}).get("output") or "")
        out = []
        for name in disputable:
            if name in failing[0] and name in failing[1]:
                short = name.split(".")[-1]
                at = output.find(short)
                excerpt = output[max(0, at - 200):at + 2500] if at >= 0 else output[-2500:]
                out.append((name, failing[1][name], excerpt))
        return out

    def _platform_disputes(self, context, ws, record):
        """D100: implementers rarely dispute (2026-11-14: three 27B sessions of
        atomic-transactions had dispute_test and never used it, while two planned tests were
        unsatisfiable by any implementation). Before a new session, planned tests that failed
        at the end of the last two sessions are adjudicated on the platform's initiative, each
        test once per task; amendments (validated as in D94) are applied together
        (ChecksAmended); upheld tests come back as notes for the implementer."""
        disputable = self._disputable(context, record)
        if not disputable:
            return []
        path = self.evidence / f"auto-disputes-{context.task_id}.json"
        try:
            done = json.loads(path.read_text())
        except (OSError, ValueError):
            done = {}
        checks, records, notes = context.acceptance_checks, [], []
        # D130: an amendment refused by the validator (deterministic) is checked again with
        # the current validator from its recorded replacement, without a model (2026-11-15:
        # two correct amendments of tx-core were refused by the D129 defect, one of them for a
        # self-contradictory test no implementation can pass)
        refused = {t for t, v in done.items() if v == "amend_refused"}
        for folder in self.evidence.glob(f"adjudicate-implement-{context.task_id[:8]}*"):
            try:  # D141: an implementer's dispute refused by the validator, too
                rec = json.loads((folder / "adjudication.json").read_text())
            except (OSError, ValueError):
                continue
            test = (rec.get("dispute") or {}).get("test")
            if rec.get("verdict") == "amend_refused" and test and done.get(test) is None:
                refused.add(test)
        for test in sorted(refused):
            if test in disputable:
                revalidated = self._revalidate(context, ws, checks, test)
                if revalidated is not None:
                    dispute, result = revalidated
                    records.append(dispute_record(dispute, result, checks))
                    checks = result.checks
                    done[test] = "amend_revalidated"
                    atomic_json(path, done)
        todo = [f for f in self._persistent_failures(context, disputable) if f[0] not in done]
        todo = todo[:max(0, min(self.AUTO_PER_ATTEMPT, self.AUTO_PER_TASK - len(done)))]
        if not todo and not records:
            return []
        for test, outcome, output in todo:
            dispute = Dispute(test, "Raised by the platform, not by the implementer: this planned "
                              "test failed in the last test run of each of the last two "
                              "implementation sessions of this task, which ended without a "
                              "submission. Decide whether the test is a correct, satisfiable "
                              "specification of the task.",
                              self._transparent(context, ws, record, checks, test),
                              outcome, output)  # fmt: skip
            log = self.evidence / f"adjudicate-{context.task_id[:8]}-auto-{len(done) + 1:02d}"
            result = adjudicate(ws, self.adjudicator(), log, context.objective, checks, dispute,
                                ws.diff(), self.tests, context.base_commit,
                                feature_base=record.get("planned_at"))  # fmt: skip
            done[test] = result.verdict
            atomic_json(path, done)
            if result.verdict == "amend" and result.checks:
                records.append(dispute_record(dispute, result, checks))
                checks = result.checks
            else:
                notes.append(dispute_feedback(dispute, result).replace(
                    "not accepted", "checked by the platform", 1))
        if records:
            names = ", ".join(r["test"] for r in records)
            feedback = (f"{AMENDED_PREFIX}: {names} amended by an independent adjudicator after "
                        "failing at the end of two sessions.\n" + "\n".join(
                            f"{r['test']} now reads:\n{r['replacement'][:1500]}" for r in records))
            raise ChecksAmended(checks, {"test": names, "platform": True, "amendments": records},
                                feedback + ("\n" + "\n".join(notes) if notes else ""))
        return notes

    def _transparent(self, context, ws, record, checks, test) -> str:
        """D138: what the existing code does after the test's block without the feature, as
        evidence for the adjudicator ("" when it does not apply or cannot run)."""
        from .premises import transparent_evidence

        if self.tests is None:
            return ""
        item = {"provides": list(record.get("contract") or ()), "scope": list(context.paths)}
        try:
            return transparent_evidence(self.tests, context.base_commit,
                                        split_checks(checks)[0], test, item, ws.base)
        except (RuntimeError, OSError, ValueError, SyntaxError, StopIteration):
            return ""

    def _revalidate(self, context, ws, checks, test):
        """D130: (dispute, Adjudication) when the recorded replacement of a refused automatic
        amendment of ``test`` passes the current validation on ``checks``; else None."""
        from .disputes import Adjudication, replace_test, validate_amendment

        folders = sorted(self.evidence.glob(f"adjudicate-{context.task_id[:8]}-auto-*")) + sorted(
            self.evidence.glob(f"adjudicate-implement-{context.task_id[:8]}*"))
        for folder in folders:
            try:
                recorded = json.loads((folder / "adjudication.json").read_text())
            except (OSError, ValueError):
                continue
            d = recorded.get("dispute") or {}
            if d.get("test") != test or not recorded.get("replacement"):
                continue
            target = recorded.get("target") or test  # D156: maybe a helper the test uses
            try:
                amended = replace_test(checks, target, recorded["replacement"])
            except ValueError:
                return None
            if validate_amendment(checks, amended, target) or self.tests is None:
                return None
            from .disputes import (
                amendment_outcomes,
                base_passes,
                compile_repair,
                still_fails_on_base,
            )

            record = (json.loads(context.briefing or "{}").get(KEY)) or {} if (
                getattr(context, "briefing", None)) else {}
            base, change = amendment_outcomes(self.tests, context.base_commit, ws.changed(),
                                              amended, test, target, record.get("planned_at"))
            guard = False
            if base_passes(base) and compile_repair(checks, amended) and (
                    still_fails_on_base(self.tests, context.base_commit, amended)):  # fmt: skip
                guard = True  # D160: a repair of checks that never compiled
            elif base_passes(base) or base == "missing":
                return None
            result = Adjudication("amend", recorded.get("rationale", ""), recorded["replacement"],
                                  checks=amended, base_outcome=base, change_outcome=change,
                                  session=folder.name, target=target,
                                  guard=guard)  # fmt: skip
            dispute = Dispute(test, d.get("reason", ""), d.get("evidence", ""),
                              d.get("outcome", ""), d.get("output", ""))  # fmt: skip
            return dispute, result
        return None

    def _pending_dispute(self, context):
        path = self.evidence / f"dispute-{context.task_id}.json"
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        if data.get("base") != context.base_commit or data.get("identity") != self.identity:
            return None
        return data

    def _settle_dispute(self, context, ws, pending):
        """Adjudicate a filed dispute (resumable: an interrupted adjudication continues from
        its transcript). Amended: ChecksAmended (uncharged; the store records it). Otherwise
        the test stands and the attempt fails with the adjudicator's reasoning as feedback;
        the change is kept as the draft either way."""
        dispute = Dispute(**pending["dispute"])
        record = (json.loads(context.briefing or "{}").get(KEY)) or {}
        platform = self._transparent(context, ws, record, context.acceptance_checks,
                                     dispute.test)  # D138
        if platform:
            dispute.evidence = (dispute.evidence + "\n\n" + platform).strip()
        log = self.evidence / f"adjudicate-{pending['session']}"
        result = adjudicate(ws, self.adjudicator(), log, context.objective,
                            context.acceptance_checks, dispute, ws.diff(), self.tests,
                            context.base_commit,
                            feature_base=record.get("planned_at"))  # fmt: skip
        (self.evidence / f"dispute-{context.task_id}.json").unlink(missing_ok=True)
        if result.verdict == "amend" and result.checks:
            raise ChecksAmended(result.checks,
                                dispute_record(dispute, result, context.acceptance_checks),
                                amendment_feedback(dispute, result))  # fmt: skip
        self.last_draft = ws.changed() or None
        raise RuntimeError(dispute_feedback(dispute, result))

    def _inherit(self, context, ws, record):
        """D97: the first attempt of an item that replaced blocked items starts from their
        work. A file in this item's scope that main has not changed since the predecessor's
        base is applied to the workspace; one main changed since (for example by a
        prerequisite of this item) is only shown, as a diff. Returns (text, applied?)."""
        inherits = record.get("inherits") or []
        if not inherits or context.feedback:
            return "", False
        repo = Path(context.execution["repo"])

        def blob(commit, path):
            try:
                return git(repo, "rev-parse", f"{commit}:{path}")
            except RuntimeError:
                return None

        applied, shown, reasons = [], {}, []
        for pred in inherits:
            files = {}
            if pred.get("candidate"):
                for path in pred.get("paths", ()):
                    try:
                        files[path] = git(repo, "show", f"{pred['candidate']}:{path}") + "\n"
                    except RuntimeError:
                        continue  # deleted by the predecessor: left to this item's own work
            elif pred.get("draft"):
                try:
                    files = json.loads((self.evidence / pred["draft"]).read_text())["files"]
                except (OSError, ValueError, KeyError):
                    continue
            used = False
            for path, text in files.items():
                if not isinstance(text, str) or not in_scope(path, ws.scope):
                    continue
                used = True
                same = pred.get("base") and blob(context.base_commit, path) == blob(
                    pred["base"], path)  # fmt: skip
                if same and path not in applied:
                    ws.files[path] = text
                    applied.append(path)
                else:
                    shown[path] = text
            if used:
                reasons.append(f"item {pred['item']}: {pred.get('reason', '')[:3000]}")
        if not reasons:
            return "", False
        ws._graph = None
        parts = ["WHY THE EARLIER ITEM(S) WERE BLOCKED:\n" + "\n".join(reasons)]
        if applied:
            diff = ws.diff()
            parts.append("ALREADY APPLIED to your workspace (their version of "
                         f"{', '.join(applied)}):\n"
                         + (diff if len(diff) <= 6000 else diff[:6000] + "\n...[truncated]..."))
            # 2026-11-16 (TinyDB replan 3): the inherited work already passed every planned
            # test of the item (the plan review said so); the implementer was not told and
            # read for its first calls. Continuations are told their draft's score (D115).
            score = self._draft_score(context, dict(ws.changed()))
            if score and score.get("reported") and score.get("of"):
                parts.append(f"ON THE APPLIED WORK {score['passed']} of {score['of']} of this "
                             "task's acceptance tests pass now (run_tests shows which)."
                             + (" Check the work against the task and submit unless you "
                                "find a defect." if score["passed"] == score["of"] else ""))
        if shown:
            parts.append("NOT applied (main changed these files since; take what is correct):\n"
                         + handoff_diff(repo, context.base_commit, shown))
        return "\n\n".join(parts), bool(applied)

    def _asker(self, context):
        """2026-11-19: the implementer's ask_manager: a fresh-context 27B (the adjudicator's
        client: always a 27B, never the implementer's own session) answers or escalates; the
        question and its outcome are messages of the strategy store."""
        if self.adjudicator is None or not context.execution.get("repo"):
            return None
        root = Path(context.execution["repo"]).parent

        def ask(question, excerpt, task_text):
            from ..strategy import messages
            from ..strategy.store import StrategyStore

            item, objective = _item_of(root, context.task_id)
            store = StrategyStore()
            try:
                return messages.clarify(store, self.adjudicator(), root=root.name,
                                        objective=objective, item=item,
                                        commit=context.base_commit,
                                        agent=self.agent or self.identity,
                                        task_text=task_text, question=question,
                                        excerpt=excerpt,
                                        plan=messages.plan_context(root, objective, item)
                                        )["text"]  # fmt: skip
            finally:
                store.close()

        return ask

    def _channel(self, context, task):
        """D216: the agents' channel and the dispute resolver of a planned implementation
        session (None, None for generated repairs, reviews and tests without a run root)."""
        if self.adjudicator is None or not context.execution.get("repo") or not task.planned:
            return None, None
        root = Path(context.execution["repo"]).parent
        item, objective = _item_of(root, context.task_id)
        if objective is None:
            return None, None
        from ..strategy.channel import Channel
        from ..strategy.store import STRATEGY_DB

        agent = self.agent or str(self.identity).split("/")[-1]
        channel = Channel(STRATEGY_DB, agent, root.name, objective, str(item or context.task_id),
                          files=list(task.scope))  # fmt: skip

        def remember(finding, refs, mid):
            from ..memory.hooks import remember_finding

            remember_finding(root, agent, context.base_commit, finding, refs, mid)

        channel.remember = remember

        def resolve(dispute):
            from ..strategy import messages
            from ..strategy.store import StrategyStore

            store = StrategyStore()
            try:
                return messages.adjudicate_dispute(store, self.adjudicator(), dispute,
                                                   task_text=task.issue)  # fmt: skip
            finally:
                store.close()

        return channel, resolve

    def implement(self, context: Context) -> Candidate:
        self.last_salvaged, self.last_draft = False, None
        ws, record, cache = self._workspace(context, tuple(context.paths))
        try:
            pending = self._pending_dispute(context)
            if pending is not None:  # an adjudication was interrupted: finish it first
                ws.files.update({p: t for p, t in pending["files"].items()
                                 if in_scope(p, ws.scope)})  # fmt: skip
                ws._graph = None
                return self._settle_dispute(context, ws, pending)
            log = self._session_dir(context, "implement")
            handoff, continued = self._continue_draft(context, ws, log)
            inherited = ""
            if not continued and not (log / "events.jsonl").exists():
                inherited, applied = self._inherit(context, ws, record)
                if inherited:
                    handoff, continued = inherited, applied
            notes = []
            if not (log / "events.jsonl").exists() and self.adjudicator is not None:
                notes = self._platform_disputes(context, ws, record)
            task = EngineeringTask(
                issue=context.objective, scope=tuple(context.paths),
                protected=tuple(record.get("protected", ())),
                acceptance=context.acceptance_checks,
                feedback=tuple(context.feedback) + tuple(notes),
                targets=tuple(record.get("targets", ())),
                failing_tests=tuple(record.get("failing_tests", ())),
                trace=record.get("trace", ""),
                contract=tuple(record.get("contract", ())),
                prerequisites=record.get("prerequisites", ""),
                specifications=tuple(record.get("specifications") or ()),
                binding=tuple(record.get("binding_decisions") or ()),
                handoff=handoff, continued=continued, inherited=bool(inherited),
                resubmit=bool(continued and not inherited and self._resubmit),
                reading=self._reading if continued and not inherited else "",
                disputable=self._disputable(context, record),
                planned=record.get("provenance") == "planned")  # fmt: skip
            limits = self.limits
            if continued and limits.commit_at:
                # D137: a continuation starts with its draft applied, the orientation digest
                # and what the previous attempt read (D114, D127); live it still read for 12-21
                # calls before its first edit. Its commit phase starts earlier.
                limits = replace(limits, commit_at=min(limits.commit_at, CONTINUATION_COMMIT_AT))
            arm = navigation_arm(log.name, self.navigation_ab)
            if arm:
                limits = replace(limits, navigation_reasoning=arm)
            if task.planned and record.get("requirements"):
                from .planner import goal_wide_requirements, item_requirements

                # D270: the operator's requirements naming this item's symbols (A62); D273: the
                # ones naming no item's symbols, for every implementer of the plan
                own = item_requirements(record["requirements"], task.contract, task.issue)
                wide = goal_wide_requirements(record["requirements"],
                                              record.get("plan_contracts") or (), task.issue)
                for block in (own, wide):
                    if block:
                        task = replace(task, issue=task.issue.rstrip() + "\n\n" + block)
            channel, resolver = self._channel(context, task)
            if channel is not None:  # D217: shared memory for a planned implementation
                from dataclasses import replace as _replace

                from ..memory.hooks import block_for

                notes = block_for(Path(context.execution["repo"]).parent, channel.agent,
                                  context.base_commit, task.issue[:1500], context.task_id)
                if notes:
                    task = _replace(task, issue=task.issue.rstrip() + "\n\n" + notes)
                channel.commit = context.base_commit
            session = EngineerSession(ws, self.client, log, task, self.tests, limits,
                                      commit=context.base_commit,
                                      ask=self._asker(context), channel=channel,
                                      resolver=resolver)  # fmt: skip
            started = time.monotonic()
            try:
                result = session.run()
            finally:
                if channel is not None:
                    channel.leave()
                    channel.close()
            atomic_json(log / "outcome.json", {
                "identity": self.identity, "inference": "actual_local",
                "framework": "native-toolloop", "status": result.status,
                **({"navigation_ab": arm} if self.navigation_ab else {}),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "resumed": bool(getattr(session, "resumed", False)), **result.outcome})
            discovery = result.discovery or "(the session inspected no source)"
            draft_path = self.evidence / f"draft-{context.task_id}.json"
            if result.status == "submitted":
                # D120 (2026-11-15): the submitted change stays the task's draft. If the gate
                # or the review rejects it, the next attempt continues from it with the
                # findings instead of starting over from the base (tinydb: the reviewed
                # candidate passed 11 of 11 operator tests, was rejected for one failure
                # path, and the attempts after it started from nothing and never submitted
                # again). It is scored like any draft, so D115 keeps the best of both.
                draft = {"base": context.base_commit, "files": result.files,
                         "status": "submitted", "session": log.name,
                         "identity": self.identity,
                         "score": self._draft_score(context, result.files)}  # fmt: skip
                atomic_json(draft_path, draft)
                self._keep_best_draft(context, draft)
                return Candidate(result.files, discovery, result.summary or "(no summary)")
            score = None
            if result.files:  # D91: the next fresh attempt continues from this draft
                draft = {"base": context.base_commit, "files": result.files,
                         "status": result.status, "session": log.name,
                         "identity": self.identity,
                         "score": self._draft_score(context, result.files)}  # fmt: skip
                atomic_json(draft_path, draft)
                self._keep_best_draft(context, draft)
                score = draft["score"]
            if result.status == "disputed" and result.dispute:
                pending = {"base": context.base_commit, "identity": self.identity,
                           "session": log.name, "dispute": result.dispute,
                           "files": result.files}  # fmt: skip
                atomic_json(self.evidence / f"dispute-{context.task_id}.json", pending)
                return self._settle_dispute(context, ws, pending)
            if result.status == "blocker" and result.blocker:
                # D159: the implementer established that the task cannot be done as specified;
                # the finding is the attempt's feedback (the objective records it, D133)
                self.last_draft = result.files or None
                b = result.blocker
                raise RuntimeError(f"{BLOCKER_PREFIX} {b['reason']} Evidence: "
                                   f"{b['evidence']}"[:3000] + f" (session {log})")
            verified = session.state.get("verified")
            if result.files and verified and verified == fingerprint(result.files) and (
                    not ws.diagnostics()):  # fmt: skip
                # The last test run passed on exactly these files and the session ended
                # before submit (step or time limit): hand it in, labelled. The independent
                # checks and review that follow are unchanged.
                self.last_salvaged = True
                # D120: a salvaged candidate is submitted work too; if it is rejected, the next
                # attempt is told so (live: told "ended before submitting" after a review)
                if draft_path.exists():
                    salvaged = json.loads(draft_path.read_text())
                    salvaged["status"] = "submitted"
                    atomic_json(draft_path, salvaged)
                return Candidate(result.files, discovery,
                                 "Salvaged: the session's last test run passed on this "
                                 "change but it ended before submit.")  # fmt: skip
            self.last_draft = result.files or None
            detail = result.outcome.get("detail", "")
            # D122: the draft's D115 score, for the scheduler's progress rule
            scored = (f"; draft tests: {score['passed']} of {score['of']} pass"
                      if score and score.get("reported") and score.get("of") else "")
            raise RuntimeError(
                f"Engineering session ended without a submission [{result.status}"
                f"{': ' + detail if detail else ''}] after {result.outcome.get('steps', 0)} "
                f"tool calls; changed files: {sorted(result.files) or 'none'}; last test "
                f"run: {session.state.get('last_tests') or 'none'}{scored}; draft "
                f"{fingerprint(result.files)[:12] if result.files else 'none'}. (session {log})")
        finally:
            cache.close()

    def review(self, context: Context, candidate: Candidate) -> Review:
        """The independent review (ADR-044) with the failure-path decision of D106: probe
        findings the platform classified as defects reject the candidate before any model
        session; the model judges the rest; only an established outcome decides (a review
        that timed out or lacks its evidence raises, and the coordinator retries it)."""
        e = context.execution
        repo = Path(e["repo"])
        record = (json.loads(context.briefing or "{}").get(KEY)) or {}
        cache = GraphCache(self.graph_db)
        result, kind = None, "review"
        try:
            base = load_tree(repo, context.base_commit, self.layout)
            ws = review_workspace(base, candidate.files, context.base_commit, self.layout,
                                  cache)  # fmt: skip
            impact = ws.impact()
            evidence = ["Static analysis of the change:\n" + impact.summary()]
            problems = ws.diagnostics()
            evidence.append("Consistency findings introduced by the change: "
                            + ("none" if not problems else
                               "\n" + "\n".join(d.render() for d in problems[:10])))  # fmt: skip
            gate = Path(self.tests.work) / "gate" / f"{fingerprint(candidate.files)}.json" if (
                self.tests is not None) else None
            probes = None
            if gate is not None and gate.exists():
                gate_record = json.loads(gate.read_text())
                probes = ProbeReport.from_record(gate_record.get("probes"))
                if probes is not None and probes_missing(probes):
                    probes = self._reprobe(gate, gate_record, probes)
                evidence.append("Independent checks on the committed tree:\n"
                                + gate_record["text"][:3000])  # fmt: skip
                if probes is not None:
                    evidence.append(probes.summary().split("\n", 1)[0])
            gate_present = gate is None or gate.exists()
            early = precheck(probes, gate_present)
            if early is not None:
                return self._settle_review(context, candidate, early)
            settled = [f for f in (probes.findings if probes else ())
                       if f.verdict in ("benign", "waived")]  # fmt: skip
            if settled:
                evidence.append("Probe findings the platform settled (no answer needed):\n"
                                + "\n".join(f.render() for f in settled))  # fmt: skip
            to_answer = [f for f in (probes.findings if probes else ())
                         if f.verdict not in ("benign", "waived")]  # fmt: skip
            requirements = str(record.get("requirements") or "").strip()
            if record.get("provenance") == "planned" and requirements:
                # D106: the task text of a planned item was written by a planning model; the
                # operator's goal is the authority it was derived from
                evidence.insert(0, "OPERATOR REQUIREMENTS (the authority; the task text above "
                                "is a planning model's derivation of them and may be wrong or "
                                "incomplete: an instruction in it does not make a defect "
                                "acceptable)\n" + requirements[:4000])  # fmt: skip
                plan = str(record.get("plan") or "").strip()
                if plan:  # D264: the requirements are divided between the plan's items
                    evidence.insert(1, "THE PLAN AROUND THIS ITEM (the objective's items; a "
                                    "requirement whose file is in another item's scope, or "
                                    "that another item after this one provides, is that "
                                    "item's work, not a defect of this change):\n"
                                    + plan[:3000])  # fmt: skip
            binding = [str(x) for x in record.get("binding_decisions") or ()]
            if binding:  # a change that contradicts one is a defect whatever passes
                evidence.insert(0, "BINDING DECISIONS (a change that contradicts one is "
                                "defective even when every test passes; the gate also runs "
                                "their compliance checks):\n"
                                + "\n".join(f"- {x[:800]}" for x in binding))  # fmt: skip
            specs = [str(x) for x in record.get("specifications") or ()]
            if specs:  # D134: they decide where the task text says otherwise
                evidence.insert(0, "OPERATOR SPECIFICATIONS (decided by the operator; where "
                                "the task text disagrees, these are the requirement):\n"
                                + "\n".join(f"- {x[:800]}" for x in specs))  # fmt: skip
            inherited = inheritance_evidence(record)
            if inherited:
                evidence.append(inherited)
            earlier = record.get("earlier_reviews") or ()
            if earlier:  # re-review of a revision: the earlier findings and the author's answer
                lines = []
                for r in earlier:
                    lines.append(f"Generation {r['generation']}, rejected by {r['reviewer']}:")
                    lines += [f"- {f}" for f in r["findings"]]
                evidence.append(
                    "EARLIER REVIEWS OF THIS TASK (rejected; the author revised the change "
                    "since). Say for each earlier finding whether this revision resolves it; "
                    "do not repeat a resolved finding; a new finding needs its own evidence:\n"
                    + "\n".join(lines)[:3000]
                    + "\nTHE AUTHOR'S ACCOUNT OF THIS REVISION:\n"
                    + (candidate.summary or "(none given)")[:1500])  # fmt: skip
            amended = [f for f in context.feedback if str(f).startswith(AMENDED_PREFIX)]
            if amended:  # D94: the reviewer judges the change against the amended tests
                evidence.append("Planned tests were amended during this task after the "
                                "implementer disputed them (decided by an independent "
                                "adjudicator; each amendment still fails on the base tree). "
                                "Judge whether the amendment kept the task's requirement:\n"
                                + "\n".join(a[:1500] for a in amended[-2:]))  # fmt: skip
            touched = sorted(p for p in candidate.files
                             if any(p.startswith(s) for s in self.sensitive))  # fmt: skip
            passes = [("review", None)]
            if touched:
                passes.append(("failure-review", FAILURE_REVIEWER_SYSTEM))
            for kind, system in passes:
                log = self._session_dir(context, kind, fingerprint(candidate.files))
                text = "\n\n".join(evidence)
                if system is not None:
                    text += ("\n\nSafety machinery touched by this change: "
                             + ", ".join(touched))  # fmt: skip
                session = ReviewSession(ws, self.client, log, context.objective, text,
                                        self.tests, self.review_limits,
                                        commit=context.base_commit,
                                        acceptance=context.acceptance_checks,
                                        probes=to_answer, system=system)  # fmt: skip
                started = time.monotonic()
                result = session.run()
                atomic_json(log / "outcome.json", {
                    "identity": self.identity, "inference": "actual_local",
                    "framework": "native-toolloop", "status": result.status, "pass": kind,
                    "elapsed_seconds": round(time.monotonic() - started, 2), **result.outcome})
                tests_ok = [json.loads(p.read_text()).get("ok")
                            for p in sorted(log.glob("review-test-*.json"))]  # fmt: skip
                outcome = decide(probes, result.status, result.review, tests_ok)
                atomic_json(log / "review-outcome.json", {"pass": kind, **outcome.as_record()})
                if outcome.approved is not True:
                    break  # a rejection decides; the failure pass runs only after approval
        finally:
            cache.close()
        return self._settle_review(context, candidate, outcome, kind)

    def _reprobe(self, gate: Path, gate_record: dict, probes):
        """Probes that did not run because of an infrastructure failure are run once more
        (deterministic, no model); the gate record is updated with the result."""
        if not hasattr(self.tests, "probe") or not gate_record.get("base"):
            return probes
        try:
            report = EngineeringGate(self.tests, self.graph_db, self.layout).run_probes(
                gate_record["base"], gate_record["commit"], gate_record.get("checks", ""))
        except (RuntimeError, OSError, ValueError, SyntaxError) as exc:
            probes.note = f"{probes.note}; retry: {type(exc).__name__}: {str(exc)[:160]}"
            return probes
        if report.ran:
            gate_record["probes"] = report.as_record()
            atomic_json(gate, gate_record)
            return report
        return probes

    def _settle_review(self, context, candidate, outcome, kind="review") -> Review:
        """A Review from an established outcome, or an exception for no decision (timed
        out, insufficient evidence: the coordinator retries, bounded, then rejects)."""
        record = {"task": context.task_id, "candidate": fingerprint(candidate.files),
                  "pass": kind, **outcome.as_record()}  # fmt: skip
        atomic_json(self.evidence / f"review-outcome-{context.task_id[:8]}-"
                    f"{fingerprint(candidate.files)[:12]}.json", record)  # fmt: skip
        self.last_review_outcome = outcome
        if outcome.approved is None:
            raise RuntimeError(f"Review {outcome.status}: {'; '.join(outcome.basis)}")
        findings = tuple(Finding(**f) for f in outcome.findings)
        return Review(outcome.approved, () if outcome.approved else findings, outcome.status)


class EngineeringGate:
    """The coordinator's independent check for an engineering candidate, with the sandbox's
    ``check(workspace, checks_dir)`` interface. ``workspace`` is the candidate's committed
    worktree; its parent commit is the base whose test results are the baseline."""

    def __init__(self, tests: TestService, graph_db: Path | None = None,
                 layout: Layout | None = None, probes: bool = True, waivers=(),
                 goal_checks=None, binding=None):  # fmt: skip
        self.tests, self.graph_db, self.layout = tests, graph_db, layout or Layout()
        # binding(checks_dir, changed) -> (active decisions, recorder(violations, commit)):
        # the binding decisions in the task's scope (binding.gate_violations)
        self.binding = binding
        self.probes = probes
        # D136: goal_checks(checks_dir) -> the operator's acceptance tests of the objective
        # the task belongs to (hidden ones included), or None
        self.goal_checks = goal_checks
        # D106: functions whose half-states the operator accepts (run config, never a model)
        self.waivers = tuple(waivers)

    def run_probes(self, base: str, commit: str, checks_text: str):
        """Fault probes of the changed functions (ADR-046 D84): evidence for the review,
        recorded with the gate's verdict; they never decide it."""
        repo = self.tests.repo
        base_files = load_tree(repo, base, self.layout)
        new_files = load_tree(repo, commit, self.layout)
        cache = GraphCache(self.graph_db)
        try:
            roots = self.layout.source_roots
            g0, g1 = cache.graph(base_files, roots), cache.graph(new_files, roots)
        finally:
            cache.close()
        # A finding the base tree already has is not the change's (as for consistency
        # findings, ADR-044): probe_change subtracts the same probes on the base.
        report = probe_change(self.tests, base, base_files, new_files, g0, g1,
                              {"test_acceptance.py": checks_text}, commit=commit,
                              is_test=is_test_path)  # fmt: skip
        # D106: can each faulted call raise in real use? (decides defect/benign/open)
        assess(report.findings, new_files, self.waivers,
               probed=None if report.truncated else report.targets)  # D132
        return report

    def goal_regressions(self, base: str, commit: str, goal: str) -> list:
        """D136: the objective's operator tests (hidden ones included) that pass on ``base``
        and fail on ``commit``, confirmed by a second run of the candidate (a flaky test is
        not a regression). Live 2026-11-15: an approved plan prescribed reusing document ids
        after a commit; only the final verification, after every item, found that the work
        broke four operator tests."""
        checks = {"test_goal.py": goal}
        before = self.tests.run(base, None, [], checks)
        after = self.tests.run(commit, None, [], checks)
        if not (before.reported and after.reported):
            return []
        broken = [t for t, o in before.outcomes.items()
                  if o == "pass" and after.outcomes.get(t) in ("fail", "error")]  # fmt: skip
        if not broken:
            return []
        again = self.tests.run(commit, None, [], checks)
        return sorted(t.split("::")[-1] for t in broken
                      if again.outcomes.get(t) in ("fail", "error"))  # fmt: skip

    def check(self, workspace: Path, checks_dir: Path) -> CheckResult:
        started = time.monotonic()
        commit = git(workspace, "rev-parse", "HEAD")
        base = git(workspace, "rev-parse", "HEAD^")
        checks_text = (Path(checks_dir) / "test_acceptance.py").read_text()
        try:
            evaluation = self.tests.evaluate(commit, None, None,
                                             {"test_acceptance.py": checks_text}, base=base)
        except RuntimeError as exc:  # the baseline could not be established
            return CheckResult(False, f"Engineering gate could not run: {exc}",
                               time.monotonic() - started, {"engineering": True})  # fmt: skip
        text = evaluation.render(6000)
        changed = [p for p in git(workspace, "diff", "--name-only", "HEAD^", "HEAD"
                                  ).splitlines() if p]  # fmt: skip
        files = {}
        for path in changed:
            target = Path(workspace) / path
            if target.is_file():
                files[path] = target.read_text(errors="replace")
        counts = evaluation.report.counts
        record = {"passed": evaluation.passed, "text": text, "commit": commit, "base": base,
                  "checks": checks_text, "required": required_tests(checks_text),
                  "missing": evaluation.required_missing, **evaluation.as_record()}  # fmt: skip
        passed = evaluation.passed
        goal = self.goal_checks(Path(checks_dir)) if (passed and self.goal_checks) else None
        if goal:
            broken = self.goal_regressions(base, commit, goal)
            if broken:
                visible = [t for t in broken if t in _test_names(visible_checks(goal))]
                hidden = len(broken) - len(visible)
                passed = False
                text += ("\nOPERATOR ACCEPTANCE REGRESSION (D136): the change breaks "
                         f"{len(broken)} of the objective's operator tests that pass on the "
                         "base: " + (", ".join(visible) if visible else "")
                         + (f"{'; and ' if visible else ''}{hidden} hidden test(s) the platform "
                            "does not show" if hidden else "")
                         + ". Keep the behaviour those tests check as it is on the base.")
                record.update(passed=False, goal_regressions=len(broken),
                              goal_regressions_visible=visible)  # fmt: skip
        if passed and self.binding is not None:
            from .binding import gate_violations, render_violations

            decisions, recorder = self.binding(Path(checks_dir), changed)
            if decisions:
                violations = gate_violations(self.tests, base, commit, decisions, changed)
                if recorder is not None:
                    recorder(decisions, violations, commit)
                if violations:
                    passed = False
                    text += "\n" + render_violations(violations)
                    record.update(passed=False, decision_violations=violations)
        if self.probes and passed:
            try:
                report = self.run_probes(base, commit, checks_text)
            except (RuntimeError, OSError, ValueError, SyntaxError) as exc:
                # Evidence only: a probe that cannot run changes no verdict; the review is
                # told that the probes did not run.
                report = ProbeReport(False, note=f"{type(exc).__name__}: {str(exc)[:200]}")
            record["probes"] = report.as_record()
        atomic_json(Path(self.tests.work) / "gate" / f"{fingerprint(files)}.json", record)
        return CheckResult(
            passed, text, time.monotonic() - started,
            {"engineering": True, "tests": sum(counts.values()), "failures": counts["fail"],
             "errors": counts["error"], "skipped": counts["skip"],
             "broken": len(evaluation.regression.broken),
             "fixed": len(evaluation.regression.fixed),
             "required_missing": len(evaluation.required_missing)})  # fmt: skip


def _test_names(source: str) -> set:
    """Names of the test functions defined at the top level of ``source``."""
    import re as _re

    return set(_re.findall(r"^def (test\w*)\(", source or "", _re.M))
