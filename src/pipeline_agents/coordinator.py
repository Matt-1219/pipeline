"""Durable deterministic orchestration independent of any agent framework."""

import fcntl
import hashlib
import json
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .context_pack import build_package, splice_visible
from .contracts import (
    Candidate,
    ChecksAmended,
    Context,
    ContextRequested,
    Finding,
    InfrastructureFailure,
    Review,
    WorkerAdapter,
)
from .durable import atomic_json
from .engineering.adapter import MAX_CANDIDATE_BYTES, engineering_context, engineering_record
from .integration import IntegrationConflict, Integrator
from .repomap import RepoMap
from .repository import commit_candidate, git, snapshot, worktree
from .sandbox import DockerSandbox, compact_check_output
from .storage import Store
from .symbols import duplicates_from_index, interfaces, structural_duplicates

# A reviewer process failure (timeout, model outage, malformed output) is not evidence
# against the candidate. Retry the fresh-context review a bounded number of times
# before spending the implementation attempt on it.
REVIEW_INFRA_ATTEMPTS = 2


class CandidateIntegrityError(RuntimeError):
    """The submitted candidate changed; this is never retried as infrastructure."""


CONTEXT_POLICIES = ("hierarchical", "legacy-full")


def package_inputs(store, task):
    """Manager selection, dependency-task paths and grants for a task's context package."""
    spec = json.loads(task["spec"])
    route = store.db.execute("SELECT * FROM routes WHERE task_id=?", (task["id"],)).fetchone()
    assignment = json.loads(route["assignment"]) if route else {}
    selection = dict(assignment.get("context") or {})
    if assignment.get("escalation"):
        selection.setdefault("escalation", assignment["escalation"])
    dep_paths = []
    for key in spec.get("dependencies", ()):
        row = store.db.execute("SELECT spec FROM tasks WHERE key=?", (key,)).fetchone()
        if row:
            dep_paths += list(json.loads(row["spec"])["paths"])
    return spec, selection, dep_paths, store.context_grants(task["id"]), route
CONTEXT_REQUEST_PREFIX = "CONTEXT REQUEST"


class Coordinator:
    """``context_role`` is the implementer's tier ("worker" or "manager"); reviews always use
    the reviewer package. ``context_policy="legacy-full"`` reproduces the pre-ADR-025
    whole-repository prompt. It exists only for the recorded before/after comparison."""

    def __init__(
        self, root: Path, repo: Path, worker: WorkerAdapter, reviewer: WorkerAdapter,
        sandbox=None, context_role="worker", context_policy="hierarchical",
    ):  # fmt: skip
        if context_role not in ("worker", "manager") or context_policy not in CONTEXT_POLICIES:
            raise ValueError("unknown context role or policy")
        root.mkdir(parents=True, exist_ok=True)
        self.root, self.repo = root, repo
        self.context_role, self.context_policy = context_role, context_policy
        self.maps = RepoMap(root / "repomap.db")
        self.last_package = None
        self.store = Store(root / "state.db")
        self.worker, self.reviewer = worker, reviewer
        if worker.identity == reviewer.identity:
            raise ValueError("Implementer and reviewer identities must differ")
        self.sandbox = sandbox or DockerSandbox()
        self.integrator = Integrator(self.store, repo)

    def _legacy_context(self, task, base):
        spec = json.loads(task["spec"])
        files = snapshot(self.repo, base)
        return Context(
            task["id"],
            spec["objective"],
            tuple(spec["paths"]),
            base,
            files,
            self.store.capabilities(),
            tuple(json.loads(task["feedback"])),
            spec["checks"],
            interfaces(files),
        )

    def package_inputs(self, task):
        return package_inputs(self.store, task)

    def context(self, task, base, kind="implement", candidate=None, agent=None):
        """Curated, budgeted context package (ADR-025), recorded before any model call."""
        role = "reviewer" if kind == "review" else self.context_role
        if self.context_policy == "legacy-full":
            context = self._legacy_context(task, base)
            rendered = json.dumps(asdict(context))
            manifest = {"package_id": uuid.uuid4().hex, "task_id": task["id"],
                        "role": "legacy-full", "kind": kind, "base_commit": base,
                        "items": [{"path": p, "mode": "full", "reason": "repository"}
                                  for p in context.files],
                        "bytes": len(rendered.encode()),
                        "estimated_tokens": -(-len(rendered.encode()) // 3),
                        "sha256": hashlib.sha256(rendered.encode()).hexdigest()}  # fmt: skip
        else:
            spec, selection, dep_paths, grants, route = self.package_inputs(task)
            record = engineering_record(route["assignment"]) if route else None
            if record is not None and kind == "review":
                earlier = self.earlier_reviews(task)
                if earlier:  # re-review: the earlier findings and the author's revision
                    record = {**record, "earlier_reviews": earlier}
            memory = None
            if role == "manager" and agent:
                memory = self.store.latest_memory(agent)
            if record is not None:
                # ADR-044: a change to an existing repository. No file package: the
                # session reads the repository through graph-backed tools.
                context, manifest, rendered = engineering_context(
                    self.repo, task, spec, record, base, role, kind,
                    json.loads(task["feedback"]))  # fmt: skip
            else:
                context, manifest, rendered = build_package(
                    self.maps.build(self.repo, base), role=role, task_id=task["id"],
                    objective=spec["objective"], paths=spec["paths"], checks=spec["checks"],
                    feedback=json.loads(task["feedback"]), selection=selection,
                    grants=grants, dependency_paths=dep_paths, candidate=candidate,
                    memory=memory, capabilities=self.store.capabilities(), kind=kind,
                )  # fmt: skip
        identity = agent or (self.reviewer if kind == "review" else self.worker).identity
        self.store.record_package(manifest, rendered, identity, task["generation"])
        self.last_package = manifest["package_id"]
        return context

    def _record_retrievals(self, adapter):
        retrievals = getattr(adapter, "last_retrievals", None)
        if self.last_package and retrievals:
            self.store.package_retrievals(self.last_package, retrievals)

    def _heartbeat(self, task_id, generation, stopped):
        store = Store(self.root / "state.db")
        try:
            while not stopped.wait(15):
                try:
                    store.heartbeat(task_id, generation)
                except PermissionError:
                    return
        finally:
            store.close()

    def implement(self, task, crash):
        generation = self.store.claim(task["id"], self.worker.identity)
        if generation is None:
            return False
        crash("after_claim")
        stopped = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat, args=(task["id"], generation, stopped), daemon=True
        )
        heartbeat.start()
        try:
            task = self.store.task(task["id"])
            base = git(self.repo, "rev-parse", "refs/heads/main")
            context = self.context(task, base, agent=self.worker.identity)
            self.store.event(
                task["id"],
                "discovery_context",
                {"base": base, "files": list(context.files), "capabilities": context.capabilities,
                 "package": self.last_package, "policy": self.context_policy},
            )  # fmt: skip
            try:
                candidate = self.worker.implement(context)
            finally:
                self._record_retrievals(self.worker)
            if getattr(self.worker, "last_salvaged", False):
                # The session ended before submitting its passing draft; the adapter
                # submitted it (labelled). Checks and review below are unchanged.
                self.store.event(task["id"], "candidate_salvaged",
                                 {"session": getattr(self.worker, "last_session", None)})
            path = self.root / "workspaces" / f"{task['id']}-{generation}"
            path.parent.mkdir(exist_ok=True)
            worktree(self.repo, path, base)
            engineering = (context.execution or {}).get("profile") == "engineering"
            commit = commit_candidate(path, candidate, context.paths,
                                      **({"max_bytes": MAX_CANDIDATE_BYTES}
                                         if engineering else {}))  # fmt: skip
            record = self.root / f"candidate-{task['id']}-{generation}.json"
            atomic_json(record, asdict(candidate))
            self.store.remember(task["id"], candidate.discovery, commit)
            self.store.submit(task["id"], generation, base, commit)
        except ContextRequested as exc:
            # The worker cannot expand its own context: its manager decides (scheduler).
            try:
                self.store.request_context(task["id"], generation, self.worker.identity,
                                           exc.paths, exc.reason)  # fmt: skip
                self.store.reject(task["id"], [f"{CONTEXT_REQUEST_PREFIX} for {list(exc.paths)}: "
                                               f"{exc.reason[:400]}"], generation)  # fmt: skip
            except PermissionError:
                self.store.event(task["id"], "stale_result_ignored", {"generation": generation})
        except ChecksAmended as exc:
            # D94: an adjudicated, validated amendment of one planned test. The full checks
            # keep their hidden part byte for byte; the store bounds and records it.
            try:
                spec = json.loads(self.store.task(task["id"])["spec"])
                full = splice_visible(spec["checks"], exc.checks)
                self.store.amend_checks(task["id"], generation, full, exc.record, exc.feedback)
            except PermissionError as err:
                try:
                    self.store.reject(task["id"], [f"Implementation failure: {exc.feedback[:600]}"
                                                   f" (amendment not applied: {err})"],
                                      generation)  # fmt: skip
                except PermissionError:
                    self.store.event(task["id"], "stale_result_ignored",
                                     {"generation": generation})  # fmt: skip
        except InfrastructureFailure as exc:
            try:  # not the task's or the model's fault: uncharged, bounded by interruptions
                self.store.interrupt(task["id"], generation, str(exc)[:400])
            except PermissionError:
                self.store.event(task["id"], "stale_result_ignored", {"generation": generation})
        except Exception as exc:
            draft = getattr(self.worker, "last_draft", None)
            if draft:
                # D66: the failed session's last draft (not submitted, not checked here) is
                # kept for the escalation hand-off; the record is the adapter's report.
                atomic_json(self.root / f"draft-{task['id']}-{generation}.json",
                            {"files": draft, "identity": self.worker.identity})  # fmt: skip
            try:
                self.store.reject(task["id"], [f"Implementation failure: {exc}"], generation)
            except PermissionError:
                self.store.event(task["id"], "stale_result_ignored", {"generation": generation})
        finally:
            stopped.set()
            heartbeat.join(timeout=20)
        return True

    def _recorded_review(self, task):
        """Durable review of this exact candidate/generation from before a restart."""
        rows = list(
            self.store.db.execute(
                "SELECT reviewer,result FROM reviews WHERE task_id=? AND generation=? "
                "AND candidate=? ORDER BY rowid",
                (task["id"], task["generation"], task["candidate_commit"]),
            )
        )
        if not rows:
            return None
        results = [json.loads(r["result"]) for r in rows]
        # Never shop for approval: one recorded rejection decides this candidate.
        rejection = next((r for r in results if not r["approved"]), None)
        if rejection is None:
            # staged review: an approval counts only for the reviewer that gave it (a peer's
            # approval is never reused as the manager's)
            mine = [json.loads(r["result"]) for r in rows
                    if r["reviewer"] == self.reviewer.identity]
            if not mine:
                return None
        chosen = rejection or mine[-1]
        return Review(chosen["approved"], tuple(Finding(**f) for f in chosen["findings"]),
                      chosen.get("status", ""))

    def checked(self, task):
        """True when a passing exact-tree check is recorded for the task's candidate."""
        tree = git(self.repo, "rev-parse", task["candidate_commit"] + "^{tree}")
        rows = self.store.db.execute("SELECT result FROM checks WHERE task_id=? AND tree=?",
                                     (task["id"], tree))  # fmt: skip
        return any(json.loads(r["result"])["passed"] for r in rows)

    def check(self, task, context=None, candidate=None):
        """The deterministic gate of a submitted candidate, no model involved: structural
        duplicates, workspace integrity, then the independent checks (holdout included) on
        the exact committed tree. Records the result; rejects the task when it fails.
        Returns True when the candidate may go to a model review."""
        generation = task["generation"]
        if candidate is None:
            candidate = Candidate(**json.loads(
                (self.root / f"candidate-{task['id']}-{generation}.json").read_text()))
        if context is None:
            context = self.context(task, task["base_commit"], kind="review",
                                   candidate=candidate, agent=self.reviewer.identity)  # fmt: skip
        index = (context.execution or {}).get("duplicate_index")
        duplicates = (duplicates_from_index(index, candidate.files) if index is not None
                      else structural_duplicates(context.files, candidate.files))  # fmt: skip
        if duplicates:
            # Deterministic evidence; no model review is spent on an exact structural copy.
            self.store.event(
                task["id"], "duplicate_gate_rejected", {"findings": [asdict(f) for f in duplicates]}
            )
            self.store.reject(
                task["id"],
                [f"{f.category} at {f.location}: {f.evidence}" for f in duplicates],
                generation,
            )
            return False
        path = self.root / "workspaces" / f"{task['id']}-{generation}"
        if git(path, "status", "--porcelain"):
            self.store.reject(
                task["id"], ["Candidate workspace changed after submission"], generation
            )
            return False
        # Deterministic evidence first (2026-11-04): the independent checks, hidden holdout
        # included, run before any model review, so a ~16-minute 27B review is never spent
        # on a candidate the checks reject (same principle as the duplicate gate above).
        checks = self.root / "checks" / task["id"]
        checks.mkdir(parents=True, exist_ok=True)
        (checks / "test_acceptance.py").write_text(json.loads(task["spec"])["checks"])
        result = self.sandbox.check(path, checks)
        if git(path, "status", "--porcelain"):
            raise CandidateIntegrityError("Candidate workspace changed while checks were executing")
        tree = git(self.repo, "rev-parse", task["candidate_commit"] + "^{tree}")
        self.store.db.execute(
            "INSERT INTO checks VALUES(?,?,?,?)",
            (str(uuid.uuid4()), task["id"], tree, json.dumps(asdict(result))),
        )
        self.store.event(task["id"], "checked", asdict(result))
        if not result.passed:
            try:
                self.store.reject(task["id"], ["Independent acceptance checks failed:\n"
                                               + compact_check_output(result.output, 2400)],
                                  generation)  # fmt: skip
            except PermissionError:  # cancelled or superseded meanwhile
                self.store.event(task["id"], "stale_review_ignored", {"generation": generation})
            return False
        return True

    def earlier_reviews(self, task, limit=2) -> list:
        """Rejecting reviews of earlier generations of the task (most recent last)."""
        out = []
        for r in self.store.db.execute(
                "SELECT generation, reviewer, result FROM reviews WHERE task_id=? AND "
                "generation<? ORDER BY rowid", (task["id"], task["generation"])):
            result = json.loads(r["result"])
            if result.get("approved"):
                continue
            out.append({"generation": r["generation"], "reviewer": r["reviewer"],
                        "findings": [f"{f['category']} at {f['location']}: {f['evidence']}"[:600]
                                     for f in result.get("findings") or ()][:8]})
        return out[-limit:]

    def authors(self, task_id) -> set:
        """Every agent that implemented any generation of the task."""
        return {r["agent"] for r in self.store.db.execute(
            "SELECT DISTINCT agent FROM assignments WHERE task_id=? AND kind='implement'",
            (task_id,))}

    def review(self, task, final=True):
        """Review the task's candidate. ``final``: an approval accepts the candidate; otherwise
        (an earlier stage of a staged review) it is recorded as ``stage_approved`` and the
        candidate stays in review for the next stage."""
        generation = task["generation"]
        if self.reviewer.identity in self.authors(task["id"]):
            # no self-approval, not even of a revision of one's own earlier work
            self.store.event(task["id"], "self_review_refused",
                             {"reviewer": self.reviewer.identity, "generation": generation})
            return
        candidate = Candidate(
            **json.loads((self.root / f"candidate-{task['id']}-{generation}.json").read_text())
        )
        context = self.context(task, task["base_commit"], kind="review", candidate=candidate,
                               agent=self.reviewer.identity)  # fmt: skip
        # A separate gate unit may already have checked this exact tree (2026-11-13): the
        # model review then starts at once; otherwise the gate runs here first, as before.
        if not self.checked(task) and not self.check(task, context, candidate):
            return
        review = self._recorded_review(task)
        if review is not None:
            self.store.event(task["id"], "review_reused_after_restart", {"generation": generation})
        else:
            # SDK state is ephemeral; the review has a new session and no implementer history.
            try:
                review = self.reviewer.review(context, candidate)
            finally:
                self._record_retrievals(self.reviewer)
            self.store.db.execute(
                "INSERT INTO reviews VALUES(?,?,?,?,?,?)",
                (
                    str(uuid.uuid4()),
                    task["id"],
                    generation,
                    self.reviewer.identity,
                    task["candidate_commit"],
                    json.dumps(asdict(review)),
                ),
            )
            self.store.event(task["id"], "reviewed", asdict(review))
        if not review.approved:  # the checks passed: check() returned True above
            feedback = [f"{f.category} at {f.location}: {f.evidence}" for f in review.findings]
            try:
                self.store.reject(task["id"], feedback, generation)
            except PermissionError:  # cancelled or superseded while the review ran
                self.store.event(task["id"], "stale_review_ignored", {"generation": generation})
        else:
            with self.store.transaction():
                current = self.store.task(task["id"])
                if (current["state"] != "review" or current["generation"] != generation
                        or current["candidate_commit"] != task["candidate_commit"]):
                    # Cancelled or superseded while the review ran: never accept it.
                    self.store.event(task["id"], "stale_review_ignored", {"generation": generation})
                    return
                if not final:
                    self.store.event(task["id"], "stage_approved", {
                        "reviewer": self.reviewer.identity, "generation": generation,
                        "candidate": task["candidate_commit"]})
                    return
                self.store.db.execute("UPDATE tasks SET state='accepted' WHERE id=?", (task["id"],))
                self.store.event(task["id"], "accepted", {"candidate": task["candidate_commit"]})

    def review_failure(self, task, exc):
        prior = self.store.db.execute(
            "SELECT count(*) AS n FROM events WHERE task_id=? AND kind="
            "'review_infrastructure_failure' AND json_extract(data,'$.generation')=?",
            (task["id"], task["generation"]),
        ).fetchone()["n"]
        self.store.event(
            task["id"],
            "review_infrastructure_failure",
            {"generation": task["generation"], "error": str(exc)[-2000:], "prior": prior},
        )
        if prior + 1 >= REVIEW_INFRA_ATTEMPTS:
            self.store.reject(
                task["id"], [f"Review infrastructure failure: {exc}"], task["generation"]
            )

    def run(self, max_steps=30, crash=lambda _: None, max_seconds=1800):
        if not 1 <= max_steps <= 100 or not 1 <= max_seconds <= 3600:
            raise ValueError("Phase B runs must have bounded steps and <=1 hour admission")
        deadline = time.monotonic() + max_seconds
        self.deadline_reached = False
        with (self.root / "coordinator.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.integrator.recover()
            self.store.recover(restart=True)
            self.store.event(None, "coordinator_started")
            for _ in range(max_steps):
                progressed = False
                for task in self.store.tasks():
                    if time.monotonic() >= deadline:
                        self.store.event(None, "run_deadline_reached")
                        self.deadline_reached = True
                        return [
                            {"key": t["key"], "state": t["state"], "attempts": t["attempts"]}
                            for t in self.store.tasks()
                        ]
                    if task["state"] == "ready":
                        progressed |= self.implement(task, crash)
                    elif task["state"] == "review":
                        try:
                            self.review(task)
                        except CandidateIntegrityError as exc:
                            self.store.reject(task["id"], [str(exc)], task["generation"])
                        except Exception as exc:
                            self.review_failure(task, exc)
                        progressed = True
                    elif task["state"] == "accepted":
                        try:
                            self.integrator.integrate(task["id"], crash)
                        except IntegrationConflict as exc:
                            self.store.reject(task["id"], [str(exc)])
                        progressed = True
                if not progressed:
                    break
            return [
                {"key": t["key"], "state": t["state"], "attempts": t["attempts"]}
                for t in self.store.tasks()
            ]
