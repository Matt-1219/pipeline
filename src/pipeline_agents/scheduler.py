"""Hierarchical scheduler (M2/M3, ADR-020).

Managers design and decide, workers execute bounded assignments, and deterministic
software owns state, gates and integration. Building blocks it reuses unchanged:
- **Claims.** Transactional claims with leases and fencing (`storage.Store`).
- **Execution.** `Coordinator.implement`/`review` run each unit with fresh adapter
  contexts.
- **Integration.** The single integrator writes a Git receipt per task, exactly once.
- **Identities.** The durable roster of ten logical agents (`agents.Agents`).

What it adds:
- **Routing (ADR-017).** A task is submitted with a complexity: ``bounded``, ``complex``
  or ``critical``.
  - Bounded tasks go to an Ornith worker. They must carry a complete ten-field
    assignment: purpose, inputs, outputs, interfaces, scope, dependencies, acceptance,
    failure conditions, reporting, escalation.
  - Complex and critical tasks are implemented by their owning 27B manager directly.
- **Gating review.** A 27B review always gates integration:
  - the owning manager reviews worker output;
  - the *other* manager cross-reviews manager output.

  An Ornith approval never gates alone.
- **Escalation.** After ``ESCALATE_AFTER`` failed worker attempts, the task moves to
  its manager tier. The rejected worker candidate and the failure evidence are handed
  over as revision context, and attempts stay within the task's budget.
- **Disagreement.** A task may carry a deterministic *differential* check that compares
  independent worker implementations. It runs before the task is dispatched. A
  disagreement is recorded and escalates the task to its manager, so agreement or a
  vote never accepts anything by itself.
- **Rebase.** When main moved under an accepted candidate whose paths are disjoint from
  the changes, the reviewed bytes are re-applied on the new main. The acceptance checks
  are re-run on that exact tree, and a rebase record lets the integrator verify the
  byte identity (`integration.reviewed_ancestors`). Overlapping candidates are
  reworked.
- **Concurrency.** Separate decode-slot limits for 27B and Ornith work (ADR-017: ten
  simultaneous long decoders collapse per-stream throughput). Each logical agent runs
  one unit at a time, and a health gate (memory floor) holds dispatch.
- **Cancellation.** Cancelling a task fences in-flight holders through the
  generation, and its dependants block.
- **Recovery.** On start, interrupted leases and integrations are recovered and open
  assignment records are closed as interrupted. Every unit is an assignment row with
  eligible, started and ended times, which give queueing, inference and overhead
  metrics.
"""

import json
import os
import re
import subprocess
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path

from .agents import ROSTER, Agents
from .context_pack import ContextTooLarge, build_package, request_path
from .contracts import Candidate, Review, TaskSpec
from .coordinator import (
    CONTEXT_POLICIES,
    CONTEXT_REQUEST_PREFIX,
    CandidateIntegrityError,
    Coordinator,
    package_inputs,
)
from .engineering.adapter import KEY as ENGINEERING_KEY
from .engineering.adapter import engineering_record, handoff_diff
from .engineering.disputes import AMENDED_PREFIX
from .engineering.impact import overlapping_changes
from .integration import IntegrationConflict, changed_paths, merged_tree
from .repomap import RepoMap
from .repository import git, worktree
from .review_routing import MANAGER as MANAGER_STAGE
from .review_routing import PEER as PEER_STAGE
from .review_routing import (
    ReviewPolicy,
    final_stage,
    implementer_rank,
    peer_candidates,
    regions,
)
from .review_routing import stage as review_stage
from .storage import Store, overlap

MANAGERS = tuple(n for n, role, _, _ in ROSTER if role == "manager")
WORKERS = tuple(n for n, role, _, _ in ROSTER if role == "worker")
MODEL_OF = {n: m for n, _, _, m in ROSTER}
GATE = "gate"  # the logical agent of model-free check units
GATE_SLOTS = 2
ASSIGNMENT_FIELDS = (
    "purpose", "inputs", "outputs", "interfaces", "scope", "dependencies", "acceptance",
    "failure_conditions", "reporting", "escalation",
)  # fmt: skip
COMPLEXITIES = ("bounded", "complex", "critical")
ESCALATE_AFTER = 1  # ADR-017: one failed Ornith attempt escalates to a 27B lane
MAX_ESCALATIONS = 1
# Failures raised before any inference that recur identically on retry (adapter budget).
NONRETRYABLE = ("Context exceeds the Phase B bounded prompt budget",
                "Context package exceeds the")  # fmt: skip
# D34 (2026-11-09): manager attempts that end without any candidate. In the Nov 4-7 run no
# task was integrated after two consecutive such attempts on the manager tier (0 of 10
# further attempts, about 4 h of the single 27B stream), so the second one blocks the task
# with an explicit reason for the quarantine record instead of a third identical session.
NO_CANDIDATE = ("Implementation failure: Bounded SDK conversation timed out",
                "Implementation failure: SDK conversation failed")  # fmt: skip
MANAGER_NO_CANDIDATE_LIMIT = 2


ENGINEERING_NO_CANDIDATE = "Implementation failure: Engineering session ended without a submission"
DRAFT_RE = re.compile(r"; draft (\w+)\.")


def stalled_drafts(feedback, limit=2):
    """True when the last ``limit`` feedback items are engineering sessions that ended
    without a submission and left the same draft (D99). With D91 a session continues its
    predecessor's draft, so ending without a candidate is not by itself a sign of an item
    too large (tinydb-transactions passed every planned test in its third session); ending
    twice with an unchanged draft is: the implementer is stuck."""
    tail = [str(f) for f in feedback[-limit:]]
    if len(tail) < limit or not all(f.startswith(ENGINEERING_NO_CANDIDATE) for f in tail):
        return False
    drafts = [DRAFT_RE.search(f) for f in tail]
    return all(drafts) and len({d.group(1) for d in drafts}) == 1


SCORE_RE = re.compile(r"; draft tests: (\d+) of (\d+) pass")
NOTE_PREFIXES = ("Planned test amended",)  # informational feedback between attempts


def draft_scores(feedback) -> list:
    """D122: the D115 draft scores [(passed, of)] of the trailing engineering sessions that
    ended without a submission, oldest first (notes between them are skipped; any other
    outcome ends the run)."""
    out = []
    for item in reversed([str(f) for f in feedback]):
        if item.startswith(NOTE_PREFIXES):
            continue
        m = SCORE_RE.search(item) if item.startswith(ENGINEERING_NO_CANDIDATE) else None
        if m is None:
            break
        out.append((int(m.group(1)), int(m.group(2))))
    return out[::-1]


def progressing(feedback) -> list | None:
    """D122: the last two sessions' scores when the work is measurably advancing (the latest
    draft passes strictly more of its tests than the one before, and not all of them yet),
    else None. Every session of tinydb transaction-core-r1 ended at a session limit while its
    draft went 4 -> 9 -> 12 of 14; it was blocked by its attempt bound and the operator had to
    reopen it by hand."""
    scores = draft_scores(feedback)
    if len(scores) < 2:
        return None
    (before, _), (after, total) = scores[-2], scores[-1]
    return scores[-2:] if before < after < total else None


def no_candidate_streak(feedback):
    """Trailing feedback items that record an implementation attempt with no candidate.
    An escalation note or any other outcome (checks, review) ends the streak."""
    n = 0
    for item in reversed(feedback):
        if not str(item).startswith(NO_CANDIDATE):
            break
        n += 1
    return n


# ADR-025: every bounded Ornith assignment carries the manager's context package
# selection. A worker may ask for more context once; after that it escalates to its 27B
# manager instead of growing its context.
ASSIGNMENT_CONTEXT_KEYS = ("files", "interfaces", "examples")
MAX_CONTEXT_GRANTS = 1
MAX_CONTEXT_DECLINES = 1  # D64: one uncharged "use what you have" before escalating
GIB = 2**30
DISPATCH_FLOOR = 27 * GIB  # pool floor (25 GiB) plus margin for sandboxes
POOL_DRAIN_SECONDS = 2700  # D214: in-flight units finish within this after a pool drain


def other_manager(name):
    return next(m for m in MANAGERS if m != name)


def memory_health(floor=DISPATCH_FLOOR):
    try:
        info = Path("/proc/meminfo").read_text()
        line = next(x for x in info.splitlines() if x.startswith("MemAvailable"))
        available = int(line.split()[1]) * 1024
    except (OSError, StopIteration, ValueError):
        return True, "meminfo unavailable"
    return available >= floor, f"MemAvailable {available / GIB:.1f} GiB"


def render_objective(objective, assignment):
    if not assignment:
        return objective
    lines = [
        f"- {k.replace('_', ' ')}: {assignment[k]}" for k in ASSIGNMENT_FIELDS if k in assignment
    ]
    header = "\n\nBOUNDED ASSIGNMENT (do not expand scope or change architecture):\n"
    return objective + header + "\n".join(lines)


def validate_assignment(assignment):
    missing = [k for k in ASSIGNMENT_FIELDS if not str((assignment or {}).get(k, "")).strip()]
    if missing:
        raise ValueError(f"a bounded worker assignment must specify {missing}")
    ctx = assignment.get("context")
    if not isinstance(ctx, dict) or any(not isinstance(ctx.get(k), list)
                                        for k in ASSIGNMENT_CONTEXT_KEYS):  # fmt: skip
        raise ValueError("a bounded worker assignment needs the manager's context package: "
                         f"context with list fields {list(ASSIGNMENT_CONTEXT_KEYS)}")  # fmt: skip


class _Unused:
    """Placeholder for the side of a Coordinator a unit does not use."""

    def __init__(self, identity):
        self.identity = identity

    def implement(self, context) -> Candidate:
        raise RuntimeError("unused adapter")

    def review(self, context, candidate) -> Review:
        raise RuntimeError("unused adapter")


class _AsAgent:
    """Gives an adapter the durable identity of a logical agent (claims, reviews)."""

    def __init__(self, name, inner):
        self.identity, self.inner = name, inner

    def implement(self, context):
        return self.inner.implement(context)

    def review(self, context, candidate):
        return self.inner.review(context, candidate)

    def __getattr__(self, name):  # retrieval audit attributes of the inner adapter
        return getattr(self.inner, name)


def _git_env(repo: Path, args, env=None):
    base = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", **(env or {}))
    result = subprocess.run(
        ["git", "-c", "user.name=Pipeline Integrator", "-c", "user.email=pipeline@localhost",
         "-C", str(repo), *args],
        text=True, capture_output=True, timeout=30, env=base,
    )  # fmt: skip
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def rebased_commit(repo: Path, reviewed: str, orig_base: str, head: str, scratch: Path):
    """Commit the reviewed change's exact blobs on top of ``head`` (Git plumbing; file
    content is never re-encoded)."""
    scratch.mkdir(parents=True, exist_ok=True)
    env = {"GIT_INDEX_FILE": str(scratch / f"index-{uuid.uuid4().hex}")}
    _git_env(repo, ["read-tree", head], env)
    for path in changed_paths(repo, orig_base, reviewed):
        entry = git(repo, "ls-tree", reviewed, "--", path)
        if entry:
            mode, _, blob = entry.split("\t")[0].split()
            _git_env(repo, ["update-index", "--add", "--cacheinfo", f"{mode},{blob},{path}"], env)
        else:
            _git_env(repo, ["update-index", "--force-remove", "--", path], env)
    tree = _git_env(repo, ["write-tree"], env)
    message = f"Rebased candidate {reviewed[:12]} onto {head[:12]}"
    return _git_env(repo, ["commit-tree", tree, "-p", head, "-m", message])


def _texts(repo: Path, commit: str, paths):
    out = {}
    for path in paths:
        try:
            out[path] = git(repo, "show", f"{commit}:{path}")
        except RuntimeError:
            pass  # absent in this commit
    return out


def merged_commit(repo: Path, reviewed: str, orig_base: str, head: str, shared):
    """(commit, None) for the clean three-way merge of the reviewed change onto ``head``, or
    (None, reason) when Git reports a conflict or both sides changed the same code unit of
    a shared file (D76). The integrator recomputes the merge before it accepts the commit."""
    tree = merged_tree(repo, orig_base, head, reviewed)
    if tree is None:
        return None, f"Git reports a conflict in {sorted(shared)}"
    reasons = overlapping_changes(_texts(repo, orig_base, shared), _texts(repo, reviewed, shared),
                                  _texts(repo, head, shared))  # fmt: skip
    if reasons:
        return None, "; ".join(reasons)
    message = f"Merged candidate {reviewed[:12]} onto {head[:12]}"
    return _git_env(repo, ["commit-tree", tree, "-p", head, "-m", message]), None


STOP_MARKER = "operator-stop.json"


# Causes of a requested stop (D93, D108) whose interruptions are not charged to
# MAX_INTERRUPTIONS; they share the bound MAX_OPERATOR_STOPS.
# deadline_cut: a planned end of a scheduler drain; hard_deadline: the run's hard safety deadline
# (deadlines.Watchdog); supervisor_lost: the supervising process died and the driver stopped
# itself instead of running on unsupervised. None of them is the task's fault.
STOP_CAUSES = ("operator_stop", "supervised_reload", "deadline_cut", "hard_deadline",
               "supervisor_lost")


REVIEW_WAIT_LIMIT = 900.0
# D175: during a drain, the check and review of submitted work start only while at least this
# much of the drain is left (27B reviews took 6-36 minutes on 2026-11-17/18; one cut at the
# hard limit resumes from its transcript, uncharged), and the drain waits at most
# FOLLOW_ON_WAIT for one that cannot be admitted (a held pool, busy managers) before it ends.
DRAIN_REVIEW_SECONDS = 2400
FOLLOW_ON_WAIT = 300


def write_stop_marker(root: Path, signum=None, cause="operator_stop"):
    """D93: record that this process is being stopped on request (SIGTERM), so the next
    start can tell the interruptions it causes from crashes. Best effort, synchronous.
    ``cause`` (D108): ``supervised_reload`` when the supervisor restarts the driver to load
    new platform code."""
    if cause not in STOP_CAUSES:
        raise ValueError(f"unknown stop cause {cause!r}")
    try:
        Path(root).mkdir(parents=True, exist_ok=True)
        tmp = Path(root) / (STOP_MARKER + ".tmp")
        tmp.write_text(json.dumps({"pid": os.getpid(), "time": time.time(), "signal": signum,
                                   "cause": cause}))  # fmt: skip
        os.replace(tmp, Path(root) / STOP_MARKER)
    except OSError:
        pass


def consume_stop_marker(root: Path):
    """``"operator_stop"`` if the previous process left a valid stop marker, else None. The
    marker is removed either way, so it describes exactly one stop."""
    path = Path(root) / STOP_MARKER
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    finally:
        path.unlink(missing_ok=True)
    cause = data.get("cause", "operator_stop") if isinstance(data, dict) else "operator_stop"
    return cause if cause in STOP_CAUSES else "operator_stop"


class Scheduler:
    def __init__(self, root: Path, repo: Path, adapter_factory, sandbox_factory, manager_slots=2,
                 worker_slots=4, health=memory_health, poll=1.0, delegate_bounded=True,
                 crash=lambda _: None, context_policy="hierarchical",
                 decode_budget=None, decode_cost=None, drain=False,
                 gate_units=False, attempt_check=None, satisfied_check=None,
                 prerequisite_check=None, prerequisite_added=None,
                 drain_signal=None, review_policy=None):  # fmt: skip
        """``adapter_factory(agent_name, model, role)`` returns a WorkerAdapter for one
        fresh unit; ``role`` is "implementer" or "critic"."""
        if not 1 <= manager_slots <= 2 or not 0 <= worker_slots <= 8:
            raise ValueError("manager slots are 1-2 and worker slots 0-8 (ADR-015 topology)")
        root.mkdir(parents=True, exist_ok=True)
        self.root, self.repo = root, repo
        self.adapter_factory, self.sandbox_factory = adapter_factory, sandbox_factory
        self.capacity = {"manager": manager_slots, "worker": worker_slots}
        # Combined GPU admission (2026-11-03, hier-demo-5): per-tier slots alone let 2 x 27B
        # + 5 Ornith decode at once, halving every stream (27B 7.9 -> 3.4 tok/s, Ornith
        # 4-8 tok/s), so Ornith calls exceeded their 600 s budget by construction. A
        # cost-weighted budget over *all* concurrent decoders bounds the load instead of
        # raising timeouts. None keeps the per-tier slots as the only limit.
        self.decode_cost = decode_cost or {"manager": 2, "worker": 1}
        self.decode_budget = decode_budget
        # D110: seconds a review may wait for the decode budget before it is admitted anyway
        # (within the manager slots); None: never
        self.review_wait_limit = REVIEW_WAIT_LIMIT
        self.drain_review_seconds = DRAIN_REVIEW_SECONDS  # D175
        self.follow_on_wait = FOLLOW_ON_WAIT  # D175
        # D112: attempt_check(task) -> problems that make the next attempt certain to fail
        # (checked once per task generation before a claim); problems block the task
        self.attempt_check, self._attempt_checked = attempt_check, {}
        # D126: satisfied_check(task) -> {"head", "evidence"} when main already passes the
        # task's acceptance tests; asked once per generation after an integration conflict
        self.satisfied_check, self._satisfied_checked = satisfied_check, set()
        # D155: prerequisite_check(task) -> [(task key, evidence)] of open tasks the next
        # attempt needs; each becomes a dependency edge (prerequisite_added(task, edges))
        self.prerequisite_check, self.prerequisite_added = prerequisite_check, prerequisite_added
        self._prerequisites_checked = set()
        # Drain (2026-11-13): while a manager unit (review or escalated implementation) is
        # held only by the decode budget, admit no new worker unit, so the running workers
        # drain and the 27B starts. Without it a budget that cannot hold a manager beside
        # the running workers starves reviews for as long as ready worker tasks remain.
        self.drain = drain
        self.draining = False
        # Gate units (2026-11-13): the deterministic check of a submitted candidate runs as
        # its own model-free unit (agent "gate", no decode cost, GATE_SLOTS at once) before
        # the review unit is admitted, so a 27B review no longer holds a manager slot and the
        # decode budget through minutes of sandboxed tests.
        self.gate_units = gate_units
        self.capacity["gate"] = GATE_SLOTS
        self.decode_cost.setdefault("gate", 0)
        self.health, self.poll, self.crash = health, poll, crash
        # D214: a callable that turns True when the pool is being drained for a planned stop
        # (a strategic window): the pass then starts nothing new, lets its units in flight
        # finish (at most POOL_DRAIN_SECONDS) and ends with reason "pool_drain"
        self.drain_signal = drain_signal
        self.delegate_bounded = delegate_bounded
        # Who reviews (review_routing): the configured policy unless one is given
        if review_policy is None:
            from .config import CONFIG

            review_policy = ReviewPolicy.from_config(CONFIG.get("review"))
            configured_regions = (CONFIG.get("hierarchy") or {}).get("regions")
        else:
            configured_regions = None
        self.review_policy = review_policy
        self.region_of = regions(MANAGERS, WORKERS, configured_regions)
        self.review_final = {}  # task id -> whether the running review is the last stage
        self._escalated = set()  # (task id, generation) whose review went to a manager referee
        if context_policy not in CONTEXT_POLICIES:
            raise ValueError("unknown context policy")
        self.context_policy = context_policy
        self.store = Store(root / "state.db")
        self.maps = RepoMap(root / "repomap.db")
        self._fit_cache = {}
        self.agents = Agents(self.store)
        self.agents.ensure_roster()
        self.stop_file = root / "STOP"
        self.stop_event = threading.Event()
        self.lock = threading.Lock()

    # ----------------------------------------------------------------- submission

    def submit(self, spec: TaskSpec, complexity, manager, assignment=None, cross_check=None,
               checks_provenance="operator"):  # fmt: skip
        """Create a task and its route atomically (idempotent on ``spec.key``).

        ``checks_provenance`` (T5 audit, fail closed): acceptance checks must be
        operator-authored or manager-written and verified against an independent
        reference implementation. Anything else ("unverified", "unverifiable", ...)
        is refused before a task exists. It is recorded in the ``routed`` event."""
        if checks_provenance not in ("operator", "verified"):
            raise PermissionError(f"checks provenance {checks_provenance!r} is not admissible")
        if complexity not in COMPLEXITIES or manager not in MANAGERS:
            raise ValueError("unknown complexity or manager")
        tier = "worker" if complexity == "bounded" and self.delegate_bounded else "manager"
        if tier == "worker":
            validate_assignment(assignment)
        if cross_check is not None and not str(cross_check.get("differential", "")).strip():
            raise ValueError("a cross-check needs a deterministic differential test")
        spec = replace(spec, objective=render_objective(spec.objective, assignment))
        with self.store.transaction():
            task_id = self.store._create(spec)
            self.store.db.execute(
                "INSERT OR IGNORE INTO routes(task_id,complexity,tier,initial_tier,manager,"
                "assignment,cross_check) VALUES(?,?,?,?,?,?,?)",
                (task_id, complexity, tier, tier, manager, json.dumps(assignment or {}),
                 json.dumps(cross_check) if cross_check else None),
            )  # fmt: skip
            routed = {"complexity": complexity, "tier": tier, "manager": manager,
                      "checks_provenance": checks_provenance}  # fmt: skip
            self.store.event(task_id, "routed", routed)
        return task_id

    def submit_engineering(self, spec: TaskSpec, tier, manager, record,
                           checks_provenance="operator"):  # fmt: skip
        """Create an engineering task (ADR-044): a change to the existing repository,
        described by ``spec.objective``, limited to ``spec.paths``, accepted by
        ``spec.checks`` plus the regression comparison of the engineering gate. ``record``
        (protected paths, test targets, failure evidence) is stored in the route's
        assignment; nothing else about the task differs in the store. ``tier`` is the first
        implementer tier: "worker" (Ornith, escalating to the manager) or "manager"."""
        # "planned" (D78): written by a planning manager before any implementation,
        # reviewed by the other manager and frozen; the objective is accepted only by
        # operator tests (objectives.dispatch enforces that).
        if checks_provenance not in ("operator", "verified", "planned"):
            raise PermissionError(f"checks provenance {checks_provenance!r} is not admissible")
        if tier not in ("worker", "manager") or manager not in MANAGERS:
            raise ValueError("unknown tier or manager")
        if not isinstance(record, dict):
            raise ValueError("an engineering task needs its engineering record")
        complexity = "bounded" if tier == "worker" else "complex"
        with self.store.transaction():
            task_id = self.store._create(spec)
            self.store.db.execute(
                "INSERT OR IGNORE INTO routes(task_id,complexity,tier,initial_tier,manager,"
                "assignment,cross_check) VALUES(?,?,?,?,?,?,?)",
                (task_id, complexity, tier, tier, manager,
                 json.dumps({ENGINEERING_KEY: record}), None),
            )  # fmt: skip
            self.store.event(task_id, "routed", {"complexity": complexity, "tier": tier,
                                                 "manager": manager, "profile": ENGINEERING_KEY,
                                                 "checks_provenance": checks_provenance})
        return task_id

    def _engineering(self, task_id):
        route = self.route(task_id)
        return engineering_record(route["assignment"]) if route else None

    def cancel(self, key, reason):
        return self.store.cancel(self.store.task(key)["id"], reason)

    def route(self, task_id):
        return self.store.db.execute("SELECT * FROM routes WHERE task_id=?", (task_id,)).fetchone()

    # ----------------------------------------------------------------- execution

    def _slot(self, agent):
        if agent == GATE:
            return "gate"
        return "manager" if agent in MANAGERS else "worker"

    def _launch(self, kind, task, agent, tier):
        now = time.time()
        aid = str(uuid.uuid4())
        eligible = self.eligible.pop((task["id"], kind), now)
        if kind == "check":  # no model, no assignment row: the checks table records it
            self.gate_started[aid] = (eligible, now, task["generation"])
        else:
            with self.store.transaction():
                self.store.db.execute(
                    "INSERT INTO assignments(id,task_id,generation,kind,agent,model,tier,"
                    "eligible,started) VALUES(?,?,?,?,?,?,?,?,?)",
                    (aid, task["id"], task["generation"], kind, agent, MODEL_OF[agent], tier,
                     eligible, now),
                )  # fmt: skip
        route = self.route(task["id"])
        if kind == "check":
            pass  # no model, no delegation message
        elif kind == "implement":
            sender = route["manager"]
            body = {"type": "assignment", "task": task["key"], "tier": tier}
        else:
            sender = task["owner"] if task["owner"] in MODEL_OF else route["manager"]
            body = {"type": "review_request", "task": task["key"], "generation": task["generation"]}
        if kind != "check" and sender != agent:
            self.agents.send(sender, agent, "request", body, thread=task["id"])
        if agent != GATE:
            self.busy.add(agent)
        self.used[self._slot(agent)] += 1
        self.inflight[task["id"]] = (aid, kind, agent)
        thread = threading.Thread(target=self._unit, args=(aid, kind, task["id"], agent),
                                  daemon=True, name=f"{kind}-{agent}")  # fmt: skip
        self.threads.append(thread)
        thread.start()

    def _unit(self, aid, kind, task_id, agent):
        outcome, coordinator = {"error": None}, None
        try:
            if kind == "check":
                coordinator = Coordinator(self.root, self.repo, _Unused("unused/implementer"),
                                          _Unused("unused/reviewer"), self.sandbox_factory(),
                                          context_policy=self.context_policy)  # fmt: skip
                task = coordinator.store.task(task_id)
                try:
                    outcome["passed"] = coordinator.check(task)
                except CandidateIntegrityError as exc:
                    coordinator.store.reject(task_id, [str(exc)], task["generation"])
                except Exception as exc:
                    coordinator.review_failure(task, exc)
                    outcome["error"] = f"gate infrastructure: {type(exc).__name__}: {exc}"[:500]
                return
            model = MODEL_OF[agent]
            role = "implementer" if kind == "implement" else "critic"
            adapter = _AsAgent(agent, self.adapter_factory(agent, model, role))
            if kind == "implement":
                coordinator = Coordinator(self.root, self.repo, adapter, _Unused("unused/reviewer"),
                                          self.sandbox_factory(),
                                          context_role="worker" if agent in WORKERS else "manager",
                                          context_policy=self.context_policy)  # fmt: skip
                task = coordinator.store.task(task_id)
                outcome["claimed"] = coordinator.implement(task, self.crash)
            else:
                coordinator = Coordinator(self.root, self.repo, _Unused("unused/implementer"),
                                          adapter, self.sandbox_factory(),
                                          context_policy=self.context_policy)  # fmt: skip
                task = coordinator.store.task(task_id)
                try:
                    coordinator.review(task, final=self.review_final.get(task_id, True))
                except CandidateIntegrityError as exc:
                    coordinator.store.reject(task_id, [str(exc)], task["generation"])
                except Exception as exc:
                    coordinator.review_failure(task, exc)
                    outcome["error"] = f"review infrastructure: {type(exc).__name__}: {exc}"[:500]
        except Exception as exc:
            outcome["error"] = f"{type(exc).__name__}: {exc}"[:500]
        finally:
            if coordinator is not None:
                coordinator.store.close()
                coordinator.maps.close()
            with self.lock:
                self.done.append((aid, kind, task_id, agent, outcome))

    def _finish(self, aid, kind, task_id, agent, outcome):
        self.busy.discard(agent)
        self.used[self._slot(agent)] -= 1
        self.inflight.pop(task_id, None)
        task, route = self.store.task(task_id), self.route(task_id)
        row = self.store.db.execute("SELECT * FROM assignments WHERE id=?", (aid,)).fetchone()
        failed = False
        if kind == "check":
            eligible, started, generation = self.gate_started.pop(aid)
            if route["cancelled"]:
                result = "cancelled"
            elif task["state"] == "review":
                result = "passed" if outcome.get("passed") else "infrastructure_retry"
            else:
                result, failed = "rejected", True
            self.store.event(task_id, "gate_unit", {
                "generation": generation, "result": result, "wait_s": round(started - eligible, 1),
                "seconds": round(time.time() - started, 1), "error": outcome.get("error")})
            if failed:
                implementer = self._implementer(task_id, generation)
                if implementer in WORKERS:
                    self._worker_failed(task_id, implementer, generation, result)
            return
        if kind == "implement":
            if not outcome.get("claimed"):
                result = "not_claimed"
            elif route["cancelled"]:
                result = "cancelled"
            elif task["state"] in ("review", "accepted", "integrating", "integrated"):
                result = "submitted"
            else:
                result, failed = "failed", True
            generation = task["generation"] if outcome.get("claimed") else row["generation"]
            last = (json.loads(task["feedback"]) or [""])[-1]
            if failed and last.startswith(AMENDED_PREFIX):
                # D94: the attempt found a defective planned test and an adjudicator amended
                # it: not a failure of the implementer (no escalation), not charged
                result, failed = "test_amended", False
            elif failed and last.startswith(CONTEXT_REQUEST_PREFIX):
                result = self._context_request(task, route, generation)
                failed = False
            elif failed and any(m in last for m in NONRETRYABLE):
                # Deterministic pre-inference refusal: a retry fails identically
                # (hier-demo-1 spent 3 attempts in 6 s). A worker escalates to its manager
                # (larger budget and repository tools); a manager task is blocked.
                if (row["agent"] in WORKERS and route["escalations"] < MAX_ESCALATIONS
                        and task["state"] == "ready"):  # fmt: skip
                    self._escalate(task_id, row["agent"], "worker context over budget",
                                   [f"ESCALATED: the worker package does not fit ({last[:300]}). "
                                    "Implement directly; retrieve what you need with your "
                                    "repository tools."])  # fmt: skip
                    result, failed = "context_escalated", False
                elif self.store.block(task_id, generation, last):
                    result, failed = "blocked_nonretryable", False
            elif (failed and task["state"] in ("ready", "blocked")
                  and progressing(json.loads(task["feedback"]))
                  and self.store.budget(task)["exhausted"] == "attempts"
                  and self.store.grant_progress(task_id, progressing(
                      json.loads(task["feedback"])))):  # fmt: skip
                # D122: the attempt bound is reached while the work measurably advances: one
                # more attempt (bounded, recorded); the next continues the best draft (D115)
                result = "progress_granted"
            elif (failed and route["tier"] == "manager" and task["state"] == "ready"
                  and (no_candidate_streak(json.loads(task["feedback"]))
                       >= MANAGER_NO_CANDIDATE_LIMIT
                       or stalled_drafts(json.loads(task["feedback"])))):  # fmt: skip
                reason = (f"{MANAGER_NO_CANDIDATE_LIMIT} consecutive manager attempts produced "
                          "no candidate (time, iteration or context limit)"
                          + (" and left the draft unchanged" if stalled_drafts(
                              json.loads(task["feedback"])) else "")
                          + ": the task is likely too large for one session; split it. Last: "
                          + last[:600])  # fmt: skip
                if self.store.block(task_id, generation, reason):
                    result, failed = "blocked_no_candidate", False
        else:
            generation = row["generation"]
            if route["cancelled"]:
                result = "cancelled"
            elif task["state"] in ("accepted", "integrating", "integrated"):
                result = "approved"
            elif task["state"] == "review" and self._stage_approved_by(task, agent):
                result = "stage_approved"  # an earlier stage of a staged review
            elif task["state"] == "review":
                result = "infrastructure_retry"
            else:
                result, failed = "rejected", True
        with self.store.transaction():
            self.store.db.execute(
                "UPDATE assignments SET ended=?,outcome=?,generation=?,detail=? WHERE id=?",
                (time.time(), result, generation, json.dumps(outcome), aid),
            )
        turn = {"task": task["key"], "kind": kind, "result": result}
        self.agents.append_turn(agent, aid, "outcome", json.dumps(turn))
        if agent != route["manager"]:
            self.agents.send(agent, route["manager"], "reply", turn, thread=task_id)
        if failed:
            implementer = self._implementer(task_id, generation)
            if implementer in WORKERS:
                self._worker_failed(task_id, implementer, generation, result)
        self.curate_memory()

    def _implementer(self, task_id, generation):
        row = self.store.db.execute(
            "SELECT agent FROM assignments WHERE task_id=? AND generation=? AND kind='implement' "
            "ORDER BY started DESC LIMIT 1",
            (task_id, generation),
        ).fetchone()
        return row["agent"] if row else None

    def _worker_failed(self, task_id, worker, generation, result):
        with self.store.transaction():
            self.store.db.execute(
                "UPDATE routes SET worker_failures=worker_failures+1 WHERE task_id=?", (task_id,)
            )
        route, task = self.route(task_id), self.store.task(task_id)
        if (
            route["tier"] == "worker"
            and route["worker_failures"] >= max(ESCALATE_AFTER,
                                                self.review_policy.attempts_before_manager)
            and route["escalations"] < MAX_ESCALATIONS
            and task["state"] == "ready"
        ):
            record = self.root / f"candidate-{task_id}-{generation}.json"
            draft = self.root / f"draft-{task_id}-{generation}.json"
            handoff = "The worker produced no candidate."
            if self._engineering(task_id) is not None and (record.exists() or draft.exists()):
                # ADR-044: whole edited files are no hand-off; the diff is.
                source = record if record.exists() else draft
                files = json.loads(source.read_text())["files"]
                base = task["base_commit"] or git(self.repo, "rev-parse", "refs/heads/main")
                handoff = ("The worker's changes (rejected, or not submitted) as a diff "
                           "against the base; they are NOT applied to your workspace. Keep "
                           "what is correct and fix the rest:\n"
                           + handoff_diff(self.repo, base, files))
                self.store.event(task_id, "worker_draft_handed_off",
                                 {"paths": sorted(files), "form": "diff"})  # fmt: skip
            elif record.exists():
                files = json.loads(record.read_text())["files"]
                text = "\n".join(f"--- {p}\n{body}" for p, body in files.items())
                handoff = "Rejected worker candidate (fix or replace it):\n" + text[:6000]
            elif draft.exists():  # D66: the session ended unsubmitted; its last draft
                files = json.loads(draft.read_text())["files"]
                text = "\n".join(f"--- {p}\n{body}" for p, body in files.items())
                handoff = ("The worker did not submit. Its last run_checks draft, which failed "
                           "the checks named in the feedback above (fix or replace it):\n"
                           + text[:6000])
                self.store.event(task_id, "worker_draft_handed_off",
                                 {"paths": sorted(files), "bytes": len(text)})  # fmt: skip
            note = (
                f"ESCALATED from {worker} to {route['manager']} after a failed bounded attempt. "
                "As the responsible manager, implement this task directly: correct the defects "
                "named in the feedback above and improve rigor where the specification allows. "
            )
            self._escalate(task_id, worker, f"worker attempt {result}", [note + handoff])

    # ----------------------------------------------------------------- context (ADR-025)
    def _preview_package(self, task, grants_extra=()):
        spec, selection, dep_paths, grants, _ = package_inputs(self.store, task)
        head = git(self.repo, "rev-parse", "refs/heads/main")
        return build_package(
            self.maps.build(self.repo, head), role="worker", task_id=task["id"],
            objective=spec["objective"], paths=spec["paths"], checks=spec["checks"],
            feedback=json.loads(task["feedback"]), selection=selection,
            grants=list(grants) + list(grants_extra), dependency_paths=dep_paths,
            capabilities=self.store.capabilities(),
        )  # fmt: skip

    def _worker_package_fits(self, task):
        """Pre-dispatch: a worker never receives an over-budget package. If its required
        core does not fit, the task escalates to the 27B manager without a charged attempt."""
        if self.context_policy != "hierarchical":
            return True
        if self._engineering(task["id"]) is not None:
            return True  # no package: the session retrieves within its own budgets
        head = git(self.repo, "rev-parse", "refs/heads/main")
        key = (task["id"], task["generation"], head, task["feedback"])
        if key not in self._fit_cache:
            try:
                self._preview_package(task)
                self._fit_cache[key] = None
            except ContextTooLarge as exc:
                self._fit_cache[key] = str(exc)
        reason = self._fit_cache[key]
        if reason is None:
            return True
        self.store.event(task["id"], "context_escalated", {"reason": reason[:500],
                                                           "charged": False})  # fmt: skip
        self._escalate(task["id"], "scheduler", "worker package exceeds budget",
                       [f"ESCALATED before any worker attempt: {reason[:400]}. As the "
                        "responsible manager, implement this task directly; use your "
                        "repository tools for anything beyond the package."])  # fmt: skip
        return False

    def _context_request(self, task, route, generation):
        """The owning manager decides a worker's context request: grant specific existing
        files once if the package still fits the worker budget, otherwise escalate."""
        req = self.store.pending_context_request(task["id"])
        if req is None:
            return "failed"
        manager, worker = route["manager"], req["agent"]
        paths = list(dict.fromkeys(request_path(p) for p in json.loads(req["paths"])
                                   if isinstance(p, str)))  # fmt: skip
        granted_before = self.store.db.execute(
            "SELECT count(*) AS n FROM context_requests WHERE task_id=? AND decision='granted'",
            (task["id"],)).fetchone()["n"]  # fmt: skip
        head = git(self.repo, "rev-parse", "refs/heads/main")
        snap = self.maps.build(self.repo, head)
        last = self.store.db.execute(
            "SELECT manifest FROM context_packages WHERE task_id=? AND role='worker' "
            "ORDER BY created DESC LIMIT 1", (task["id"],)).fetchone()  # fmt: skip
        shown = {i["path"] for i in json.loads(last["manifest"])["items"]} if last else set()
        # A grant must add something: existing files the worker has not been shown.
        valid = [p for p in paths if snap.exists(p) and p not in shown]
        reason = None
        declined_before = self.store.db.execute(
            "SELECT count(*) AS n FROM context_requests WHERE task_id=? AND decision='declined'",
            (task["id"],)).fetchone()["n"]  # fmt: skip
        # D64: past the grant limit, or with nothing grantable, decline once before escalating.
        if ((granted_before >= MAX_CONTEXT_GRANTS or not valid)
                and declined_before < MAX_CONTEXT_DECLINES
                and route["tier"] == "worker" and task["state"] == "ready"):  # fmt: skip
            return self._decline_context(task, req, manager, worker, paths, snap, shown)
        if granted_before >= MAX_CONTEXT_GRANTS:
            reason = "grant limit reached; escalating instead of enlarging worker context"
        elif not valid:
            reason = f"nothing grantable (already shown or not on main): {paths[:5]}"
        elif task["state"] != "ready":
            reason = f"task is {task['state']}"
        else:
            try:
                self._preview_package(self.store.task(task["id"]), valid)
            except ContextTooLarge as exc:
                reason = f"grant would exceed the worker budget: {exc}"
        if reason is None:
            detail = {"granted": valid, "not_found": [p for p in paths if p not in valid]}
            self.store.decide_context_request(req["id"], "granted", manager, json.dumps(detail))
            body = {"type": "context_grant", "paths": valid}
            self.agents.send(manager, worker, "resolution", body, thread=task["id"])
            return "context_granted"
        self.store.decide_context_request(req["id"], "escalated", manager, reason)
        if route["tier"] == "worker" and route["escalations"] < MAX_ESCALATIONS and (
            self.store.task(task["id"])["state"] == "ready"
        ):
            self._escalate(task["id"], worker, "context request",
                           [f"ESCALATED from {worker} after a context request ({reason}). The "
                            f"worker asked for {paths[:8]}: {req['reason'][:300]}. Implement "
                            "directly with your repository tools."])  # fmt: skip
        return "context_escalated"

    def _decline_context(self, task, req, manager, worker, paths, snap, shown):
        """D64: the first request past the grant limit is declined once, uncharged, instead of
        escalating. In the recorded runs 4 of 18 worker requests hit the grant limit; 3 of the
        4 asked for another example of a convention the first grant had already shown (cycle
        26 T3: tests/test_annualized.py after numkit/annualized.py and tests/test_costs.py),
        and each escalation moved the task onto the 27B stream (673 s implementation there).
        The worker is told what it already has, gets the public signatures of the requested
        existing files (interfaces, never their source), and continues with the same
        budget. A further request escalates exactly as before."""
        granted = self.store.context_grants(task["id"])
        existing = [p for p in paths if snap.exists(p)]
        signatures = [line for p in existing if p not in shown for line in snap.interface(p)]
        detail = {"declined": paths, "granted_before": granted,
                  "signatures": len(signatures)}
        self.store.decide_context_request(req["id"], "declined", manager, json.dumps(detail))
        earlier = (f"You already received {granted[:8]} from an earlier request; those files "
                   "show the house conventions (imports, validation style, test layout). "
                   if granted else "")
        unavailable = [p for p in paths if p in shown or not snap.exists(p)]
        note = (
            f"CONTEXT REQUEST DECLINED (once) by {manager}: you asked for {paths[:8]}. "
            + (f"Already in your package or not on main: {unavailable[:8]}. " if unavailable
               else "")
            + earlier
            + "Your package holds the specification, the module listing and the interfaces "
            "you depend on: follow its conventions and implement the task now with what you "
            "have. A further context request ends the worker attempt and hands the task to "
            "your manager."
        )
        if signatures:
            note += " Public signatures of the requested files:\n" + "\n".join(signatures[:40])
        self.store.add_feedback(task["id"], [note[:4000]])
        body = {"type": "context_decline", "paths": paths}
        self.agents.send(manager, worker, "resolution", body, thread=task["id"])
        return "context_declined"

    def _escalate(self, task_id, source, reason, feedback):
        route = self.route(task_id)
        with self.store.transaction():
            self.store.db.execute(
                "UPDATE routes SET tier='manager', escalations=escalations+1 WHERE task_id=?",
                (task_id,),
            )
            self.store.event(task_id, "escalated", {"from": source, "to": route["manager"],
                                                    "reason": reason})  # fmt: skip
        self.store.add_feedback(task_id, feedback)
        if source in MODEL_OF and source != route["manager"]:
            body = {"type": "escalation", "reason": reason}
            self.agents.send(source, route["manager"], "request", body, thread=task_id)

    def _record(self, task, kind, outcome, started, detail):
        self.store.db.execute(
            "INSERT INTO assignments(id,task_id,generation,kind,agent,model,tier,eligible,"
            "started,ended,outcome,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), task["id"], task["generation"], kind, "scheduler",
             "deterministic", "deterministic", started, started, time.time(), outcome,
             json.dumps(detail)),
        )  # fmt: skip

    def _cross_check(self, task):
        """Run the deterministic differential test on main before dispatch (Stage D)."""
        route = self.route(task["id"])
        spec = json.loads(route["cross_check"])
        head = git(self.repo, "rev-parse", "refs/heads/main")
        work = self.root / "cross-checks" / f"{task['id']}-{uuid.uuid4().hex[:8]}"
        worktree(self.repo, work / "workspace", head)
        (work / "checks").mkdir(parents=True)
        (work / "checks" / "test_acceptance.py").write_text(spec["differential"])
        started = time.time()
        result = self.sandbox_factory().check(work / "workspace", work / "checks")
        agreed = result.passed
        with self.store.transaction():
            self._record(task, "cross_check", "agreed" if agreed else "disagreed", started,
                         {"main": head})  # fmt: skip
            self.store.db.execute(
                "UPDATE routes SET cross_checked=1 WHERE task_id=?", (task["id"],)
            )
            kind = "cross_check_agreed" if agreed else "worker_disagreement"
            self.store.event(task["id"], kind, {"label": spec.get("label"), "main": head,
                                                "output": result.output[-2000:]})  # fmt: skip
        if agreed:
            if spec.get("on_agree") == "cancel":  # a reconciliation task that is not needed
                self.store.cancel(task["id"], "cross-check agreed; reconciliation not needed")
            return
        feedback = [
            "INDEPENDENT IMPLEMENTATIONS DISAGREE (deterministic differential test on main). "
            "Do not pick a side by majority: derive the correct behaviour from the "
            "specification and make the result consistent. Differential output:\n"
            + result.output[-3000:]
        ]
        if route["tier"] == "worker" and route["escalations"] < MAX_ESCALATIONS:
            self._escalate(task["id"], "scheduler", "worker disagreement", feedback)
        else:
            self.store.add_feedback(task["id"], feedback)
            body = {"type": "disagreement", "task": task["key"]}
            self.agents.send(other_manager(route["manager"]), route["manager"], "challenge", body,
                             thread=task["id"])  # fmt: skip

    def _rebase(self, task):
        """Re-apply a reviewed path-disjoint candidate on the moved main and re-check it."""
        tid, gen = task["id"], task["generation"]
        cand, base = task["candidate_commit"], task["base_commit"]
        prior = self.store.db.execute(
            "SELECT * FROM rebases WHERE task_id=? AND rebased_commit=? AND generation=?",
            (tid, cand, gen),
        ).fetchone()
        reviewed, orig_base = (cand, base)
        if prior:
            reviewed, orig_base = prior["reviewed_commit"], prior["old_base"]
        head = git(self.repo, "rev-parse", "refs/heads/main")
        # Shared paths are judged from the reviewed change's own base, not the task's current
        # base: after an earlier merge, copying the reviewed blobs would undo main's hunks.
        moved = changed_paths(self.repo, orig_base, head)
        mine = changed_paths(self.repo, orig_base, reviewed)
        shared = sorted({p for p in mine for q in moved if overlap(p, q)})
        method = "merge" if shared else "rebase"
        if shared:
            rebased, reason = merged_commit(self.repo, reviewed, orig_base, head, shared)
            if rebased is None:
                return {"rebased": False, "reason": f"main changed shared paths: {reason}"}
        else:
            rebased = rebased_commit(self.repo, reviewed, orig_base, head,
                                     self.root / "rebase-index")  # fmt: skip
        work = self.root / "workspaces" / f"{tid}-{gen}-rebase-{uuid.uuid4().hex[:8]}"
        worktree(self.repo, work, rebased)
        checks = self.root / "checks" / tid
        checks.mkdir(parents=True, exist_ok=True)
        (checks / "test_acceptance.py").write_text(json.loads(task["spec"])["checks"])
        started = time.time()
        result = self.sandbox_factory().check(work, checks)
        if git(work, "status", "--porcelain"):
            return {"rebased": False, "reason": "rebased workspace changed during checks"}
        tree = git(self.repo, "rev-parse", rebased + "^{tree}")
        record = {"passed": result.passed, "output": result.output,
                  "elapsed_seconds": result.elapsed_seconds,
                  "metadata": result.metadata}  # fmt: skip
        with self.store.transaction():
            current = self.store.task(tid)
            if (current["state"], current["generation"], current["candidate_commit"]) != (
                "accepted", gen, cand,
            ):  # fmt: skip
                return {"rebased": False, "reason": "task changed during rebase", "stale": True}
            self.store.db.execute(
                "INSERT INTO checks VALUES(?,?,?,?)",
                (str(uuid.uuid4()), tid, tree, json.dumps(record)),
            )
            outcome = "passed" if result.passed else "failed"
            self._record(task, "rebase_check", outcome, started, {"onto": head, "method": method})
            if result.passed:
                self.store.db.execute(
                    "INSERT INTO rebases VALUES(?,?,?,?,?,?,?)",
                    (tid, gen, reviewed, rebased, orig_base, head, time.time()),
                )
                self.store.db.execute(
                    "UPDATE tasks SET base_commit=?, candidate_commit=? WHERE id=?",
                    (head, rebased, tid),
                )
                self.store.event(tid, "rebased", {"reviewed": reviewed, "rebased": rebased,
                                                  "onto": head, "method": method,
                                                  "shared": shared})  # fmt: skip
        if not result.passed:
            reason = "acceptance checks failed on the rebased tree:\n" + result.output[-3000:]
            return {"rebased": False, "reason": reason}
        return {"rebased": True}

    def _integrate(self, task, coordinator):
        for _ in range(3):
            try:
                coordinator.integrator.integrate(task["id"], self.crash)
                self.stats["integrated"] += 1
                return
            except IntegrationConflict:
                outcome = self._rebase(task)
                if outcome.get("stale"):
                    return
                if not outcome["rebased"]:
                    self.stats["conflicts"] += 1
                    feedback = [f"Integration conflict: {outcome['reason']}"]
                    self.store.reject(task["id"], feedback, task["generation"])
                    return
                self.stats["rebased"] += 1
                task = self.store.task(task["id"])

    # ----------------------------------------------------------------- dispatch loop

    def _deps(self, task_id):
        rows = self.store.db.execute(
            "SELECT t.state FROM dependencies d JOIN tasks t ON t.id=d.prerequisite "
            "WHERE d.task_id=?",
            (task_id,),
        )
        return [r["state"] for r in rows]

    def _idle_worker(self, task_id):
        failed = {
            r["agent"]
            for r in self.store.db.execute(
                "SELECT agent FROM assignments WHERE task_id=? AND kind='implement' AND "
                "outcome='failed'",
                (task_id,),
            )
        }
        rejected = self._rejected_authors(task_id)
        idle = [n for n in WORKERS if n not in self.busy and n not in failed]
        # prefer a worker that has not already failed this task (never chosen), then one whose
        # work on it no review rejected (reassignment, review_routing.implementer_rank)
        idle.sort(key=lambda n: implementer_rank(n, rejected, self.review_policy))
        return idle[0] if idle else None

    def _rejected_authors(self, task_id) -> set:
        """Implementers of generations of the task that a review rejected."""
        rejected = {r["generation"] for r in self.store.db.execute(
            "SELECT generation, result FROM reviews WHERE task_id=?", (task_id,))
            if not json.loads(r["result"])["approved"]}
        if not rejected:
            return set()
        marks = ",".join("?" * len(rejected))
        return {r["agent"] for r in self.store.db.execute(
            f"SELECT agent FROM assignments WHERE task_id=? AND kind='implement' AND "
            f"generation IN ({marks})", (task_id, *rejected))}

    def _authors(self, task_id) -> set:
        return {r["agent"] for r in self.store.db.execute(
            "SELECT DISTINCT agent FROM assignments WHERE task_id=? AND kind='implement'",
            (task_id,))}

    def _peer_rejections(self, task_id) -> int:
        return sum(1 for r in self.store.db.execute(
            "SELECT reviewer, result FROM reviews WHERE task_id=?", (task_id,))
            if r["reviewer"] in WORKERS and not json.loads(r["result"])["approved"])

    def _approved_stages(self, task) -> set:
        """Review stages that approved the task's current candidate (this generation and
        commit): a revision needs new approvals."""
        out = set()
        for r in self.store.db.execute(
                "SELECT reviewer, result FROM reviews WHERE task_id=? AND generation=? AND "
                "candidate=?", (task["id"], task["generation"], task["candidate_commit"])):
            if json.loads(r["result"])["approved"]:
                out.add(PEER_STAGE if r["reviewer"] in WORKERS else MANAGER_STAGE)
        return out

    def _stage_approved_by(self, task, agent) -> bool:
        return any(json.loads(r["data"]).get("reviewer") == agent for r in self.store.db.execute(
            "SELECT data FROM events WHERE task_id=? AND kind='stage_approved' AND "
            "json_extract(data, '$.generation')=?", (task["id"], task["generation"])))

    def _review_load(self) -> dict:
        return {r["agent"]: r["n"] for r in self.store.db.execute(
            "SELECT agent, COUNT(*) AS n FROM assignments WHERE kind='review' GROUP BY agent")}

    def _peer_reviewer(self, task, implementer, route):
        """(reviewer or None, whether any peer is eligible at all)."""
        ranked = peer_candidates(implementer, self._authors(task["id"]), WORKERS, MODEL_OF,
                                 self.region_of, route["manager"], self._review_load(),
                                 self.review_policy)
        for name in ranked:
            if name not in self.busy:
                return name, True
        return None, bool(ranked)

    def _checked(self, task):
        """A passing exact-tree check is recorded for the task's current candidate."""
        tree = git(self.repo, "rev-parse", task["candidate_commit"] + "^{tree}")
        rows = self.store.db.execute("SELECT result FROM checks WHERE task_id=? AND tree=?",
                                     (task["id"], tree))  # fmt: skip
        return any(json.loads(r["result"])["passed"] for r in rows)

    def _drain_helps(self):
        """True when stopping new worker units can make room for one more manager unit:
        the running manager units plus one more fit the budget once workers finish. When a
        running 27B unit alone leaves no room, draining only idles the workers (found live
        2026-11-13: workers held back for a whole 27B implementation)."""
        cost = self.decode_cost
        return (self.used["manager"] + 1) * cost["manager"] <= self.decode_budget

    def _admits(self, slot):
        """True if one more decoder of tier `slot` fits the combined decode budget."""
        if self.decode_budget is None or not any(self.used.values()):
            return True  # an idle pool always admits one unit (no deadlock on a small budget)
        load = sum(self.used[k] * self.decode_cost.get(k, 0) for k in self.used)
        return load + self.decode_cost[slot] <= self.decode_budget

    def _follow_on_pending(self) -> bool:
        """D175: submitted work (a task in review) with no unit in flight for it."""
        return any(t["state"] == "review" and t["id"] not in self.inflight
                   for t in self.store.tasks())

    def _dispatch(self, coordinator, start=True, follow_on=False):
        for t in self.store.tasks():
            if t["state"] == "accepted" and t["id"] not in self.inflight:
                self._integrate(t, coordinator)
        if not start and not follow_on:  # D162: draining: integrate, start nothing
            return
        ok, detail = self.health()
        if not ok:
            if self.hold != detail:
                self.store.event(None, "dispatch_held", {"health": detail})
            self.hold = detail
            return
        self.hold = None
        tasks = self.store.tasks()
        # Reviews first (they unblock integration), then escalated tasks, then DAG order.
        manager_waiting = False
        for t in tasks:
            if t["state"] != "review" or t["id"] in self.inflight:
                continue
            if self.gate_units and not self._checked(t):
                self.eligible.setdefault((t["id"], "check"), time.time())
                if self.used["gate"] < self.capacity["gate"]:
                    self._launch("check", t, GATE, "gate")
                continue
            route = self.route(t["id"])
            implementer = self._implementer(t["id"], t["generation"]) or t["owner"]
            peer_rejections = self._peer_rejections(t["id"])
            stage = review_stage(self.review_policy, self._approved_stages(t), peer_rejections)
            if stage is None:  # every stage approved this candidate (a restart in between)
                stage = MANAGER_STAGE
            if stage == PEER_STAGE:
                reviewer, eligible = self._peer_reviewer(t, implementer, route)
                if not eligible:  # no coding agent may review it: the manager does
                    stage = MANAGER_STAGE
                    self.store.event(t["id"], "peer_review_unavailable", {
                        "implementer": implementer})
                else:
                    self.eligible.setdefault((t["id"], "review"), time.time())
                    if (reviewer is None or self.used["worker"] >= self.capacity["worker"]
                            or not self._admits("worker")):
                        continue  # a peer becomes free later
                    self.review_final[t["id"]] = final_stage(self.review_policy, PEER_STAGE,
                                                             peer_rejections)
                    self._launch("review", t, reviewer, "worker")
                    if not start:
                        self.store.event(t["id"], "review_started_in_drain", {})
                    continue
            if (peer_rejections >= self.review_policy.escalate_after
                    and self.review_policy.policy != "manager"
                    and (t["id"], t["generation"]) not in self._escalated):
                self._escalated.add((t["id"], t["generation"]))
                self.store.event(t["id"], "review_escalated", {"peer_rejections": peer_rejections,
                                                               "generation": t["generation"]})
            self.review_final[t["id"]] = True
            if implementer in WORKERS:
                # Either 27B manager is an independent gate for worker output: prefer the
                # owning manager, fall back to the other one when the owner is busy.
                reviewer = route["manager"]
                other = other_manager(reviewer)
                if reviewer in self.busy and other not in self.busy:
                    reviewer = other
            else:
                author = implementer if implementer in MANAGERS else route["manager"]
                reviewer = other_manager(author)
            self.eligible.setdefault((t["id"], "review"), time.time())
            if reviewer in self.busy or self.used["manager"] >= self.capacity["manager"]:
                continue
            if not self._admits("manager"):
                waited = time.time() - self.eligible[(t["id"], "review")]
                if self.review_wait_limit is None or waited < self.review_wait_limit:
                    manager_waiting = manager_waiting or self._drain_helps()
                    continue
                # D110: a review that waited this long behind 27B implementation units runs
                # as an extra 27B decoder (still within the manager slots): reviews are short
                # and integration waits on them (live: 76 minutes behind one implementation)
                self.store.event(t["id"], "review_admitted_over_budget",
                                 {"waited_s": round(waited, 1)})  # fmt: skip
            self._launch("review", t, reviewer, "manager")
            if not start:
                self.store.event(t["id"], "review_started_in_drain", {})
        if not start:  # D175: in the drain only checks and reviews of submitted work start
            return
        ready = [t for t in tasks if t["state"] == "ready" and t["id"] not in self.inflight]
        ready.sort(key=lambda t: -self.route(t["id"])["escalations"])
        for t in ready:
            deps = self._deps(t["id"])
            if any(d in ("blocked", "rejected") for d in deps):
                self.store.claim(t["id"], "scheduler")  # records the dependency block
                continue
            if any(d != "integrated" for d in deps):
                continue
            route = self.route(t["id"])
            if route["cross_check"] and not route["cross_checked"]:
                self._cross_check(t)
                route = self.route(t["id"])
                if self.store.task(t["id"])["state"] != "ready":
                    continue
            self.eligible.setdefault((t["id"], "implement"), time.time())
            if self._prerequisites_added(t):
                continue  # D155: now ordered after an open sibling; waits, uncharged
            if self._settled_on_main(t):
                continue
            if self.attempt_check is not None:
                key = (t["id"], t["generation"])
                if key not in self._attempt_checked:
                    try:
                        self._attempt_checked[key] = list(self.attempt_check(t) or ())
                    except Exception as exc:  # a check that cannot run blocks nothing
                        self._attempt_checked[key] = []
                        self.store.event(t["id"], "attempt_check_failed",
                                         {"error": f"{type(exc).__name__}: {exc}"[:300]})
                problems = self._attempt_checked[key]
                if problems and self.store.block(t["id"], t["generation"],
                                                 "; ".join(problems)[:1500]):  # fmt: skip
                    continue  # D112: the next attempt cannot succeed: blocked with the reason
            if self.store.claim_blocked(t["id"]):
                continue  # an in-flight task owns overlapping paths: wait, do not spin
            if route["tier"] == "worker":
                if not self._worker_package_fits(t):
                    continue  # escalated to the manager tier before any worker attempt
                agent = self._idle_worker(t["id"])
                if agent is None or self.used["worker"] >= self.capacity["worker"]:
                    continue
            else:
                agent = route["manager"]
                if agent in self.busy or self.used["manager"] >= self.capacity["manager"]:
                    continue
            slot = self._slot(agent)
            if slot == "worker" and self.drain and manager_waiting:
                continue
            if not self._admits(slot):
                manager_waiting = manager_waiting or (slot == "manager" and self._drain_helps())
                continue
            self._launch("implement", self.store.task(t["id"]), agent, route["tier"])
        if self.drain and manager_waiting != self.draining:
            self.draining = manager_waiting
            self.store.event(None, "drain_started" if manager_waiting else "drain_ended",
                             {"load": dict(self.used)})  # fmt: skip

    def _prerequisites_added(self, task) -> bool:
        """D155: ask ``prerequisite_check(task)`` -> [(key, evidence)] once per task
        generation and number of integrated tasks (main only moves by integrations), and
        order the task after each open prerequisite found. True when an edge was added."""
        if self.prerequisite_check is None:
            return False
        integrated = self.store.db.execute(
            "SELECT COUNT(*) AS n FROM tasks WHERE state='integrated'").fetchone()["n"]
        key = (task["id"], task["generation"], integrated)
        if key in self._prerequisites_checked:
            return False
        self._prerequisites_checked.add(key)
        try:
            found = list(self.prerequisite_check(task) or ())
        except Exception as exc:  # a check that cannot run orders nothing
            self.store.event(task["id"], "prerequisite_check_failed",
                             {"error": f"{type(exc).__name__}: {exc}"[:300]})  # fmt: skip
            return False
        added = [(k, ev) for k, ev in found if self.store.add_dependency(task["id"], k, ev)]
        if added and self.prerequisite_added is not None:
            try:
                self.prerequisite_added(task, added)
            except Exception as exc:  # the edge stands; only its record elsewhere failed
                self.store.event(task["id"], "prerequisite_record_failed",
                                 {"error": f"{type(exc).__name__}: {exc}"[:300]})  # fmt: skip
        return bool(added)

    def _settled_on_main(self, task) -> bool:
        """D126: live 2026-11-15, another repair fixed a task's defect line for line; the task's
        approved candidate was refused at integration and its next 27B attempt found the
        tests passing on main, could not submit "nothing" and wandered for 51 minutes. After
        an integration conflict, the task's acceptance tests are run on main first; if they
        pass, the task is settled without an attempt."""
        key = (task["id"], task["generation"])
        if self.satisfied_check is None or key in self._satisfied_checked:
            return False
        feedback = json.loads(task["feedback"] or "[]")
        if not feedback or not str(feedback[-1]).startswith("Integration conflict"):
            return False
        self._satisfied_checked.add(key)
        try:
            found = self.satisfied_check(task)
        except Exception as exc:  # a check that cannot run settles nothing
            self.store.event(task["id"], "satisfied_check_failed",
                             {"error": f"{type(exc).__name__}: {exc}"[:300]})
            return False
        return bool(found) and self.store.settle_satisfied(
            task["id"], task["generation"], found["head"], found.get("evidence", ""))

    def _drain_mailboxes(self):
        """Deliver and acknowledge queued messages: the durable delegation record."""
        for name in MODEL_OF:
            while (got := self.agents.receive(name)) is not None:
                message, token = got
                self.agents.ack(message["id"], token)

    def _take_done(self):
        with self.lock:
            items, self.done = self.done, []
        for item in items:
            self._finish(*item)

    def run(self, max_seconds=3600, drain_seconds=3600):
        """Dispatch for ``max_seconds`` (the soft deadline), then (D162) start nothing new and
        let the units in flight finish for at most ``drain_seconds`` more. Units still running
        at that hard limit are cut: the next start records them as ``deadline_cut``
        interruptions (uncharged, like operator stops) and resumes them from their
        transcripts. Live 2026-11-17: a 47-minute 27B session started 13 minutes before the
        deadline and the run ended 88 minutes late. The default drain (an hour) is the old
        behaviour of callers that do not pass one (they joined their units for up to 3,600 s)."""
        if not 1 <= max_seconds <= 4 * 3600:
            raise ValueError("scheduler runs are bounded to at most 4 hours")
        if not 0 <= drain_seconds <= 2 * 3600:
            raise ValueError("a scheduler drain is bounded to at most 2 hours")
        deadline = time.monotonic() + max_seconds
        hard = deadline + drain_seconds
        draining, cut, waiting_since, pool_drain = False, False, None, False
        self.busy, self.inflight, self.eligible, self.threads = set(), {}, {}, []
        self.gate_started = {}
        self.used = {"manager": 0, "worker": 0, "gate": 0}
        self.done, self.hold = [], None
        self.stats = {"integrated": 0, "conflicts": 0, "rebased": 0}
        coordinator = Coordinator(self.root, self.repo, _Unused("scheduler/integrator"),
                                  _Unused("scheduler/none"), self.sandbox_factory())  # fmt: skip
        coordinator.integrator.recover()
        self.store.recover(restart=True, cause=consume_stop_marker(self.root))
        with self.store.transaction():
            interrupted = list(
                self.store.db.execute("SELECT id FROM assignments WHERE ended IS NULL")
            )
            self.store.db.execute(
                "UPDATE assignments SET ended=?, outcome='interrupted' WHERE ended IS NULL",
                (time.time(),),
            )
            self.store.event(None, "scheduler_started", {
                "capacity": self.capacity, "interrupted_assignments": len(interrupted),
                "delegate_bounded": self.delegate_bounded})  # fmt: skip
        reason = "complete"
        try:
            while True:
                self._take_done()
                if self.stop_file.exists() or self.stop_event.is_set():
                    reason = "stopped"
                    break
                now = time.monotonic()
                if not draining and self.drain_signal is not None and self.drain_signal():
                    reason, draining, pool_drain = "pool_drain", True, True
                    hard = min(hard, now + POOL_DRAIN_SECONDS)
                    self.store.event(None, "dispatch_stopped", {
                        "in_flight": sorted(f"{kind}:{agent}" for _a, kind, agent
                                            in self.inflight.values()),
                        "why": "pool drain"})  # fmt: skip
                if now >= deadline and not draining:
                    reason, draining = "deadline", True
                    self.store.event(None, "dispatch_stopped", {
                        "in_flight": sorted(f"{kind}:{agent}" for _a, kind, agent
                                            in self.inflight.values()),
                        "drain_seconds": drain_seconds})  # fmt: skip
                # D175: while enough of the drain is left, the check and review of work already
                # submitted may still start (never new implementation): live 2026-11-18 a 27B
                # submission at 09:35 waited in review while 44 minutes of drain went unused
                follow_on = (draining and not pool_drain
                             and hard - now >= self.drain_review_seconds)
                pending = follow_on and self._follow_on_pending()
                if pending:
                    waiting_since = waiting_since or now
                else:
                    waiting_since = None
                if draining and ((not self.inflight and not (
                        pending and now - waiting_since < self.follow_on_wait)) or now >= hard):
                    if self.inflight:
                        cut = True
                        reason = "deadline_cut"
                        write_stop_marker(self.root, None, "deadline_cut")
                    break
                self.store.recover()  # expired leases (e.g. a hung holder) become ready again
                self._dispatch(coordinator, start=not draining, follow_on=follow_on)
                self._drain_mailboxes()
                self._take_done()
                states = {t["state"] for t in self.store.tasks()}
                if not self.inflight and states <= {"integrated", "blocked"}:
                    break
                time.sleep(self.poll)
        finally:
            # In-flight units finish within their adapter budgets; nothing new starts. After a
            # deadline cut (D162) nothing is awaited: the process ends and they resume later.
            for thread in self.threads:
                thread.join(timeout=0 if cut else 3600)
            self._take_done()
            self._drain_mailboxes()
            self.curate_memory()
            self.store.event(None, "scheduler_finished", {"reason": reason, **self.stats})
            coordinator.store.close()
        summary = metrics(self.store)
        summary["reason"] = reason
        return summary

    def curate_memory(self, limit=10):
        """Elephant principle (EGM evaluation): each manager's long-term memory is curated
        from durable records (never from transcripts). Every entry cites its event seq."""
        events = list(self.store.db.execute(
            "SELECT e.seq, e.kind, e.data, t.key, r.manager FROM events e "
            "JOIN tasks t ON t.id=e.task_id JOIN routes r ON r.task_id=e.task_id "
            "WHERE e.kind IN ('rejected','escalated','worker_disagreement','integrated',"
            "'cross_check_agreed','cancelled') ORDER BY e.seq"))  # fmt: skip
        for manager in MANAGERS:
            mine = [e for e in events if e["manager"] == manager]
            integrated = {e["key"] for e in mine if e["kind"] == "integrated"}

            def entries(kind, field=None, mine=mine):
                out = []
                for e in mine:
                    if e["kind"] == kind:
                        data = json.loads(e["data"])
                        detail = data.get(field) if field else None
                        if isinstance(detail, list):
                            detail = " | ".join(map(str, detail))
                        out.append({"task": e["key"], "event_seq": e["seq"],
                                    "detail": str(detail)[:400] if detail else None})  # fmt: skip
                return out[-limit:]

            memory = {
                "failed_attempts": entries("rejected", "feedback"),
                "escalations": entries("escalated", "reason"),
                "unresolved_disagreements": [
                    d
                    for d in entries("worker_disagreement", "label")
                    if d["task"] not in integrated
                ],
                "integrated_tasks": sorted(integrated),
            }
            for key, value in memory.items():
                self.agents.remember(manager, key, value)
            self.store.record_memory(manager, memory)  # versioned; new version only on change

    def close(self):
        self.store.close()
        self.maps.close()


def metrics(store: Store):
    """Throughput, queueing and failure metrics from durable records."""
    rows = list(store.db.execute("SELECT * FROM assignments WHERE ended IS NOT NULL"))
    groups = {}
    for r in rows:
        key = f"{r['kind']}/{r['tier']}"
        g = groups.setdefault(key, {"n": 0, "busy_s": 0.0, "wait_s": 0.0, "outcomes": {}})
        g["n"] += 1
        g["busy_s"] += r["ended"] - r["started"]
        g["wait_s"] += r["started"] - r["eligible"]
        g["outcomes"][r["outcome"]] = g["outcomes"].get(r["outcome"], 0) + 1
    for g in groups.values():
        g["busy_s"], g["wait_s"] = round(g["busy_s"], 1), round(g["wait_s"], 1)
        g["mean_busy_s"] = round(g["busy_s"] / g["n"], 1)
    tasks = store.tasks()
    routes = list(store.db.execute("SELECT * FROM routes"))
    events = list(store.db.execute("SELECT kind, time FROM events ORDER BY seq"))
    integrated = [e["time"] for e in events if e["kind"] == "integrated"]
    start = next((e["time"] for e in events if e["kind"] == "scheduler_started"), None)
    span_h = (max(integrated) - start) / 3600 if integrated and start else None

    def count(kind):
        return sum(e["kind"] == kind for e in events)

    return {
        "tasks": len(tasks),
        "states": {s: sum(t["state"] == s for t in tasks) for s in {t["state"] for t in tasks}},
        "integrated_per_hour": round(len(integrated) / span_h, 2) if span_h else None,
        "assignments": groups,
        "escalations": sum(r["escalations"] for r in routes),
        "worker_failures": sum(r["worker_failures"] for r in routes),
        "cancelled": sum(r["cancelled"] for r in routes),
        "rejections": count("rejected"),
        "rebases": count("rebased"),
        "disagreements": count("worker_disagreement"),
        "cross_checks_agreed": count("cross_check_agreed"),
        "recoveries": count("worker_recovered"),
        "attempts_total": sum(t["attempts"] for t in tasks),
        "interruptions_total": sum(t["interruptions"] for t in tasks),
    }
