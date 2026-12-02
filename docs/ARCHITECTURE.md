# Architecture

Pipeline is a deterministic orchestration core with model-driven roles around it. Models propose;
deterministic software decides what is accepted. This document describes the parts, how they
talk to each other, and where state lives.

```
                          ┌──────────────────────────────────────────┐
   operator / cron ──────▶│ campaign controller (endurance, optional) │  memory governor, watchdog,
                          └──────────────────┬───────────────────────┘  segments, maintenance jobs
                                             │ keeps one session alive
                          ┌──────────────────▼───────────────────────┐
                          │ driver session (unattended window)        │  pool lifecycle, supervisors,
                          │  ├─ strategic windows (optional)          │  goal supply, monitor
                          │  └─ one supervisor per run root           │
                          └──────────────────┬───────────────────────┘
       ┌─────────────────────────────────────┼──────────────────────────────────────┐
       │ STRATEGIC PLANNER (on demand, exclusive: the coding pool is drained/stopped)  │
       │  research desk · architecture registry · programs > initiatives > milestones │
       │  > packages · typed upward messages · experiments                             │
       └─────────────────────────────────────┬──────────────────────────────────────┘
                                             │ packages become goals (unchanged pipeline)
     ┌───────────────────────────────────────▼──────────────────────────────────────────┐
     │ ENGINEERING DRIVER (one per run root = one target repository + a queue of goals)  │
     │  goal ──▶ planner manager ──▶ plan reviewer manager ──▶ objective (items, deps,    │
     │           (writes items,       (independent, fresh      planned tests, contracts)  │
     │            tests, contracts)    context, runs tests)                               │
     │                                                                                    │
     │  scheduler: claims · leases · fencing · routing · decode admission · escalation    │
     │     │                    │                            │                            │
     │  ┌──▼─────────┐   ┌──────▼──────┐   peer channel   ┌──▼─────────┐                   │
     │  │ coding     │◀─▶│ coding      │◀──── (questions, ─▶│ coding     │  ... up to 8,     │
     │  │ agent 1    │   │ agent 2     │  findings, interfaces) agent N │  N concurrent    │
     │  │ (model A)  │   │ (model B)   │                   │ (model A)  │                   │
     │  └──┬─────────┘   └──────┬──────┘                   └──┬─────────┘                   │
     │     └── submit ──▶ regression gate (sandboxed tests, fault probes) ──▶ critic review ─┤
     │                    (deterministic)                       (manager, fresh context)   │
     │                                     ──▶ single integrator (Git receipt) ──▶ main    │
     │  verify: operator acceptance tests incl. HIDDEN holdout (never shown to any model) │
     └────────────────────────────────────────────────────────────────────────────────────┘
                                             │ OpenAI-compatible chat completions
     ┌───────────────────────────────────────▼──────────────────────────────────────────┐
     │ INFERENCE POOL (pool host ▶ guard ▶ llama-server × N, loopback + API key)           │
     │  manager server (2 slots) · one server per coding-agent model (1 slot per agent)    │
     │  memory admission from metadata-only projections · floor/swap/OOM guards · hash pins│
     └────────────────────────────────────────────────────────────────────────────────────┘
```

## Roles

| Role | Default model (full scale) | What it does | What it can never do |
|---|---|---|---|
| Strategic planner | ~125B MoE, on demand | Reads the architecture registry and research library, defines programs/initiatives/milestones, delegates **packages** (goals) through the normal pipeline, answers escalations | Integrate code; bypass the pipeline; start itself (operator-initiated unless authorized) |
| Regional managers (≥2) | dense 27B | Plan goals into items with tests and interface contracts; review the other manager's plans; critique implementations; adjudicate disputes; implement complex items | Approve their own plan; see hidden tests |
| Coding agents (1–8) | 9B (any mix of models) | Implement bounded items in isolated workspaces; run tests; talk to peers; ask their manager; report blockers; dispute a planned test | Write outside their claimed scope; integrate; see hidden tests |
| Deterministic gate | — | Runs the target's tests in a network-less container, compares with the base, executes failure paths (fault probes) | — |
| Integrator | — | The only writer of protected `main`; exact-tree checks; durable receipt per task | — |

## Pipeline of one goal

1. **Goal.** The operator (or the strategic planner, or automatic goal generation) records a
   goal: title, description, numbered requirements, and acceptance tests. Tests below the
   holdout marker (`# ==== PLATFORM HOLDOUT ...`) are **hidden**: they are used only by
   verification and never placed in any model context (`driver audit-holdout` checks this from
   the transcripts).
2. **Plan.** The planner manager writes 1–N items with dependencies, interface contracts and
   planned tests. Each is validated deterministically (tests compile, fail on the base for the
   right reason, declared names exist, contracts parse). Planned tests are executed against the
   base to catch wrong premises. The **other** manager reviews the plan in a fresh context and
   must run at least one test before approving.
3. **Dispatch.** The scheduler routes each ready item: bounded items to coding agents, complex
   or critical items to a manager. Claims are exclusive subsets of files, released between
   attempts. Decode admission bounds concurrent streams per model server.
4. **Implement.** A coding agent works in a native tool loop (view, search, references, edit,
   create, rename symbol, run tests, ask manager, peer channel, report blocker, dispute, submit)
   inside its own checked-out workspace. Sessions checkpoint; a retry continues from the best
   draft.
5. **Gate.** The submitted change runs through the per-test regression gate (sandboxed
   container, `--network none`, memory/pids/time limits), operator acceptance tests that
   passed on the base, and **fault probes**: tests are re-run with an exception raised at each
   call line of the changed functions; fail-open handlers and half-applied state are rejected
   before any model sees the change.
6. **Review.** A manager critic, in a fresh context, must answer every probe finding and
   returns an explicit outcome (`verified_correct`, `verified_defective`, `inconclusive`,
   `insufficient_evidence`, `timed_out`). Only `verified_correct` approves. Changes to safety
   machinery get a second, failure-path-only review.
7. **Integrate.** The single integrator merges (three-way when two tasks changed one file and
   the merge verifies), writes a Git receipt, and advances `main`.
8. **Verify.** When all items are integrated, `driver verify` runs the operator's acceptance
   tests, **including the hidden holdout**, on `main`. A failed verification reopens the
   objective.

## Failures, disagreements and timeouts

| Situation | Mechanism |
|---|---|
| Worker fails its attempts | Reassignment to another coding agent, then escalation to the manager tier after `review.worker_attempts` attempts, with the failed candidate and evidence as revision context; attempts stay bounded per task |
| Review rejects a candidate | Findings go back with the task; the next attempt prefers another coding agent; the re-review sees the earlier findings and the author's account; repeated peer rejections escalate to a manager referee (`[review]`) |
| A change contradicts a binding decision | The gate rejects it even when its own tests pass; objective verification requires decisions in scope on `main` (`engineering/binding.py`) |
| Plan has a hidden dependency or contradictory tests | Deterministic plan validation (`engineering/dependencies.py`): value dependencies are repaired as edges, contradictions and uncovered goal tests are returned to the planner before review; adopted plans are ordered again at dispatch |
| Run reaches its deadline | Nothing new starts after the dispatch deadline; planning-side sessions stop at the completion deadline and resume uncharged; the driver stops at the hard deadline or when its supervisor dies (`deadlines.py`) |
| Planned test is wrong | The implementer **disputes** it; a fresh-context manager adjudicates (it can run its own tests) and either upholds it or amends that one test; amendments are validated deterministically |
| Plan reviewer rejects the plan | Bounded re-planning; if no plan is approved, a typed `disagreement` message with both positions escalates to the strategic planner |
| Objective stalls | Bounded replans that inherit the best work; then the objective is **parked** (queue continues), and the operator resumes, abandons or withdraws it |
| Blocker | `report_blocker` becomes a typed `failure` message to the manager and reaches the next replan |
| Model call times out / server dies | Bounded retries with backoff (stateless completions); restarts of crashed servers by the pool guard (bounded); driver crashes restarted by the supervisor (bounded, crash-loop detection) |
| Hanging test | Per-test time limit; the test fails alone |
| Flaky test | Confirmed by reruns before it counts as broken; persistent flaky-test registry in the campaign store |
| Pool must stop (planned) | Pool leases + drain protocol: work never crosses a planned stop |
| Memory pressure | Memory governor levels (normal / warning / critical / emergency) gate dispatch; the pool guard kills servers below the floor |

## Communication

- **Downward:** goals → plans → items with full ten-field assignments (purpose, inputs,
  outputs, interfaces, scope, dependencies, acceptance, failure conditions, reporting,
  escalation); manager instructions; operator specifications reach planners, implementers and
  reviewers.
- **Peer (coding agents, any mix of models):** a durable, bounded channel in `strategy.db`:
  presence (who works on what, which files), messages of kind `question`, `answer`, `finding`,
  `proposal`, `interface`, `review_request`, `handoff`, `dispute`; asynchronous delivery in the
  next tool result; bounds on open questions and exchange length (no loops). Disputes leave the
  channel for adjudication. Model identity does not matter: agents on different models use the
  same channel.
- **Upward:** `ask_manager` (clarification), `report_blocker`, parked objectives and failed
  plans become typed messages with owners and deadlines; unanswered messages escalate
  (worker → manager → strategic planner → operator). Every message ends in one of six terminal
  outcomes.

## Memory

Memory follows two rules: memory is curated from durable records (never from raw transcripts),
and reviewers keep no memory ("goldfish": every review starts from a fresh context, while
planners and implementers draw on curated "elephant" memory).

| Layer | Store | Contents |
|---|---|---|
| Agent memory | `memory.db` (`agent:<name>`) | conventions, tool limits, pitfalls of one agent's role |
| Shared project memory | `memory.db` (`root:<root>`, `module:<root>/<path>`) | verified facts, conventions, decisions, known defects, interface contracts |
| Task memory | `objectives.db` | checkpoints, drafts, transcripts, best-work inheritance |
| Strategic memory | `strategy.db` | architecture registry, plan hierarchy, decisions, messages, experiments |
| Durable identities | `coordination.db` | per-agent memory snapshots, histories, fenced mailboxes |

Every memory entry has provenance and a **basis** (commit and blob hashes of the files it
describes). Invalidation is exact: when a described file changes on `main`, the entry is served
as possibly stale, never as fact. Conflicting entries are shown together; nobody overwrites
another author's entry.

Kinds are kept apart: what a coding agent shares on the peer channel is a **hypothesis** until
a curator other than its author (a manager, the strategic planner, the operator) verifies it
with evidence; only curators record decisions; retrieval ranks relevant entries by authority
(verified first, hypotheses last), and an unverified entry contradicting a verified one is
marked conflicted without demoting it. An agent's own scope is private to it. Binding
decisions themselves are not memory: they live in each run root's `decisions.db`.

## Research retrieval (optional)

Point `paths.research_library` at your own documents (PDF, text, Markdown, notebooks). The
platform builds a read-only catalog (`library.db`: page/paragraph spans, FTS5/BM25), optional
hybrid semantic retrieval with a local embedding model (`semantic.db`), and page-image reading
with vision-capable pool models for formal content (`math.db`; agreement only counts across
model families). Citations are verified by the platform against the library, never trusted
from a model. No documents ship with Pipeline.

## State and processes

All state lives under `$PIPELINE_HOME/runs/` (SQLite with WAL, JSON written atomically, Git):

| Path | Owner |
|---|---|
| `runs/<root>/` | one run root: `repo.git` (bare, protected `main`), `objectives.db`, `coordination.db`, `goals/`, `plans/`, `inference/` transcripts |
| `runs/pool-host/` | pool record, leases, drain marker |
| `runs/pool/` | pool guard sessions, API key, verified-blob cache |
| `runs/strategy/strategy.db` | strategic memory and messages |
| `runs/memory/` | layered agent memory |
| `runs/campaign/` | endurance controller state, governor samples |
| `runs/library/` | research catalog, semantic and equation stores |

Processes: the pool host owns the inference servers (they die with it); drivers run under
supervisors; a session owns a window; the campaign controller (optional) keeps sessions alive
across days. Every process is restartable from durable state; stops are recorded and
uncharged.
