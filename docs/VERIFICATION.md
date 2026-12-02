# Verification status

This page separates three kinds of evidence. Claims elsewhere in the documentation are limited
to what is listed here.

- **Simulated:** automated tests with scripted model fixtures (no inference). They show the
  mechanics, never model ability. They run in CI.
- **Live:** real local models on real hardware, recorded in this repository's extraction
  verification (below).
- **Experimental:** implemented, with simulated tests only.

## Simulated test suite

`pytest -m "not live"` runs the whole suite (914 tests at 0.1.0a1, 6-10 minutes; Docker-marked tests
use the `pipeline-eng-sandbox:1` image). Coverage by capability:

| Capability | Main test files |
|---|---|
| Agent identities, mailboxes with leases and fencing | `test_agents.py`, `test_store.py`, `test_storage_readonly.py` |
| Hierarchical delegation: goal → plan → review → objective → dispatch | `test_engineering_planner.py`, `test_engineering_objectives.py`, `test_goal_queue.py`, `test_prerequisites.py`, `test_successor_objective.py` |
| Strategic planner windows delegating through the pipeline | `test_strategy_window.py`, `test_strategy.py`, `test_decision_compliance.py` |
| Concurrent coding agents, claims, merges, decode admission | `test_scheduler.py`, `test_merge_claims.py`, `test_inheritance_merge.py`, `test_routing.py` |
| Peer channel between coding agents (heterogeneous models) | `test_channel.py` |
| Disputes and adjudication | `test_disputes.py` |
| Escalation (blockers, failed plans, parked objectives → upward messages) | `test_strategy.py`, `test_parking.py`, `test_review_recovery.py` |
| Memory (layered, provenance, exact invalidation; goldfish reviewers) | `test_memory_store.py`, `test_memory_curation.py`, `test_context.py` |
| Sandboxed gate, fault probes, failure-path rules, premises | `test_faultprobe.py`, `test_failurepath.py`, `test_premises.py`, `test_rejectability.py`, `test_test_time_limits.py` |
| Independent verification and hidden-test isolation | `test_holdout_audit.py`, `test_examples.py`, `test_engineering_session.py` |
| Timeouts, bounded retries, checkpoints, recovery | `test_recovery.py`, `test_step_budget.py`, `test_session_salvage.py`, `test_soft_deadline.py`, `test_supervise.py` |
| Flaky-test tracking | `test_driver_status_flaky.py`, `test_flaky_memory_goal.py`, `test_campaign_controller.py` |
| Resources: pool guard, residency, governor, OOM attribution, leases | `test_pool_runtime.py`, `test_residency.py`, `test_governor.py`, `test_oom_attribution.py`, `test_poollease.py`, `test_switching.py` |
| Endurance: sessions, campaign controller, watchdog, monitor | `test_unattended.py`, `test_campaign_controller.py`, `test_monitor.py` |
| Research retrieval and document reading | `test_library_catalog.py`, `test_research_context.py`, `test_proposer.py`, `test_study.py`, `test_math_store.py` |
| Extraction boundaries: configuration, roster/topology from config, external endpoints, self-target refusal, opt-in operator tick | `test_config_boundaries.py`, `test_faultprobe.py` |
| Run deadlines: no planning round, review or replan after the dispatch deadline; sessions stop at the completion deadline and resume uncharged; hard-deadline and lost-supervisor watchdog | `test_deadlines.py` (controlled clock; includes a real killed-supervisor process test) |
| Dependency-aware planning: value dependencies, contradictory tests, goal coverage, waves, dispatch-time ordering (regression on the live unitconv plans) | `test_dependency_planning.py` |
| Binding decisions: authority, scope, supersession, contradiction refusal, gate and verification enforcement | `test_binding_decisions.py` |
| Reciprocal peer review: routing, staged approval, reassignment, re-review evidence, escalation, self-review refusal | `test_peer_review.py` |
| Collective memory end to end: discovery, independent verification, restart, retrieval by another agent, staleness, privacy | `test_memory_end_to_end.py` |
| The scripted model server of `pipeline demo` | `test_demo.py` |

## Deterministic end-to-end demonstration

`pipeline demo` runs the unchanged driver, sessions, gate, review, integrator and verification
with a scripted OpenAI-compatible model server (see the README). Recorded on 2026-12-01 on the
development host: plan approved; `names` and `words` implemented in parallel by two coding
agents; each reviewed first by the other agent (`peer_then_manager`) and then by a manager;
both integrated; goal verified with its hidden holdout (11 tests passed, 9 of 9 acceptance
tests); holdout audit: 0 leaks; about 20 seconds. This shows that the machinery works end to
end; it says nothing about model quality.

## What changed after the live run (2026-12-01), verified by tests only

The live run below predates these changes; none of them has run with real models yet:

- **Deadlines.** The observed limitation (a replan's planning round started after the
  dispatch stop) is corrected: a planning round, premise adjudication, plan review, replan,
  advisory review or final verification no longer starts after the dispatch deadline; such
  work is *deferred* (not counted) and resumed by the next run. `test_deadlines.py` fails on the
  code of the live run and passes now.
- **Planning.** The unitconv plan's missing dependency (a unit symbol one item adds and the
  other's tests use) is now found before review and repaired automatically; the rejected
  replan's uncovered goal tests are found too (`test_dependency_planning.py`, on the plans
  exactly as the live planner produced them).
- **Peer review, binding decisions, memory verification**: new; tests only.

## Live verification of this extraction

Run 2026-11-30 21:30 → 2026-12-01 from a **fresh clone**, a **fresh virtual environment**
(non-editable install), a separate `PIPELINE_HOME`, and **llama.cpp built from upstream source**
(commit 8642541); no file of the original private deployment was used. Hardware: one 128 GB
unified-memory host (NVIDIA GB10). Managed pool: a 27B manager server (2 slots, MTP speculative
decoding), a 9B Ornith server (5 slots) and a 27B coding-agent server (1 slot): six concurrent
coding agents of **two different models** (`worker-2` on the 27B, the others on the 9B). Two
supervised drivers ran the bundled example projects at the same time.

| Capability | Live evidence |
|---|---|
| Installation, configuration, doctor | `pip install`, `pipeline doctor` all ok; pool ready in 45 s (hash-verified, loopback + API key), ~62 GiB projected |
| Hierarchical planning and independent review | 3 goals planned by `manager-engineering`, each plan reviewed and approved by `manager-research` in a fresh context; 4 planned tests checked for wrong premises (`unitconv`) |
| Concurrent coding agents of different models | `slugkit-word-tools`: item `names` by `worker-1` (9B) and item `words` by `worker-2` (27B) implemented **concurrently** (00:23–00:31), both approved and integrated (deterministic rebase check for the second) |
| Independent verification with hidden tests | `slugkit-slugs` integrated, then **failed** verification on 1 hidden test (a real `unique_slug` defect missed by visible tests and review); the objective reopened, was replanned with a repair item, and **verified**. `slugkit-word-tools` **verified**. An independent rerun of all goal tests on `main` in the sandbox: 36 passed |
| Hidden-test isolation | `driver audit-holdout`: 0 leaks over 32 model-facing files per root (22 hidden tests, 51 signatures) |
| Worker → manager escalation | `unitconv` `temperature-dimension`: the 9B worker failed, the item was escalated to the manager tier |
| Clarification and disagreement messages | 3 worker → manager clarifications (answered/resolved) and 1 typed `disagreement` with both positions and evidence, recorded in `strategy.db` |
| Peer channel | 1 `dispute` message posted to the objective's group channel |
| Disputes and adjudication | 2 planned tests amended by fresh-context adjudication (`test_amended`) |
| Bounded retries | per-task attempt bounds reached and recorded (`EXHAUSTED (attempts)`), no reset |
| Operator controls | `withdraw` of a queued goal; `verify`, `queue`, `status`, `audit-holdout` |

Outcome: 2 of 3 goals verified on hidden tests (`slugkit-slugs`, `slugkit-word-tools`). The
third (`unitconv-temperature`) exposed a real planning defect: the planner gave the
parse/format item tests that used temperature units provided only by the other item, without a
dependency between them; the platform recorded the dispute, amendments, escalation and
exhausted attempts instead of accepting broken work. The automatic replan proposed a merged
single-item plan, which the independent plan reviewer **rejected**; a second planning round was
still running when the verification window closed, so this goal ended unverified (not
accepted, nothing broken integrated).

Observed limitation (since corrected, tests only): a planning round of an in-flight replan
started after the driver's dispatch stop (rounds were bounded by count, not by the deadline).

Not exercised live in this run: agent memory (curation ran after every scheduler pass, but it
records review rejections as pitfalls and no review rejected a submission, so the store stayed
empty), research retrieval, the strategic planner, `driver session`, the campaign controller.

## Not verified live in this extraction

- the strategic planner (needs its ~80 GiB model and the pool stopped) — not run, to leave memory to a concurrent session
- the multi-day campaign controller and watchdog (simulated tests only here)
- `driver session` unattended windows (simulated tests only here)
- the small configuration and the external-endpoint mode (experimental)
- research-library retrieval and page reading with real documents and models
- deadline enforcement, dependency analysis, binding decisions, peer review policies and memory
  verification (deterministic tests and the scripted demo only)
