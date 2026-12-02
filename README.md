# Pipeline

**A hierarchical multi-agent software-development harness for local language models.**

> [!WARNING]
> **Pipeline is unfinished, pre-release software (0.1.0a1, alpha).** It is published so others
> can read, run and build on it, not as a finished product. Interfaces, configuration and
> on-disk formats will change without notice. It has been developed and operated on a single
> Linux host, and several capabilities are verified only with scripted (deterministic) models,
> not with real ones. [docs/VERIFICATION.md](docs/VERIFICATION.md) says exactly what has been
> verified live, what only by tests, and what not at all. Review everything it produces
> before you use it.

Pipeline organizes local models the way an engineering organization works: an on-demand
**strategic planner** decides what to build, **regional managers** turn goals into planned,
tested work items and review each other, and up to eight **coding agents** (any mix of models)
implement them concurrently in isolated workspaces and review each other's work.
Deterministic software, not model confidence, decides what is accepted: a sandboxed regression
gate, independent reviewers in fresh contexts, binding decisions with executable compliance
checks, a single integrator with Git receipts, and verification against **hidden acceptance
tests** that no model ever sees.

It was built for long unattended runs on one machine: everything is durable (SQLite + Git),
every model call and task is bounded, every process is restartable, runs respect explicit
dispatch / completion / hard deadlines, and a memory governor keeps the host safe while
several models share it.

## Try it in a minute (no GPU, no model weights)

```bash
git clone <this repository> pipeline && cd pipeline
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
docker build -t pipeline-eng-sandbox:1 sandbox/engineering   # the test sandbox (network-less)
pipeline demo
```

`pipeline demo` runs the **real platform end to end** against a bundled example library, with
a *scripted model server* (an OpenAI-compatible endpoint on loopback) standing in for every
model: a planning session whose plan is validated and independently reviewed, two coding agents
implementing two items in parallel, each agent reviewing the other's work before a manager
does, the sandboxed gate, integration with Git receipts, verification against the goal's
hidden tests, and an audit that no model saw them. It takes about 20 seconds after the image
is built. The scripted answers replay a plan a real 27B planner produced; the demo shows the
machinery, not model capability.

## Why hierarchical?

Small local models are good at bounded, well-specified edits and poor at deciding *what* to
edit, judging their own work, or recovering from a wrong premise. Pipeline gives each concern to
the layer that can carry it:

- **Planning is separated from implementation.** A manager writes items with interface
  contracts and tests that must fail on the base for the right reason. The platform checks the
  plan before any review: dependencies between items (including a *value* one item introduces
  and another's tests use), contradictory tests, goal tests no item covers, cycles. A
  *different* manager then reviews the plan in a fresh context, with the platform's dependency
  analysis, and must run tests before approving.
- **Nobody approves their own work.** Reviews are by managers, by other coding agents, or
  both in stages (`[review] policy`). A reviewer never authored the task; peers prefer another
  model and another region; approvals bind to the exact candidate; rejected work is reassigned
  to another agent, and repeated rejections escalate to a manager.
- **Decisions bind.** Operator, strategic-planner and manager decisions are recorded with
  scope, provenance and optional compliance tests. A change that breaks one is rejected at the
  gate even when its own tests pass; coding agents can only make suggestions.
- **Disagreements have a procedure.** A coding agent can dispute a planned test; a fresh
  adjudicator decides or amends it. Blockers, failed plans and stalled goals become typed
  messages that escalate worker → manager → strategic planner → operator.
- **Memory separates hypotheses from facts.** What agents share is a hypothesis until a
  curator other than its author verifies it; verified knowledge outranks suggestions and is
  marked outdated when the code it describes changes.
- **Hidden tests keep everyone honest.** Goals carry a holdout that only verification runs;
  an audit checks every transcript for leaks.

## How it fits together

```mermaid
flowchart LR
  OP[operator] -->|goal| PM[planner manager]
  SP[strategic planner<br/>on demand] -->|work packages| PM
  PM -->|plan + platform checks| PR[plan-reviewer manager]
  PR -->|approved| OBJ[objective: items, dependencies, waves]
  OBJ --> SCH[scheduler: claims, leases, deadlines]
  SCH --> W1[coding agent, model A]
  SCH --> W2[coding agent, model B]
  W1 <-->|peer channel| W2
  W1 -->|submit| GATE[sandboxed gate: tests, regressions,<br/>binding decisions, fault probes]
  W2 -->|submit| GATE
  GATE --> REV[review: peer and/or manager,<br/>fresh context, never the author]
  REV --> INT[integrator: one authority, Git receipt]
  INT --> MAIN[(protected main)]
  MAIN --> VER[verify: goal tests incl. hidden holdout]
  W1 -.->|ask / blocker / dispute| PM
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Capability | Where (`src/pipeline_agents/`) |
|---|---|
| Goal → plan → objective → verify, dispute adjudication, parking, supervision | `engineering/` |
| Dependency analysis of plans (values, contradictions, coverage, waves) | `engineering/dependencies.py` |
| Binding decisions (authority, scope, supersession, compliance checks) | `engineering/binding.py` |
| Run deadlines (dispatch, completion, hard) and the driver watchdog | `deadlines.py` |
| Review routing (manager, peer, staged), reassignment, escalation | `review_routing.py`, `scheduler.py` |
| Claims, leases, fencing, routing, decode admission | `scheduler.py`, `storage.py` |
| Sandboxed per-test regression gate, fault probes, failure-path rules | `engineering/testrun.py`, `faultprobe.py`, `failurepath.py` |
| Single-authority integration with receipts | `integration.py` |
| Peer channel between coding agents (any models) | `strategy/channel.py` |
| Layered memory with provenance, verification and exact invalidation | `memory/` |
| Strategic planning, research desk, plan hierarchy, escalation inbox | `strategy/` |
| Guarded inference pool (memory admission, hash pins, loopback + key) or external endpoints | `pool_runtime.py`, `pool_host.py` |
| Unattended sessions, multi-day controller, memory governor, watchdog | `engineering/unattended.py`, `campaign/` |
| Research library interfaces: catalog, FTS + semantic retrieval, page reading | `library_catalog.py`, `semantic.py`, `page_vision.py` |
| Configuration (models, hierarchy, pool, review policy, paths) | `config.py`, [docs/CONFIGURATION.md](docs/CONFIGURATION.md) |
| Deterministic end-to-end demonstration | `demo.py` (`pipeline demo`) |

## Running it with real models

Requirements: Linux, Python 3.12+, Git, Docker, and either a llama.cpp build (`llama-server`,
`llama-fit-params`) with GGUF model files and enough GPU/unified memory for your configuration
([hardware](docs/CONFIGURATION.md#hardware-and-supported-configurations)), or OpenAI-compatible
endpoints you run yourself (experimental: `configs/external-endpoints.toml`).

```bash
export PIPELINE_HOME=~/pipeline-home && mkdir -p $PIPELINE_HOME
cp configs/small.toml $PIPELINE_HOME/pipeline.toml   # or full-scale.toml; edit model paths
pipeline doctor                                     # checks runtime, models, image, memory

# a target repository (here the bundled example) and a goal
cp -r examples/projects/unitconv /tmp/unitconv && git -C /tmp/unitconv init -q -b main \
  && git -C /tmp/unitconv add -A && git -C /tmp/unitconv commit -qm init
pipeline driver init runs/unitconv /tmp/unitconv HEAD '{"layout": {"test_style": "pytest"}}'
pipeline driver goal runs/unitconv examples/goals/unitconv-temperature.json

pipeline pool start --hours 6
pipeline driver supervise runs/unitconv --seconds 14400 --idle 1 --worker-slots 6
pipeline driver verify runs/unitconv unitconv-temperature
pipeline driver audit-holdout runs/unitconv
pipeline pool stop
```

More: [docs/USAGE.md](docs/USAGE.md) (connecting repositories, writing goals, recovery,
binding decisions, review policies, strategic windows, endurance runs).

## Configurations

| | Full scale (default) | Small | Demo |
|---|---|---|---|
| Managers | 2 × dense 27B (one server, 2 slots) | 2 × 9B (same model as agents) | scripted |
| Coding agents | 6 concurrent of 8 (9B; any mix) | 2 concurrent | 2, scripted |
| Strategic planner | ~125B MoE, on demand, exclusive | disabled | not used |
| Memory (projected) | ~45 GiB + 25 GiB floor | ~17 GiB + 8 GiB floor | none (CPU, Docker) |
| Verified live | yes (see VERIFICATION) | no | n/a (deterministic) |

Models, counts, contexts, timeouts, memory limits, review policy, paths and policies are all in
one TOML file ([docs/CONFIGURATION.md](docs/CONFIGURATION.md)).

## Security

Model-written code runs only in network-less, read-only, capability-dropped containers;
models never write host paths; inference servers are loopback-only with an API key; the harness
refuses to target its own source. Do not point it at code or goals you do not trust without
reading [docs/SECURITY.md](docs/SECURITY.md) (the model and its limits); report vulnerabilities
as described in [SECURITY.md](SECURITY.md).

## Status and limitations

- **Unfinished.** Expect rough edges, breaking changes and gaps in documentation.
- Linux only; one host; local SQLite/Git state; no multi-user access control.
- Python target repositories with pytest/unittest suites (the code graph, edit protocol and
  fault probes are Python-specific).
- Throughput is bounded by local inference: a small goal takes on the order of hours at full
  scale.
- Results are code written by models: review `main` before using it.
- The deadline enforcement, dependency analysis, binding decisions, peer review policies and
  memory verification added in this release are verified with deterministic tests and the
  scripted demo, **not yet in a live run with real models**. The live results in
  [docs/VERIFICATION.md](docs/VERIFICATION.md) predate them (one of three live goals failed on
  exactly the planning defect the new dependency analysis detects).
- External endpoints and the small configuration are not live-verified.
- Code comments cite design decisions by identifier (`D149`, `ADR-044`) from the original
  development; the decision log itself is not part of this repository.

## Contributing and license

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under the
[Apache License 2.0](LICENSE).
