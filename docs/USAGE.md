# Usage

Every command runs in `$PIPELINE_HOME`. `pipeline driver …` is the engineering driver
(`python -m pipeline_agents.engineering.driver …` is equivalent when run from the home directory).

## 1. Prepare

```bash
pip install -e ".[dev]"                                  # Python 3.12+
docker build -t pipeline-eng-sandbox:1 sandbox/engineering  # sandbox for target test runs
export PIPELINE_HOME=~/pipeline-home                           # durable state goes here
cp configs/full-scale.toml $PIPELINE_HOME/pipeline.toml        # or small.toml; then edit
pipeline doctor                                             # runtime, model files, image, memory
```

Models: pull them with Ollama (the pool reads its blobs read-only) or download GGUF files and
pin them with `path` + `sha256` (see [CONFIGURATION.md](CONFIGURATION.md)). Build llama.cpp
(`llama-server`, `llama-fit-params`) and point `paths.llama_server` at it.

## 2. Connect a target repository

A run root is one target repository plus a queue of goals:

```bash
pipeline driver init runs/my-lib /path/to/my-lib HEAD '{"layout": {"test_style": "pytest"}}'
```

The driver makes a bare clone (`runs/my-lib/repo.git`); your repository is never written to.
Its protected `main` advances only through the integrator. Overrides (JSON) set the test profile
(`profile`: style, image, args, memory/pids/time limits), layout (`source_roots`, `exclude`,
`test_style`), `sensitive` paths (changes need a second, failure-only review) and
`failure_waivers`. A repository that contains this harness is refused.

Requirements: a Git repository whose tests run with `pytest` (or `unittest`) inside the sandbox
image without network access. Add dependencies your tests need to your own image and set
`profile.image`.

## 3. Assign a development objective

Write a goal (see [`examples/goals/unitconv-temperature.json`](../examples/goals/unitconv-temperature.json)):

```json
{
 "key": "my-feature",
 "title": "One line",
 "description": "What to build, with numbered requirements 1..N stated as observable behaviour.",
 "acceptance": "<pytest source>\n# ==== PLATFORM HOLDOUT: hidden from implementers and reviewers ====\n<hidden tests>",
 "max_items": 3
}
```

Tests above the holdout marker are visible to planners, implementers and reviewers; tests below
it are only run by `verify` (and the gate's comparison) and never enter any model's context.

```bash
pipeline driver goal runs/my-lib my-feature.json
pipeline driver goal-review runs/my-lib my-feature     # optional advisory review (needs the pool)
```

## 4. Run

```bash
pipeline pool start --hours 6                     # start the inference pool and wait for ready
pipeline driver supervise runs/my-lib --seconds 18000 --idle 1 --worker-slots 6
```

`--idle 1` plans queued goals when the driver has nothing else to do. The supervisor restarts a
crashed driver (bounded), waits for the pool, and stops cleanly at its deadline. Or run a whole
unattended window over several roots, which also owns the pool and a resource monitor:

```bash
pipeline driver session --until 06:00 runs/my-lib runs/other-lib
```

## 5. Watch, verify, audit

```bash
pipeline driver status runs/my-lib          # items, tasks, agents, recent events
pipeline driver queue runs/my-lib           # every goal and where it stands
pipeline driver verify runs/my-lib my-feature   # operator acceptance tests incl. holdout on main
pipeline driver audit-holdout runs/my-lib   # did any model ever see a hidden test? (transcripts)
pipeline driver losses runs/my-lib          # where work was lost (read-only)
pipeline driver summary --hours 12          # what happened in the window
git -C runs/my-lib/repo.git log --oneline main   # integrated changes (one receipt each)
```

Bring the result back to your repository yourself (for example
`git fetch runs/my-lib/repo.git main:pipeline-main` and review it).

## 6. When something needs you

| Situation | Command |
|---|---|
| A goal is parked (its automatic recovery is spent) | `pipeline driver resume ROOT KEY --reason R [--instructions T]` (one more bounded replan) |
| Give up a goal / withdraw a wrong goal | `pipeline driver abandon ROOT KEY --reason R` / `pipeline driver withdraw ROOT KEY --reason R` |
| A blocked task deserves another attempt | `pipeline driver reopen ROOT TASK --reason R --attempts N` (bounded, recorded) |
| Stop a run | `pipeline driver stop ROOT --reason R` (graceful; recorded, uncharged) |
| Stop the pool | `pipeline pool stop` |

Nothing is reset: attempt counters, main and receipts are never rewound.

## 7. Binding decisions

Decisions bind later work. The operator records one (managers and the strategic planner record
theirs through the platform; coding agents cannot):

```bash
pipeline driver decide runs/my-lib --text "Temperatures below absolute zero raise UnitError" \
    --rationale "physics" --objective my-feature --paths unitconv/core.py \
    --checks decision_tests.py --enforce preserve      # or require
pipeline driver decisions runs/my-lib [--objective my-feature]
pipeline driver revoke runs/my-lib 3 --reason "superseded by the new units policy"
```

Implementers and reviewers see the decisions in scope; the gate runs their `--checks` (pytest
source) on every candidate and rejects one that breaks a decision (`preserve`: passes on the
base, fails on the change; `require`: fails on a change touching the decision's paths), even
when its own tests pass; verification requires them on `main`. A new decision whose checks
contradict an active one is refused unless it names it with `--supersedes ID` (same or higher
authority). Records: `runs/my-lib/decisions.db` (decisions, acknowledgements, compliance,
history).

## 8. Deadlines

A run has a dispatch deadline (`--seconds`), a completion deadline (`--finish-seconds` more)
and a hard deadline five minutes after that. After the dispatch deadline nothing new starts
(no objective, planning round, plan review, replan or retry); work in flight finishes or stops
at its next safe step by the completion deadline, recorded and uncharged, and the next run
resumes it. At the hard deadline the driver stops itself; it also stops itself if its
supervisor dies, so no driver runs on unsupervised.

## 9. Strategic planner (optional)

The strategic planner runs only while the coding pool is stopped (it needs the memory):

```bash
pipeline driver strategy sync runs/my-lib            # architecture registry, plan states, messages
pipeline pool stop
pipeline driver strategy window --initiator operator --trigger "plan the next milestone" runs/my-lib
pipeline driver strategy plans                       # programs > initiatives > milestones > packages
pipeline driver strategy inbox                       # escalations waiting for the planner
```

A window reads the registry and (if configured) the research library, and delegates packages
as goals through the normal pipeline. Unattended sessions start windows only when
`strategic.initiators` contains `"scheduler"` **and** an unexpired authorization is recorded
(`pipeline driver strategy authorize --until HH:MM --windows N --quote "…"`).

## 10. Endurance (optional)

`python -m pipeline_agents.campaign run` keeps one session segment alive across days with a memory
governor, bounded restarts, stall detection, maintenance jobs and a hard deadline; the watchdog
(`python -m pipeline_agents.campaign watchdog`, from cron) restarts the controller. Configure it in
`runs/campaign/campaign.json` (`deadline`, `roots`, `session_args`, …). See
[ARCHITECTURE.md](ARCHITECTURE.md).
