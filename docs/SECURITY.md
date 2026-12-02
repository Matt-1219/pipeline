# Security model

Pipeline runs code written by language models. This document states what is isolated, what is
trusted, and what is your responsibility. Report vulnerabilities as described in
[../SECURITY.md](../SECURITY.md).

## Trust boundaries

| Component | Trusted? | Why |
|---|---|---|
| Deterministic core (coordinator, scheduler, gate, integrator, stores) | yes | Python code in this repository; owns all state transitions |
| Model output (plans, code, tests, reviews, messages, tool arguments) | **no** | parsed and validated; never executed on the host; never trusted as a test result |
| Target repository contents | **no** | analysed as text, built and tested only inside containers |
| Research documents (PDFs etc.) | **no** | parsed in resource-limited subprocesses (`pdftotext`, `pdftoppm`) |
| Inference servers you configure as external endpoints | yours | outside the platform's guards |
| An external operator agent (`campaign.operator_tick_command`) | yours | runs with whatever permissions you give its command |

## Where model-written code runs

All execution of model-written or target code (target test suites, planned tests, fault probes,
premise checks, the strategic planner's `try_code`, acceptance checks) happens in Docker
containers started with:

- `--network none` (no network at all)
- `--read-only` root filesystem; `/tmp` as a size-limited `tmpfs` (`noexec` for acceptance checks)
- `--user 1000:1000`, `--cap-drop ALL`, `--security-opt no-new-privileges`
- `--pids-limit`, `--memory` = `--memory-swap` (no swap), `--cpus`, a data `ulimit`
- an in-container `timeout -s KILL` in addition to the host-side timeout
- the workspace mounted read-only where possible; a per-run copy otherwise

Limits are part of the run root's `profile` (memory, tmpfs, pids, time). Docker itself is the
isolation boundary: anyone who can start containers on the host is effectively root, and a
container escape in Docker or the kernel is out of scope for Pipeline. Use rootless Docker or a
dedicated VM if that matters to you.

## Filesystem access

- Models never receive host paths to write. Coding agents edit **virtual workspaces** through
  an edit protocol (view, search, edit, create, rename) restricted to their claimed scope; the
  driver materializes changes in its own checkouts.
- Target repositories are cloned bare into `runs/<root>/repo.git`; your original repository is
  never written to. Only the integrator advances the clone's `main`.
- Managers and reviewers read repositories through Git objects only (no working tree, budgeted,
  audited).
- Model files are opened read-only and verified against pinned SHA-256 digests before serving.
- A target repository that contains this harness is refused (`init` and every `run`): agents
  cannot modify their own orchestration.

## Network access

- Platform-owned inference servers bind to `127.0.0.1` only and require a random API key
  (`runs/pool/api-key`, mode 0600); readiness is refused unless both are verified (401 without
  the key).
- The chat client refuses non-loopback endpoints unless `pool.mode = "external"` **and**
  `pool.allow_remote = true` **and** the URL is `https`.
- Nothing in the platform downloads anything at run time. Containers have no network.
- Docker builds (`sandbox/engineering/Dockerfile`) use the network at build time only.

## Execution controls

- Every model call is bounded (time, tokens, retries with backoff and a failure cap).
- Every task is bounded (attempts, interruptions, replans, operator grants), and nothing is
  ever reset to manufacture a pass.
- Processes stop gracefully on SIGTERM / STOP files and are restarted only within bounds
  (supervisor crash-loop detection, campaign circuit breaker).
- The memory governor and pool guard stop inference before the host runs out of memory
  (floor, swap growth, kernel OOM kills).
- The strategic planner starts only when an operator starts it, unless you add `"scheduler"`
  to `strategic.initiators` **and** record an expiring authorization.

## Hidden-test isolation

Tests below the holdout marker of a goal are never placed in any model context. `driver
verify` runs them on `main`; `driver audit-holdout ROOT` scans every recorded prompt, tool
result and transcript for hidden test names and distinctive lines and reports any leak.

## Known limitations

- Isolation depends on Docker; there is no seccomp/AppArmor profile beyond Docker's defaults.
- The external endpoint mode has no memory guard, hash pin or API-key enforcement for servers
  you run; remote endpoints send your code to that provider.
- Prompt injection: target repositories and documents can contain text that tries to steer
  models. The platform's defence is structural (models cannot integrate, execute on the host,
  see hidden tests, or approve their own work), not textual filtering. A model can still be
  steered into writing poor or malicious code inside the sandbox; the gate, independent review
  and your own review of `main` before using it are the controls.
- The integrated result is code written by models. Review it before you run it outside the
  sandbox.
- The optional external operator agent (`operator_tick_command`) is outside every control
  above; it is disabled by default.
- Single-host design: state is local SQLite and Git; there is no authentication layer for
  multi-user access. Do not expose the home directory or the pool ports.
