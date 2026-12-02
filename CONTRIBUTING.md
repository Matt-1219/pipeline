# Contributing

Thank you for considering a contribution. Pipeline's value is its guarantees (bounded work,
deterministic acceptance, hidden-test isolation, durable recovery), so changes are held to
those guarantees first.

## Development setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
docker build -t pipeline-eng-sandbox:1 sandbox/engineering   # docker-marked tests need it
export PIPELINE_HOME=$(mktemp -d)                            # keep test state out of the checkout
ruff check src tests
pytest -q -m "not live"
```

## Rules for changes

- **Tests are simulated unless marked.** Unit and integration tests use scripted model
  fixtures. Never present a fixture result as model ability. Tests that call real models are
  marked `live` and never run in CI.
- **Core modules stay framework-free.** Storage, coordinator, scheduler, memory and integration
  must not import an agent framework; frameworks implement `contracts.WorkerAdapter`.
- **Never weaken a guarantee to make something pass.** Do not lower safety limits, skip the
  gate, show hidden tests to a model, trust a model's approval as a test result, or reset
  attempt counters, `main` or receipts.
- **Bounded everything.** New loops, retries and waits need an explicit bound and a recorded
  outcome when the bound is reached.
- **Durable first.** State changes go through the stores (SQLite transactions, atomic JSON,
  Git); a process may die at any line and must recover.
- **One place per concern.** Models and deployment settings come from `config.py`; nothing else
  names a model.
- **Explain why.** Comments state the reason for non-obvious behaviour, ideally with the
  measurement or incident behind it.

## Pull requests

1. Open an issue first for larger changes (new roles, protocol changes, new stores).
2. Keep PRs focused; include tests for the behaviour and for its failure path.
3. CI (ruff + the simulated suite in the sandbox image) must pass.
4. If a change affects what models see, describe the prompt or context change and how it
   was evaluated.

## Reporting security issues

Do not open public issues for vulnerabilities; see [SECURITY.md](SECURITY.md).
