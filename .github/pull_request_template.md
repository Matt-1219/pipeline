## What and why

## Guarantees
- [ ] No safety limit lowered, no gate skipped, no hidden test exposed to a model
- [ ] New loops/retries/waits are bounded and record their outcome
- [ ] State changes are durable and recoverable

## Evidence
- [ ] `ruff check src tests` and `pytest -m "not live"` pass
- [ ] Simulated vs live evidence is stated (live: models and hardware)
- [ ] If prompts or model context changed: how it was evaluated
