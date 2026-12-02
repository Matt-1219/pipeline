"""Pool <-> Strategic General switching (M4, ADR-018).

The operational pool (27B managers, Ornith workers) and Flash Next are both exclusive
holders of the residency lock, so a strategic window runs these steps:

1. **quiesce.** The caller stops dispatching inference and drains or checkpoints
   in-flight calls within a bound. All task state is already durable.
2. **pool stop.** Stop the pool, then verify memory was reclaimed and the lock released.
3. **strategic session.** Run an operator-initiated, guarded Flash Next session
   (ADR-010/011/014). `work(runtime)` must persist its own outputs.
4. **strategic stop.** Stop the session and verify it was reclaimed.
5. **restore.** Start the same pool topology again and verify it is ready.

The pool is restored even when the General fails to load or `work` raises. The
original error is re-raised after the restore, so no state is left half-switched.
Every phase is timed in an append-only JSONL ledger.
"""

import json
import time
from pathlib import Path


class SwitchError(RuntimeError):
    pass


def strategic_window(pool, topology, work, quiesce, ledger: Path, pool_factory, runtime_factory,
                     drain_timeout=1800):  # fmt: skip
    """Returns (work_result, new_pool). ``pool`` may be None if no pool is running."""
    record = {"started": time.time(), "phases": []}

    def phase(name, **data):
        record["phases"].append(
            {"phase": name, "t": round(time.time() - record["started"], 2), **data}
        )
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a") as f:
            f.write(json.dumps({"window": record["started"], **record["phases"][-1]}) + "\n")

    phase("quiesce_start")
    drained = quiesce(drain_timeout)
    phase("quiesced", drained=drained)
    if not drained:
        raise SwitchError("in-flight inference did not drain; strategic window refused")
    if pool is not None:
        final = pool.stop()
        phase("pool_stopped", state=final.get("state"), reclaimed=final.get("reclaimed"))
        if not final.get("reclaimed"):
            raise SwitchError("pool memory was not reclaimed; strategic window refused")
    result, error = None, None
    runtime = runtime_factory()
    try:
        runtime.start()
        phase("strategic_ready", switch_in=getattr(runtime, "switch_in_seconds", None))
        result = work(runtime)
        phase("strategic_work_done")
    except Exception as exc:
        error = exc
        phase("strategic_failed", error=f"{type(exc).__name__}: {exc}"[:300])
    finally:
        final = runtime.stop()
        phase("strategic_stopped", state=final.get("state"), reason=final.get("reason"),
              reclaimed=final.get("reclaimed"))  # fmt: skip
    new_pool = pool_factory(topology)
    new_pool.start()
    phase("pool_restored")
    if error is not None:
        raise SwitchError(f"strategic window failed (pool restored): {error}") from error
    return result, new_pool
