"""Pool leases (D204, 2026-11-21): model work and a pool stop can no longer cross.

Live 2026-11-20 03:30: the session saw every root's heartbeat ``idle``, started a strategic window
and stopped the 27B pool; a driver had just begun planning ``tinydb-group-by``, its planner got
"connection refused" and the queue recorded the goal as failed for good. Nothing told the driver
that the pool was about to go, and nothing told the session that model work had started.

The protocol, between processes on one host (files under the pool state directory):

- **Lease.** Work that needs the pool (planning, a replan, a goal review, a scheduler pass) runs
  inside ``lease(pool_state, what)``: a file ``leases/<pid>-<hex>.json`` held under an exclusive
  ``flock`` for as long as the work runs. A dead holder's lock is released by the kernel, so a
  stale file is recognised (its lock can be taken) and removed.
- **Drain.** Whoever stops the pool on purpose (a strategic window, a reading block, a rotation)
  first writes ``DRAINING``, then waits until no live lease remains. ``lease`` refuses to start
  while ``DRAINING`` exists (``PoolDraining``).
- **Ordering.** The leaseholder creates its lease and *then* checks ``DRAINING``; the drainer
  writes ``DRAINING`` and *then* lists leases. Whichever acts second sees the other: either the
  work backs off before using the pool, or the drainer waits for it.

A refused lease is not a failure of the work: the caller treats it as "the pool is not
available" (a driver exits 76, its supervision waits for the next pool).
"""

import contextlib
import fcntl
import json
import os
import secrets
import time
from pathlib import Path

DRAINING = "DRAINING"
LEASES = "leases"
NASCENT = 10.0  # seconds: an unlocked lease file this young may be about to be locked


class PoolDraining(RuntimeError):
    """The pool is being drained for a planned stop: start no model work now."""


def _leases(pool_state: Path) -> Path:
    return Path(pool_state) / LEASES


def draining(pool_state: Path) -> dict | None:
    path = Path(pool_state) / DRAINING
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {"reason": "unreadable drain record"}  # present: refuse, fail safe


def begin_drain(pool_state: Path, reason: str) -> dict:
    Path(pool_state).mkdir(parents=True, exist_ok=True)
    record = {"reason": str(reason)[:300], "since": time.time(), "by": os.getpid()}
    tmp = Path(pool_state) / f".{DRAINING}.{os.getpid()}"
    tmp.write_text(json.dumps(record))
    os.replace(tmp, Path(pool_state) / DRAINING)
    return record


def end_drain(pool_state: Path):
    with contextlib.suppress(FileNotFoundError):
        (Path(pool_state) / DRAINING).unlink()


def active(pool_state: Path) -> list[dict]:
    """Live leases (their holder still holds the lock); stale files are removed."""
    out = []
    folder = _leases(pool_state)
    if not folder.is_dir():
        return out
    for path in sorted(folder.glob("*.json")):
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            continue
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                try:
                    out.append(json.loads(path.read_text() or "{}"))
                except (OSError, ValueError):
                    out.append({"file": path.name})
                continue
            # we got the lock: nobody holds it now. A file created moments ago may belong to a
            # holder between its O_EXCL create and its flock: live until NASCENT seconds old
            # (a drainer is still safe, since that holder checks DRAINING after locking).
            # A holder writes its record right after locking, so only an EMPTY young file can be
            # nascent; a written file whose lock is free belongs to a dead holder.
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            if info.st_size == 0 and time.time() - info.st_mtime < NASCENT:
                out.append({"file": path.name, "nascent": True})
                continue
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
        finally:
            os.close(fd)
    return out


@contextlib.contextmanager
def lease(pool_state: Path, what: str, root: str = ""):
    """Hold a pool lease for the duration of the block; ``PoolDraining`` if a drain is on."""
    if draining(pool_state) is not None:
        raise PoolDraining(f"the pool is draining ({draining(pool_state).get('reason')}): "
                           f"{what} not started")
    folder = _leases(pool_state)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{os.getpid()}-{secrets.token_hex(4)}.json"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, json.dumps({"pid": os.getpid(), "what": str(what)[:200], "root": root,
                                 "since": time.time()}).encode())  # fmt: skip
        if draining(pool_state) is not None:  # the ordering rule: check after creating
            raise PoolDraining(f"the pool began draining: {what} not started")
        yield path
    finally:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        os.close(fd)


def wait_drained(pool_state: Path, timeout: float, poll: float = 5.0,
                 sleep=time.sleep) -> list[dict]:
    """Wait until no live lease remains (at most ``timeout`` s); the leases still live."""
    deadline = time.monotonic() + timeout
    while True:
        live = active(pool_state)
        if not live or time.monotonic() >= deadline:
            return live
        sleep(poll)
