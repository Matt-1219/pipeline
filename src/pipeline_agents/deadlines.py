"""Run deadlines: when new work may begin, when work in flight must stop, when the process ends.

A driver run has three instants on the monotonic clock:

``dispatch_at``
    The dispatch deadline. After it no new work begins: no objective, planning round, plan
    review, premise adjudication, replan, retry or advisory model session.
``finish_at``
    The soft completion deadline. Work already in flight may continue until then, so that it
    reaches a safe boundary (a finished tool call, a written checkpoint, a recorded result).
    A model session still running then ends at its next step boundary with the status
    ``deadline``: it is not charged, nothing is recorded as its result, and the next run resumes
    it from its transcript.
``hard_at``
    The hard safety deadline. A watchdog stops the process even if a model call is in flight;
    interrupted sessions are still resumable from their transcripts.

Between ``dispatch_at`` and ``finish_at`` the run is *winding down*. The deadline of a run is
process-wide (one driver per process): ``active()`` installs it, ``current()`` reads it from
any layer (planner rounds, the tool loop) without passing it through every signature. Without
an active deadline nothing is limited (the operator commands ``driver plan``, ``driver
verify`` run to completion).
"""

from __future__ import annotations

import math
import os
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

DISPATCH, WIND_DOWN, EXPIRED, HARD = "dispatch", "wind_down", "expired", "hard"


class DeadlineReached(RuntimeError):
    """New work was refused, or work in flight was stopped, by the run's deadline."""

    def __init__(self, what: str, phase: str):
        super().__init__(f"{what}: not started, the run is past its dispatch deadline "
                         f"({phase})" if phase != EXPIRED else
                         f"{what}: stopped at the run's completion deadline")
        self.what, self.phase = what, phase


@dataclass(frozen=True)
class Deadline:
    dispatch_at: float
    finish_at: float
    hard_at: float
    clock: Callable[[], float] = field(default=time.monotonic, compare=False)

    def __post_init__(self):
        if not self.dispatch_at <= self.finish_at <= self.hard_at:
            raise ValueError("a deadline needs dispatch <= finish <= hard")

    @classmethod
    def after(cls, dispatch: float, finish: float = 0.0, grace: float = 300.0,
              clock: Callable[[], float] = time.monotonic) -> "Deadline":
        """Dispatch for ``dispatch`` seconds from now, wind down for ``finish`` more, and stop
        hard ``grace`` seconds after that."""
        now = clock()
        return cls(now + max(0.0, dispatch), now + max(0.0, dispatch) + max(0.0, finish),
                   now + max(0.0, dispatch) + max(0.0, finish) + max(0.0, grace), clock)

    def dispatch_left(self) -> float:
        return self.dispatch_at - self.clock()

    def finish_left(self) -> float:
        return self.finish_at - self.clock()

    def hard_left(self) -> float:
        return self.hard_at - self.clock()

    def phase(self) -> str:
        now = self.clock()
        if now < self.dispatch_at:
            return DISPATCH
        if now < self.finish_at:
            return WIND_DOWN
        if now < self.hard_at:
            return EXPIRED
        return HARD

    def may_start(self, needed: float = 0.0) -> bool:
        """New work may begin: the dispatch deadline is at least ``needed`` seconds away."""
        return self.dispatch_left() > max(0.0, needed)

    def bound(self, seconds: float) -> float:
        """``seconds`` limited to the time left before the completion deadline (never < 0)."""
        return max(0.0, min(seconds, self.finish_left()))

    def as_record(self) -> dict:
        """Wall-clock instants, for logs and checkpoints."""
        offset = time.time() - self.clock()
        return {"dispatch_at": round(self.dispatch_at + offset, 1),
                "finish_at": round(self.finish_at + offset, 1),
                "hard_at": round(self.hard_at + offset, 1), "phase": self.phase()}


_LOCK = threading.Lock()
_ACTIVE: Deadline | None = None


def current() -> Deadline | None:
    return _ACTIVE


@contextmanager
def active(deadline: Deadline | None):
    """Install ``deadline`` as the process's run deadline for the block (restored after)."""
    global _ACTIVE
    with _LOCK:
        previous, _ACTIVE = _ACTIVE, deadline
    try:
        yield deadline
    finally:
        with _LOCK:
            _ACTIVE = previous


def may_start(needed: float = 0.0) -> bool:
    d = current()
    return d is None or d.may_start(needed)


def require_start(what: str, needed: float = 0.0) -> None:
    """Raise DeadlineReached unless new work may begin."""
    d = current()
    if d is not None and not d.may_start(needed):
        raise DeadlineReached(what, d.phase())


def finish_left(default: float = math.inf) -> float:
    d = current()
    return default if d is None else d.finish_left()


def hard_left(default: float = math.inf) -> float:
    d = current()
    return default if d is None else d.hard_left()


def finished() -> bool:
    """The completion deadline has passed: sessions in flight stop at their next boundary."""
    d = current()
    return d is not None and d.finish_left() <= 0


class Watchdog:
    """Stops this process when the hard deadline passes, or when the supervising process it was
    started by has gone (an orphaned driver must not run on unsupervised and hold its run
    root). The stop is the platform's ordinary SIGTERM stop: the driver's handler records it
    (``cause``) and in-flight sessions resume from their transcripts in the next run."""

    def __init__(self, deadline: Deadline | None, on_stop: Callable[[str], None],
                 supervisor_pid: int | None = None, poll: float = 5.0,
                 parent: Callable[[], int] = os.getppid,
                 kill: Callable[[], None] | None = None):
        self.deadline, self.on_stop = deadline, on_stop
        self.supervisor_pid, self.poll, self.parent = supervisor_pid, poll, parent
        self.kill = kill or (lambda: os.kill(os.getpid(), signal.SIGTERM))
        self._stop = threading.Event()
        self.fired: str | None = None
        self._thread = threading.Thread(target=self._loop, name="deadline-watchdog",
                                        daemon=True)

    def check(self) -> str | None:
        """The reason to stop now, if any (one check; the thread repeats it)."""
        if self.deadline is not None and self.deadline.hard_left() <= 0:
            return "hard_deadline"
        if self.supervisor_pid and self.parent() != self.supervisor_pid:
            return "supervisor_lost"
        return None

    def fire(self, reason: str):
        if self.fired is not None:
            return
        self.fired = reason
        try:
            self.on_stop(reason)
        finally:
            self.kill()

    def _loop(self):
        while not self._stop.wait(self.poll):
            reason = self.check()
            if reason:
                self.fire(reason)
                return

    def start(self) -> "Watchdog":
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()


def supervisor_pid_from_env() -> int | None:
    try:
        return int(os.environ.get("PIPELINE_SUPERVISOR_PID", "")) or None
    except ValueError:
        return None
