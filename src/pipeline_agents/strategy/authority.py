"""Who may start a Flash Next session, beyond the operator (2026-11-19).

ADR-014 enables Flash for operator-initiated planning only (``models.STRATEGIC_INITIATORS``),
and says that unattended initiation needs the user's separate authorization. That tuple is not
changed. A strategic window started by the session's deterministic supervisor uses the
initiator ``"supervisor"`` and is accepted only while an authorization record exists:

    runs/strategy/authorization.json
    {"initiator": "supervisor", "granted_by": "user", "quote": "<the user's words>",
     "recorded_by": "...", "recorded": <epoch>, "until": <epoch>,
     "max_windows": N, "max_window_seconds": S}

It must name the initiator, quote the user, and expire (at most MAX_DAYS after it was recorded);
a window counts against ``max_windows`` (the windows started are counted from the window
records) and, when the record sets it, against ``max_windows_per_day`` (D209).
``"scheduler"`` stays refused whatever the file says, as do expired, malformed or exhausted
records. Revoking is deleting the file.
"""

import json
import time
from pathlib import Path

from .store import ROOT

AUTHORIZATION = ROOT / "runs" / "strategy" / "authorization.json"
WINDOWS = ROOT / "runs" / "strategy" / "windows"
# D209 (2026-11-21): the user's nine-day campaign grant (2026-11-20 23:45 to 2026-11-29 22:00)
# is one record; the bound on a record's length is raised from 3 to 10 days, and a record may
# also cap the windows started in any 24 hours (``max_windows_per_day``), so that a long grant
# cannot be spent in a burst. Every other check is unchanged.
MAX_DAYS = 10
QUOTE_MIN = 40


def record(path: Path | None = None) -> dict | None:
    try:
        return json.loads(Path(path or AUTHORIZATION).read_text())
    except (OSError, ValueError):
        return None


def windows_started(since: float, windows: Path | None = None, initiator="supervisor") -> int:
    n = 0
    for f in Path(windows or WINDOWS).glob("*/window.json"):
        try:
            w = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if w.get("initiator") == initiator and float(w.get("started", 0)) >= since:
            n += 1
    return n


def problem(initiator: str, now=None, path: Path | None = None, windows: Path | None = None,
            count=True):
    """None when ``initiator`` may start a strategic session now, else why not. ``count``:
    also check the window cap (the window's admission does; the runtime, started inside an
    admitted window whose record already exists, checks only the record and its expiry)."""
    if initiator == "operator":
        return None
    if initiator != "supervisor":
        return f"strategic sessions initiated by {initiator!r} are not authorized (ADR-014)"
    now = time.time() if now is None else now
    auth = record(path)
    if auth is None:
        return "no supervisor authorization recorded (runs/strategy/authorization.json)"
    if auth.get("initiator") != "supervisor" or auth.get("granted_by") != "user":
        return "the authorization does not name the supervisor as granted by the user"
    if len(str(auth.get("quote", "")).strip()) < QUOTE_MIN:
        return "the authorization does not quote the user"
    try:
        until, recorded = float(auth["until"]), float(auth["recorded"])
    except (KeyError, TypeError, ValueError):
        return "the authorization has no expiry"
    if until - recorded > MAX_DAYS * 86400:
        return f"the authorization exceeds {MAX_DAYS} days"
    if now >= until:
        return "the supervisor authorization has expired"
    cap = int(auth.get("max_windows", 0))
    if count and windows_started(recorded, windows) >= cap:
        return f"the authorization's {cap} supervisor-initiated windows are used"
    daily = auth.get("max_windows_per_day")
    if count and daily is not None and windows_started(max(recorded, now - 86400),
                                                       windows) >= int(daily):  # fmt: skip
        return f"the authorization's {int(daily)} windows per 24 hours are used"
    return None


def window_seconds(path: Path | None = None, default=3300) -> int:
    auth = record(path) or {}
    return int(min(float(auth.get("max_window_seconds", default)), default))
