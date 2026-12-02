"""Durable state of the campaign controller (D208): one SQLite database in WAL mode.

Everything the controller must remember across its own restarts, a context reset of Claude, or
a reboot lives here: events, development segments (each a ``driver session``), maintenance jobs
(a small dependency-ordered queue with bounded attempts), incidents, acts (every intervention by
Claude or the operator, so "zero-intervention" claims can be checked), and flaky tests. Writes
are single transactions; jobs are claimed with a conditional UPDATE so that two controllers can
never run the same job.
"""

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, time REAL NOT NULL, kind TEXT NOT NULL,
    data TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS segments(id INTEGER PRIMARY KEY, started REAL NOT NULL,
    until REAL NOT NULL, pid INTEGER, record TEXT, exit INTEGER, ended REAL, reason TEXT,
    commit_id TEXT);
CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY, kind TEXT NOT NULL, argv TEXT NOT NULL,
    exclusive INTEGER NOT NULL DEFAULT 0, deps TEXT NOT NULL DEFAULT '[]',
    state TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 2, not_before REAL NOT NULL DEFAULT 0,
    timeout REAL NOT NULL DEFAULT 7200, pid INTEGER, result TEXT, created REAL NOT NULL,
    updated REAL NOT NULL, note TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS incidents(id INTEGER PRIMARY KEY, time REAL NOT NULL,
    kind TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS acts(id INTEGER PRIMARY KEY, time REAL NOT NULL, who TEXT NOT NULL,
    what TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS flaky_tests(test_id TEXT PRIMARY KEY, first_seen REAL NOT NULL,
    last_seen REAL NOT NULL, count INTEGER NOT NULL DEFAULT 1, last_detail TEXT);
"""

JOB_STATES = ("queued", "running", "done", "failed", "cancelled")


# D237 (live 11-21 15:5x): a 66 GB checkpoint conversion queued beside the live pool churned the
# page cache: swap grew 2.2 GiB, memory PSI "full" reached 5% (avg60), the governor declared an
# emergency and stopped the segment. Conversions need the pool down, whatever the caller asks.
ALWAYS_EXCLUSIVE = ("convert",)

class CampaignStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    # ---- events, incidents, acts

    def event(self, kind: str, /, **data) -> int:
        cur = self.db.execute("INSERT INTO events(time, kind, data) VALUES(?,?,?)",
                              (time.time(), kind, json.dumps(data, default=str)))  # fmt: skip
        return cur.lastrowid

    def events(self, kind=None, since=0.0, limit=1000) -> list[dict]:
        q, args = "SELECT * FROM events WHERE time >= ?", [since]
        if kind:
            q, args = q + " AND kind = ?", [*args, kind]
        rows = self.db.execute(q + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return [dict(r, data=json.loads(r["data"])) for r in reversed(rows)]

    def incident(self, kind: str, /, **detail) -> int:
        self.event("incident", incident=kind, **detail)
        cur = self.db.execute("INSERT INTO incidents(time, kind, detail) VALUES(?,?,?)",
                              (time.time(), kind, json.dumps(detail, default=str)))  # fmt: skip
        return cur.lastrowid

    def incidents(self, since=0.0) -> list[dict]:
        rows = self.db.execute("SELECT * FROM incidents WHERE time >= ? ORDER BY id",
                               (since,)).fetchall()  # fmt: skip
        return [dict(r, detail=json.loads(r["detail"])) for r in rows]

    def act(self, who: str, what: str, detail: str = "") -> int:
        cur = self.db.execute("INSERT INTO acts(time, who, what, detail) VALUES(?,?,?,?)",
                              (time.time(), who, what, detail))  # fmt: skip
        return cur.lastrowid

    def acts(self, since=0.0) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM acts WHERE time >= ? ORDER BY id", (since,)).fetchall()]

    # ---- segments

    def open_segment(self, until: float, pid: int, commit: str = "") -> int:
        cur = self.db.execute("INSERT INTO segments(started, until, pid, commit_id) "
                              "VALUES(?,?,?,?)", (time.time(), until, pid, commit))  # fmt: skip
        return cur.lastrowid

    def set_segment(self, seg_id: int, **fields):
        cols = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE segments SET {cols} WHERE id=?", (*fields.values(), seg_id))

    def current_segment(self) -> dict | None:
        row = self.db.execute("SELECT * FROM segments WHERE ended IS NULL ORDER BY id DESC "
                              "LIMIT 1").fetchone()  # fmt: skip
        return dict(row) if row else None

    def segments(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM segments ORDER BY id")]

    # ---- jobs

    def add_job(self, kind: str, argv: list, exclusive=False, deps=(), max_attempts=2,
                not_before=0.0, timeout=7200.0, note="") -> int:
        now = time.time()
        exclusive = bool(exclusive) or kind in ALWAYS_EXCLUSIVE  # D237
        cur = self.db.execute(
            "INSERT INTO jobs(kind, argv, exclusive, deps, max_attempts, not_before, timeout, "
            "created, updated, note) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (kind, json.dumps(list(argv)), int(bool(exclusive)), json.dumps(list(deps)),
             int(max_attempts), float(not_before), float(timeout), now, now, note))  # fmt: skip
        return cur.lastrowid

    def job(self, job_id: int) -> dict | None:
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._job(row) if row else None

    @staticmethod
    def _job(row) -> dict:
        d = dict(row)
        d["argv"], d["deps"] = json.loads(d["argv"]), json.loads(d["deps"])
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return d

    def jobs(self, states=None) -> list[dict]:
        rows = self.db.execute("SELECT * FROM jobs ORDER BY id").fetchall()
        out = [self._job(r) for r in rows]
        return [j for j in out if states is None or j["state"] in states]

    def ready_jobs(self, now=None, exclusive=None) -> list[dict]:
        """Queued jobs that are due and whose dependencies are done; a job whose dependency
        failed or was cancelled is cancelled (it can never run)."""
        now = time.time() if now is None else now
        jobs = self.jobs()
        by_id = {j["id"]: j for j in jobs}
        out = []
        for j in jobs:
            if j["state"] != "queued" or j["not_before"] > now:
                continue
            states = [by_id[d]["state"] if d in by_id else "missing" for d in j["deps"]]
            if any(s in ("failed", "cancelled", "missing") for s in states):
                self.finish_job(j["id"], "cancelled", {"why": f"dependency states {states}"})
                continue
            if all(s == "done" for s in states) and (
                    exclusive is None or bool(j["exclusive"]) == exclusive):  # fmt: skip
                out.append(j)
        return out

    def claim_job(self, job_id: int, pid: int) -> bool:
        cur = self.db.execute("UPDATE jobs SET state='running', attempts=attempts+1, pid=?, "
                              "updated=? WHERE id=? AND state='queued'",
                              (pid, time.time(), job_id))  # fmt: skip
        return cur.rowcount == 1

    def finish_job(self, job_id: int, state: str, result: dict):
        if state not in JOB_STATES:
            raise ValueError(state)
        self.db.execute("UPDATE jobs SET state=?, result=?, updated=? WHERE id=?",
                        (state, json.dumps(result, default=str), time.time(), job_id))

    def retry_or_fail(self, job_id: int, result: dict, backoff: float):
        """A failed attempt: queued again after ``backoff`` while attempts remain."""
        job = self.job(job_id)
        if job["state"] == "cancelled":
            return  # a cancellation is final
        if job["attempts"] < job["max_attempts"]:
            self.db.execute("UPDATE jobs SET state='queued', result=?, not_before=?, updated=? "
                            "WHERE id=?", (json.dumps(result, default=str),
                                           time.time() + backoff, time.time(), job_id))
        else:
            self.finish_job(job_id, "failed", result)

    # ---- flaky tests (never deleted: recorded)

    def flaky(self, test_id: str, detail: str):
        now = time.time()
        self.db.execute("INSERT INTO flaky_tests(test_id, first_seen, last_seen, count, "
                        "last_detail) VALUES(?,?,?,1,?) ON CONFLICT(test_id) DO UPDATE SET "
                        "last_seen=excluded.last_seen, count=count+1, "
                        "last_detail=excluded.last_detail", (test_id, now, now, detail[:4000]))
