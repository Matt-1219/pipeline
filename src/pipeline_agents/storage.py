"""Transactional operational memory backed by patched SQLite via APSW."""

import hashlib
import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import apsw

from .contracts import TaskSpec

SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT OR IGNORE INTO metadata VALUES('schema_version','2');
CREATE TABLE IF NOT EXISTS tasks(
 id TEXT PRIMARY KEY, key TEXT UNIQUE NOT NULL, spec TEXT NOT NULL,
 state TEXT NOT NULL CHECK(state IN
 ('ready','running','review','accepted','integrating','integrated','blocked','rejected')),
 generation INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0,
 owner TEXT, lease_until REAL, base_commit TEXT, candidate_commit TEXT,
 feedback TEXT NOT NULL DEFAULT '[]', capability TEXT UNIQUE NOT NULL,
 interruptions INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS dependencies(
 task_id TEXT REFERENCES tasks(id), prerequisite TEXT REFERENCES tasks(id),
 PRIMARY KEY(task_id,prerequisite), CHECK(task_id != prerequisite));
CREATE TABLE IF NOT EXISTS claims(
 task_id TEXT REFERENCES tasks(id), path TEXT NOT NULL, PRIMARY KEY(task_id,path));
CREATE TABLE IF NOT EXISTS events(
 seq INTEGER PRIMARY KEY, time REAL NOT NULL, task_id TEXT, kind TEXT NOT NULL,
 data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reviews(
 id TEXT PRIMARY KEY, task_id TEXT REFERENCES tasks(id), generation INTEGER,
 reviewer TEXT NOT NULL, candidate TEXT NOT NULL, result TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS checks(
 id TEXT PRIMARY KEY, task_id TEXT REFERENCES tasks(id), tree TEXT NOT NULL,
 result TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS integrations(
 task_id TEXT PRIMARY KEY REFERENCES tasks(id), old_head TEXT NOT NULL,
 new_head TEXT NOT NULL, tree TEXT NOT NULL, state TEXT NOT NULL
 CHECK(state IN ('prepared','complete')));
CREATE TABLE IF NOT EXISTS capabilities(
 name TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES tasks(id),
 commit_hash TEXT NOT NULL, paths TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS symbols(
 commit_hash TEXT NOT NULL, path TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL,
 signature TEXT NOT NULL, line INTEGER NOT NULL, body_hash TEXT, size INTEGER NOT NULL,
 PRIMARY KEY(commit_hash,path,name));
CREATE TABLE IF NOT EXISTS imports(
 commit_hash TEXT NOT NULL, path TEXT NOT NULL, module TEXT NOT NULL, name TEXT NOT NULL,
 PRIMARY KEY(commit_hash,path,module,name));
CREATE TABLE IF NOT EXISTS knowledge(
 id TEXT PRIMARY KEY, task_id TEXT, claim TEXT NOT NULL, evidence TEXT NOT NULL,
 created REAL NOT NULL);
"""

# Schema v3 (ADR-011): durable strategic plans and paper reviews. Additive only.
SCHEMA_V3 = """
CREATE TABLE IF NOT EXISTS plans(
 id TEXT PRIMARY KEY, key TEXT UNIQUE NOT NULL, objective TEXT NOT NULL,
 source TEXT, state TEXT NOT NULL CHECK(state IN
 ('requested','proposed','materialized','blocked')),
 planner TEXT, plan TEXT, attempts INTEGER NOT NULL DEFAULT 0,
 interruptions INTEGER NOT NULL DEFAULT 0, attempt_open INTEGER NOT NULL DEFAULT 0,
 max_attempts INTEGER NOT NULL DEFAULT 3, feedback TEXT NOT NULL DEFAULT '[]',
 created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS plan_tasks(
 plan_id TEXT NOT NULL REFERENCES plans(id), planned_id TEXT NOT NULL,
 task TEXT NOT NULL, checks TEXT, manager TEXT,
 check_attempts INTEGER NOT NULL DEFAULT 0, check_feedback TEXT NOT NULL DEFAULT '[]',
 task_id TEXT REFERENCES tasks(id), PRIMARY KEY(plan_id, planned_id));
CREATE TABLE IF NOT EXISTS papers(
 id TEXT PRIMARY KEY, source TEXT NOT NULL, title TEXT, bytes INTEGER NOT NULL,
 pages INTEGER, text_path TEXT NOT NULL, text_sha TEXT NOT NULL, ingested REAL NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('ingested','reviewed','blocked','delegated')),
 review_attempts INTEGER NOT NULL DEFAULT 0, feedback TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS paper_reviews(
 id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id),
 reviewer TEXT NOT NULL, review TEXT NOT NULL, created REAL NOT NULL);
"""
# Schema v5 (ADR-020): hierarchical scheduler routes, assignment metrics and rebase
# provenance. Additive only.
SCHEMA_V5 = """
CREATE TABLE IF NOT EXISTS routes(
 task_id TEXT PRIMARY KEY REFERENCES tasks(id),
 complexity TEXT NOT NULL CHECK(complexity IN ('bounded','complex','critical')),
 tier TEXT NOT NULL CHECK(tier IN ('worker','manager')),
 initial_tier TEXT NOT NULL CHECK(initial_tier IN ('worker','manager')),
 manager TEXT NOT NULL, worker_failures INTEGER NOT NULL DEFAULT 0,
 escalations INTEGER NOT NULL DEFAULT 0, cancelled INTEGER NOT NULL DEFAULT 0,
 assignment TEXT NOT NULL DEFAULT '{}', cross_check TEXT, cross_checked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS assignments(
 id TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES tasks(id), generation INTEGER,
 kind TEXT NOT NULL CHECK(kind IN ('implement','review','cross_check','rebase_check')),
 agent TEXT NOT NULL, model TEXT NOT NULL, tier TEXT NOT NULL,
 eligible REAL NOT NULL, started REAL NOT NULL, ended REAL, outcome TEXT,
 detail TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS rebases(
 task_id TEXT NOT NULL REFERENCES tasks(id), generation INTEGER NOT NULL,
 reviewed_commit TEXT NOT NULL, rebased_commit TEXT NOT NULL, old_base TEXT NOT NULL,
 new_base TEXT NOT NULL, created REAL NOT NULL, PRIMARY KEY(task_id, rebased_commit));
"""
# Schema v6 (ADR-025): hierarchical context. One manifest per context package (exactly
# what an agent received, with the rendered text and its retrievals), worker context
# requests with the manager's decision, and versioned curated manager memory. Additive.
SCHEMA_V6 = """
CREATE TABLE IF NOT EXISTS context_packages(
 id TEXT PRIMARY KEY, task_id TEXT, generation INTEGER, agent TEXT NOT NULL,
 role TEXT NOT NULL, kind TEXT NOT NULL, base_commit TEXT NOT NULL, bytes INTEGER NOT NULL,
 estimated_tokens INTEGER NOT NULL, sha256 TEXT NOT NULL, manifest TEXT NOT NULL,
 rendered TEXT NOT NULL, retrievals TEXT NOT NULL DEFAULT '[]', created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS context_requests(
 id TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES tasks(id), generation INTEGER NOT NULL,
 agent TEXT NOT NULL, paths TEXT NOT NULL, reason TEXT NOT NULL,
 decision TEXT CHECK(decision IN ('granted','escalated')), decided_by TEXT, detail TEXT,
 created REAL NOT NULL, decided REAL);
CREATE TABLE IF NOT EXISTS memory_versions(
 agent TEXT NOT NULL, version INTEGER NOT NULL, sha256 TEXT NOT NULL, content TEXT NOT NULL,
 created REAL NOT NULL, PRIMARY KEY(agent, version));
"""
# Schema v7 (D64, 2026-11-11): a context request may be "declined" once (the worker is told
# what it already has and continues; uncharged). SQLite cannot alter a CHECK constraint, so
# the table is rebuilt in the migration transaction with every row and column unchanged.
# Rollback: code before v7 refuses a v7 database ("Unsupported database schema"); it never
# misreads one.
CONTEXT_REQUESTS_V7 = """
CREATE TABLE context_requests_v7(
 id TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES tasks(id), generation INTEGER NOT NULL,
 agent TEXT NOT NULL, paths TEXT NOT NULL, reason TEXT NOT NULL,
 decision TEXT CHECK(decision IN ('granted','escalated','declined')), decided_by TEXT,
 detail TEXT, created REAL NOT NULL, decided REAL)"""
CONTEXT_REQUEST_COLUMNS = ("id,task_id,generation,agent,paths,reason,decision,decided_by,detail,"
                           "created,decided")
SCHEMA_VERSION = "7"
MAX_CHECK_ATTEMPTS = 3


# Attempts interrupted by infrastructure (coordinator crash/restart, expired lease) are
# bounded separately so recovery does not consume the model's revision budget.
MAX_INTERRUPTIONS = 3
# D93: interruptions whose cause is a recorded operator stop (the driver received SIGTERM and
# wrote a stop marker before exiting) are not infrastructure failures: the session resumes
# from its transcript and nothing about the task is in doubt. They have their own, larger
# bound (an automated restarter must still not loop a task forever) and do not consume
# MAX_INTERRUPTIONS. Interruptions with no recorded cause stay infrastructure.
MAX_OPERATOR_STOPS = 6
# D93: an operator may reopen a task blocked by its budget, with a recorded reason and a
# bounded grant; counters are never reset. At most MAX_REOPENS reopenings per task, each
# granting at most MAX_GRANT more charged attempts and MAX_GRANT more interruptions.
MAX_REOPENS = 2
MAX_GRANT = 2
# D122: automatic one-attempt grants for a task whose draft measurably advances
MAX_PROGRESS_GRANTS = 2
# D94: planned-test amendments after an implementer's dispute, per task. The attempt that
# found the defective test is not charged; the bound keeps a task from renegotiating its
# specification indefinitely.
MAX_AMENDMENTS = 2


class ReadRow(tuple):
    """A row readable by index or column name, like ``sqlite3.Row`` (D267)."""

    def __new__(cls, names, values):
        row = super().__new__(cls, values)
        row._names = names
        return row

    def __getitem__(self, key):
        if isinstance(key, str):
            return tuple.__getitem__(self, self._names.index(key))
        return tuple.__getitem__(self, key)

    def keys(self):
        return list(self._names)


def readonly(path) -> "apsw.Connection":
    """D267: a read-only connection to a database the platform's stores hold open through apsw.

    Python's ``sqlite3`` is a second copy of SQLite: when a sqlite3 connection to a file closes,
    the process's POSIX locks on that file are released, including the ones apsw's connections
    rely on (SQLite: "multiple copies of SQLite in the same application"). Live 11-24 a
    voluptuous ``state.db`` was corrupted that way while a second process wrote to it. In a
    process that may hold a store, read its files only through this connection."""
    con = apsw.Connection(f"file:{Path(path)}?mode=ro",
                          flags=apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI)
    con.setbusytimeout(30_000)

    def trace(cursor, values):
        return ReadRow([d[0] for d in cursor.getdescription()], values)

    con.row_trace = trace
    return con


def unsafe_path(p: str) -> bool:
    return (
        not isinstance(p, str)
        or p.startswith("/")
        or ".." in Path(p).parts
        or not p.strip("./")
        or ".git" in Path(p).parts
    )


def claim_paths(spec: dict):
    """The paths a task holds exclusively (D77): its ``claims``, or all its paths."""
    return spec.get("claims") or spec["paths"]


def encode_spec(spec: TaskSpec) -> str:
    """Canonical JSON of a spec. An empty ``claims`` is omitted, so specs written before the
    field existed keep their encoding and idempotent resubmission still matches them."""
    data = asdict(spec)
    if not data.get("claims"):
        data.pop("claims", None)
    return json.dumps(data, sort_keys=True)


def overlap(a: str, b: str) -> bool:
    return a == b or a.startswith(b.rstrip("/") + "/") or b.startswith(a.rstrip("/") + "/")


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if tuple(map(int, apsw.sqlitelibversion().split("."))) < (3, 51, 3):
            raise RuntimeError("A patched SQLite >=3.51.3 is required")
        self.db = apsw.Connection(str(path))
        self.db.set_busy_timeout(5000)
        self.db.set_row_trace(
            lambda c, row: dict(zip([x[0] for x in c.get_description()], row, strict=True))
        )
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        with self.transaction():
            version = self._version()
            if version == "1":
                # Additive migration; existing attempts, generations and receipts are unchanged.
                self.db.execute(
                    "ALTER TABLE tasks ADD COLUMN interruptions INTEGER NOT NULL DEFAULT 0"
                )
            self.db.execute(SCHEMA)
            if version == "1":
                self.db.execute("UPDATE metadata SET value='2' WHERE key='schema_version'")
                self.event(None, "schema_migrated", {"from": "1", "to": "2"})
            self.db.execute(SCHEMA_V3)
            if self._version() == "2":
                self.db.execute("UPDATE metadata SET value='3' WHERE key='schema_version'")
                if version is not None:
                    self.event(None, "schema_migrated", {"from": "2", "to": "3"})
            from .agents import AGENTS_SCHEMA  # schema v4 (ADR-016): additive

            self.db.execute(AGENTS_SCHEMA)
            if self._version() == "3":
                self.db.execute("UPDATE metadata SET value='4' WHERE key='schema_version'")
                if version is not None:
                    self.event(None, "schema_migrated", {"from": "3", "to": "4"})
            self.db.execute(SCHEMA_V5)
            if self._version() == "4":
                self.db.execute("UPDATE metadata SET value='5' WHERE key='schema_version'")
                if version is not None:
                    self.event(None, "schema_migrated", {"from": "4", "to": "5"})
            self.db.execute(SCHEMA_V6)
            if self._version() == "5":
                self.db.execute("UPDATE metadata SET value='6' WHERE key='schema_version'")
                if version is not None:
                    self.event(None, "schema_migrated", {"from": "5", "to": "6"})
            if self._version() == "6":
                rows = self._rebuild_context_requests()
                self.db.execute("UPDATE metadata SET value='7' WHERE key='schema_version'")
                if version is not None:
                    self.event(None, "schema_migrated", {"from": "6", "to": "7",
                                                         "context_requests": rows})
            if self._version() != SCHEMA_VERSION:
                raise RuntimeError("Unsupported database schema")

    def _rebuild_context_requests(self):
        """v6 -> v7 inside the open migration transaction: copy every row into a table with
        the widened CHECK and verify the copy before the old table is dropped."""
        before = self.db.execute("SELECT count(*) AS n FROM context_requests").fetchone()["n"]
        self.db.execute(CONTEXT_REQUESTS_V7)
        self.db.execute(f"INSERT INTO context_requests_v7({CONTEXT_REQUEST_COLUMNS}) "
                        f"SELECT {CONTEXT_REQUEST_COLUMNS} FROM context_requests")
        after = self.db.execute("SELECT count(*) AS n FROM context_requests_v7").fetchone()["n"]
        if after != before:
            raise RuntimeError(f"context_requests rebuild copied {after} of {before} rows")
        self.db.execute("DROP TABLE context_requests")
        self.db.execute("ALTER TABLE context_requests_v7 RENAME TO context_requests")
        return before

    def _version(self):
        exists = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'"
        ).fetchone()
        if not exists:
            return None
        row = self.db.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
        return row["value"] if row else None

    def close(self):
        self.db.close()

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def event(self, task_id, kind, data=None):
        self.db.execute(
            "INSERT INTO events(time,task_id,kind,data) VALUES(?,?,?,?)",
            (time.time(), task_id, kind, json.dumps(data or {})),
        )

    def task(self, task_id):
        row = self.db.execute(
            "SELECT * FROM tasks WHERE id=? OR key=?", (task_id, task_id)
        ).fetchone()
        if row is None:
            raise KeyError(task_id)
        return row

    def tasks(self):
        return list(self.db.execute("SELECT * FROM tasks ORDER BY rowid"))

    def create(self, spec: TaskSpec):
        with self.transaction():
            return self._create(spec)

    def _create(self, spec: TaskSpec):
        """Insert one task; the caller holds a transaction."""
        if not spec.paths or not spec.checks or not 1 <= spec.max_attempts <= 10:
            raise ValueError("Task requires owned paths, acceptance checks and bounded attempts")
        if any(unsafe_path(p) for p in spec.paths):
            raise ValueError("Unsafe ownership path")
        if any(not any(overlap(c, p) for p in spec.paths) for c in spec.claims):
            raise ValueError("A claim must lie within the task's paths")
        encoded = encode_spec(spec)
        existing = self.db.execute("SELECT * FROM tasks WHERE key=?", (spec.key,)).fetchone()
        if existing:
            if existing["spec"] != encoded:
                raise ValueError("Idempotency key reused with a different specification")
            return existing["id"]
        deps = [self.task(x)["id"] for x in spec.dependencies]
        task_id = str(uuid.uuid4())
        self.db.execute(
            "INSERT INTO tasks(id,key,spec,state,capability) VALUES(?,?,?,?,?)",
            (task_id, spec.key, encoded, "ready", spec.capability),
        )
        for dep in deps:
            self.db.execute("INSERT INTO dependencies VALUES(?,?)", (task_id, dep))
        self.event(task_id, "created", asdict(spec))
        return task_id

    def add_dependency(self, task_id, prerequisite, evidence) -> bool:
        """D155: order an existing task after an open one (a prerequisite found at dispatch).
        Refused (False) when the prerequisite is the task itself, unknown, already finished
        (integrated) or blocked, already an edge, or depends on the task (a cycle)."""
        with self.transaction():
            task = self.task(task_id)
            try:
                pre = self.task(prerequisite)
            except KeyError:
                return False
            if pre["id"] == task["id"] or pre["state"] in ("integrated", "integrating",
                                                            "blocked"):  # fmt: skip
                return False
            if self.db.execute("SELECT 1 FROM dependencies WHERE task_id=? AND prerequisite=?",
                               (task["id"], pre["id"])).fetchone():  # fmt: skip
                return False
            seen, frontier = set(), [pre["id"]]
            while frontier:  # the prerequisite's own prerequisites, transitively
                for row in self.db.execute("SELECT prerequisite FROM dependencies WHERE "
                                           "task_id=?", (frontier.pop(),)).fetchall():  # fmt: skip
                    if row["prerequisite"] == task["id"]:
                        return False
                    if row["prerequisite"] not in seen:
                        seen.add(row["prerequisite"])
                        frontier.append(row["prerequisite"])
            self.db.execute("INSERT INTO dependencies VALUES(?,?)", (task["id"], pre["id"]))
            self.event(task["id"], "dependency_added",
                       {"prerequisite": pre["key"], "evidence": str(evidence)[:1000]})
            return True

    def claim_blocked(self, task_id):
        """True while another task holds a path claim overlapping this task's paths: a
        claim attempt would return None, so dispatching it would only spin."""
        spec = json.loads(self.task(task_id)["spec"])
        claims = self.db.execute("SELECT path FROM claims WHERE task_id!=?", (task_id,))
        return any(overlap(p, c["path"]) for c in claims for p in claim_paths(spec))

    def charged_attempts(self, task):
        """Attempts that count against max_attempts: not those lost to infrastructure
        (interruptions) nor the one attempt whose context request was declined (D64)."""
        declined = self.db.execute(
            "SELECT count(*) AS n FROM context_requests WHERE task_id=? AND decision='declined'",
            (task["id"],)).fetchone()["n"]  # fmt: skip
        amended = self.db.execute(
            "SELECT count(*) AS n FROM events WHERE task_id=? AND kind='checks_amended'",
            (task["id"],)).fetchone()["n"]  # fmt: skip
        return task["attempts"] - task["interruptions"] - declined - amended

    def amend_checks(self, task_id, generation, checks, record, feedback):
        """D94: replace the task's acceptance checks after an adjudicated dispute of a
        planned test. Only for the attempt that holds the lease and only within
        MAX_AMENDMENTS; the event keeps the original and the replacement test source, the
        dispute and the adjudication. The task returns to ready (uncharged: see
        ``charged_attempts``) with the amendment as feedback."""
        with self.transaction():
            task = self.task(task_id)
            if task["state"] != "running" or task["generation"] != generation:
                raise PermissionError("Stale attempt cannot amend checks")
            spec = json.loads(task["spec"])
            used = self.db.execute(
                "SELECT count(*) AS n FROM events WHERE task_id=? AND kind='checks_amended'",
                (task["id"],)).fetchone()["n"]  # fmt: skip
            if used >= MAX_AMENDMENTS:
                raise PermissionError(f"task {task['key']} already had {used} amendments")
            before = hashlib.sha256(spec["checks"].encode()).hexdigest()
            spec["checks"] = checks
            history = json.loads(task["feedback"]) + [str(feedback)]
            self.db.execute(
                "UPDATE tasks SET spec=?,state='ready',generation=generation+1,feedback=?,"
                "owner=NULL,lease_until=NULL WHERE id=?",
                (json.dumps(spec, sort_keys=True), json.dumps(history), task["id"]))
            self.db.execute("DELETE FROM claims WHERE task_id=?", (task["id"],))  # D77
            self.event(task["id"], "checks_amended", {
                **record, "generation": generation, "checks_before_sha256": before,
                "checks_after_sha256": hashlib.sha256(checks.encode()).hexdigest()})

    def operator_stops(self, task):
        """Interruptions of this task recorded with a requested-stop cause: ``operator_stop``
        (D93), ``supervised_reload`` (D108) or ``deadline_cut`` (D162: a planned end)."""
        return self.db.execute(
            "SELECT count(*) AS n FROM events WHERE task_id=? AND kind='worker_recovered' "
            "AND json_extract(data, '$.cause') IN "
            "('operator_stop', 'supervised_reload', 'deadline_cut', 'hard_deadline', "
            "'supervisor_lost')",
            (task["id"],)).fetchone()["n"]  # fmt: skip

    def grants(self, task):
        """Budget added by operator reopenings (D93) and progress grants (D122):
        {"attempts": n, "interruptions": m, "reopens": k, "progress": p}."""
        out = {"attempts": 0, "interruptions": 0, "reopens": 0, "progress": 0}
        for row in self.db.execute("SELECT data FROM events WHERE task_id=? AND "
                                   "kind='progress_granted'", (task["id"],)):  # fmt: skip
            out["attempts"] += int((json.loads(row["data"]).get("grant") or {}).get("attempts", 0))
            out["progress"] += 1
        for row in self.db.execute("SELECT data FROM events WHERE task_id=? AND kind='reopened'",
                                   (task["id"],)):  # fmt: skip
            grant = json.loads(row["data"]).get("grant") or {}
            out["attempts"] += int(grant.get("attempts", 0))
            out["interruptions"] += int(grant.get("interruptions", 0))
            out["reopens"] += 1
        return out

    def budget(self, task):
        """The task's budget and use: charged attempts against ``max_attempts`` plus grants;
        infrastructure interruptions (all but recorded operator stops) against
        MAX_INTERRUPTIONS plus grants; operator stops against MAX_OPERATOR_STOPS.
        ``exhausted`` names the first limit reached, or None."""
        spec = json.loads(task["spec"])
        grants = self.grants(task)
        stops = self.operator_stops(task)
        out = {
            "charged_attempts": self.charged_attempts(task),
            "max_attempts": spec["max_attempts"] + grants["attempts"],
            "interruptions": task["interruptions"],
            "infrastructure_interruptions": task["interruptions"] - stops,
            "max_interruptions": MAX_INTERRUPTIONS + grants["interruptions"],
            "operator_stops": stops, "max_operator_stops": MAX_OPERATOR_STOPS,
            "reopens": grants["reopens"],
        }
        out["exhausted"] = (
            "attempts" if out["charged_attempts"] >= out["max_attempts"] else
            "interruptions" if out["infrastructure_interruptions"] >= out["max_interruptions"]
            else "operator_stops" if stops >= MAX_OPERATOR_STOPS else None)
        return out

    def claim(self, task_id, owner, now=None, ttl=180):
        now = time.time() if now is None else now
        with self.transaction():
            task = self.task(task_id)
            if task["state"] != "ready":
                return None
            spec = json.loads(task["spec"])
            budget = self.budget(task)
            if budget["exhausted"]:
                self.db.execute("UPDATE tasks SET state='blocked' WHERE id=?", (task["id"],))
                self.db.execute("DELETE FROM claims WHERE task_id=?", (task["id"],))
                self.event(
                    task["id"],
                    "attempt_budget_exhausted",
                    {"charged_attempts": budget["charged_attempts"],
                     "interruptions": task["interruptions"],
                     "operator_stops": budget["operator_stops"],
                     "limit": budget["exhausted"]},  # fmt: skip
                )
                return None
            deps = list(
                self.db.execute(
                    "SELECT t.state FROM dependencies d JOIN tasks t "
                    "ON t.id=d.prerequisite WHERE d.task_id=?",
                    (task["id"],),
                )
            )
            if any(d["state"] != "integrated" for d in deps):
                if any(d["state"] in ("blocked", "rejected") for d in deps):
                    self.db.execute("UPDATE tasks SET state='blocked' WHERE id=?", (task["id"],))
                    self.db.execute("DELETE FROM claims WHERE task_id=?", (task["id"],))
                    self.event(task["id"], "dependency_blocked")
                return None
            claims = list(
                self.db.execute("SELECT task_id,path FROM claims WHERE task_id!=?", (task["id"],))
            )
            if any(overlap(p, c["path"]) for p in claim_paths(spec) for c in claims):
                return None
            generation = task["generation"] + 1
            self.db.execute(
                "UPDATE tasks SET state='running',owner=?,lease_until=?,"
                "generation=?,attempts=attempts+1 WHERE id=?",
                (owner, now + ttl, generation, task["id"]),
            )
            for p in claim_paths(spec):
                self.db.execute("INSERT OR IGNORE INTO claims VALUES(?,?)", (task["id"], p))
            self.event(task["id"], "claimed", {"owner": owner, "generation": generation})
            return generation

    def fence(self, task_id, generation, now=None):
        task = self.task(task_id)
        now = time.time() if now is None else now
        if (
            task["generation"] != generation
            or task["state"] != "running"
            or task["lease_until"] is None
            or task["lease_until"] <= now
        ):
            raise PermissionError("Stale or expired execution lease")
        return task

    def heartbeat(self, task_id, generation, now=None, ttl=180):
        now = time.time() if now is None else now
        with self.transaction():
            task = self.fence(task_id, generation, now)
            self.db.execute("UPDATE tasks SET lease_until=? WHERE id=?", (now + ttl, task["id"]))

    def submit(self, task_id, generation, base, candidate):
        with self.transaction():
            task = self.fence(task_id, generation)
            self.db.execute(
                "UPDATE tasks SET state='review',base_commit=?,candidate_commit=?,"
                "lease_until=NULL WHERE id=?",
                (base, candidate, task["id"]),
            )
            self.event(task["id"], "submitted", {"candidate": candidate})

    def reject(self, task_id, feedback, generation=None):
        with self.transaction():
            task = self.task(task_id)
            if task["state"] not in ("running", "review", "accepted"):
                raise PermissionError("Task cannot be rejected in its current state")
            if generation is not None and task["generation"] != generation:
                raise PermissionError("Stale attempt cannot reject current work")
            budget = self.budget(task)
            state = "ready" if budget["charged_attempts"] < budget["max_attempts"] else "blocked"
            history = json.loads(task["feedback"]) + list(feedback)
            self.db.execute(
                "UPDATE tasks SET state=?,feedback=?,owner=NULL,lease_until=NULL WHERE id=?",
                (state, json.dumps(history), task["id"]),
            )
            # Released on every rejection (D77): a task waiting for its next attempt owns
            # nothing; the next claim takes its paths again against the current main.
            self.db.execute("DELETE FROM claims WHERE task_id=?", (task["id"],))
            self.event(task["id"], "rejected", {"feedback": feedback, "next_state": state})

    def interrupt(self, task_id, generation, reason):
        """An attempt lost to infrastructure (model server unreachable): back to ready with
        a fenced new generation, counted as an interruption, not a charged attempt. The
        claim-time limit MAX_INTERRUPTIONS bounds it, so an outage cannot loop forever."""
        with self.transaction():
            task = self.task(task_id)
            if task["state"] != "running" or task["generation"] != generation:
                raise PermissionError("Stale attempt cannot be interrupted")
            self.db.execute(
                "UPDATE tasks SET state='ready',generation=generation+1,"
                "interruptions=interruptions+1,owner=NULL,lease_until=NULL WHERE id=?",
                (task_id,),
            )
            self.event(task_id, "infrastructure_interrupted",
                       {"reason": reason, "interruptions": task["interruptions"] + 1})  # fmt: skip

    def recover(self, now=None, restart=False, cause=None):
        """Running tasks whose holder is gone become ready again (fenced), each counted as
        an interruption. ``cause`` (D93) records why: ``operator_stop`` when the previous
        process wrote a stop marker on SIGTERM; otherwise ``restart`` (crash or kill: unknown)
        or ``lease_expired``. Only ``operator_stop`` is exempt from MAX_INTERRUPTIONS."""
        now = time.time() if now is None else now
        cause = cause or ("restart" if restart else "lease_expired")
        with self.transaction():
            rows = list(self.db.execute("SELECT * FROM tasks WHERE state='running'"))
            for task in rows:
                if restart or task["lease_until"] <= now:
                    self.db.execute(
                        "UPDATE tasks SET state='ready',generation=generation+1,"
                        "interruptions=interruptions+1,owner=NULL,lease_until=NULL WHERE id=?",
                        (task["id"],),
                    )
                    self.event(
                        task["id"],
                        "worker_recovered",
                        {"restart": restart, "interruptions": task["interruptions"] + 1,
                         "cause": cause if restart else "lease_expired"},  # fmt: skip
                    )

    def settle_satisfied(self, task_id, generation, head, evidence) -> bool:
        """D126: a ready task whose acceptance tests already pass on main (main moved into its
        files after its candidate was refused at integration) is settled without another
        attempt: state ``integrated``, no candidate commit of its own, recorded with the
        commit and the test evidence (``satisfied_on_main``). Fenced by the generation."""
        with self.transaction():
            task = self.task(task_id)
            if task["generation"] != generation or task["state"] != "ready":
                return False
            self.db.execute("UPDATE tasks SET state='integrated', candidate_commit=NULL, "
                            "owner=NULL, lease_until=NULL WHERE id=?", (task["id"],))  # fmt: skip
            self.db.execute("DELETE FROM claims WHERE task_id=?", (task["id"],))
            self.event(task["id"], "satisfied_on_main",
                       {"head": head, "evidence": str(evidence)[:3000],
                        "generation": generation})  # fmt: skip
        return True

    def grant_progress(self, task_id, scores) -> bool:
        """D122: one more attempt for a task whose attempt bound is reached while its draft
        measurably advances (the scheduler decides that from the drafts' scores). At most
        MAX_PROGRESS_GRANTS per task; recorded with the scores; nothing is reset."""
        with self.transaction():
            task = self.task(task_id)
            if self.grants(task)["progress"] >= MAX_PROGRESS_GRANTS:
                return False
            if task["state"] == "blocked":
                # only a block by this task's own attempt bound (its last rejection moved it
                # to blocked); a deterministic, dependency or operator block stays
                last = self.db.execute(
                    "SELECT kind, data FROM events WHERE task_id=? AND kind IN "
                    "('attempt_budget_exhausted','rejected','dependency_blocked','cancelled',"
                    "'reopened','blocked_nonretryable') ORDER BY seq DESC LIMIT 1",
                    (task["id"],)).fetchone()  # fmt: skip
                if not last or last["kind"] not in ("rejected", "attempt_budget_exhausted") or (
                        last["kind"] == "rejected"
                        and json.loads(last["data"]).get("next_state") != "blocked"):  # fmt: skip
                    return False
                self.db.execute("UPDATE tasks SET state='ready',generation=generation+1,"
                                "owner=NULL,lease_until=NULL WHERE id=?", (task["id"],))
            elif task["state"] != "ready":
                return False
            self.event(task["id"], "progress_granted",
                       {"grant": {"attempts": 1}, "scores": [list(s) for s in scores],
                        "from_state": task["state"]})  # fmt: skip
            if task["state"] == "blocked":
                self._unblock_dependents(task, "platform (D122)")
        return True

    def reopen(self, task_id, reason, attempts=0, interruptions=0, by="operator"):
        """D93: return a task blocked by its budget (or by a blocked prerequisite) to ready,
        with a recorded reason and a bounded budget grant. Nothing is reset: attempts,
        interruptions, feedback, transcripts and drafts stay, and the grant is an event that
        the budget adds. Refused for a cancelled task, for a block that is not a budget or
        dependency block, beyond MAX_REOPENS, above MAX_GRANT, or when the grant would not
        make the task claimable. Tasks blocked only because this one was blocked are returned
        to ready with it. Returns the event data and the reopened task keys (``tasks``)."""
        if not str(reason).strip():
            raise ValueError("a reopening needs a reason")
        if not (0 <= attempts <= MAX_GRANT and 0 <= interruptions <= MAX_GRANT):
            raise ValueError(f"a grant is 0..{MAX_GRANT} attempts and interruptions")
        with self.transaction():
            task = self.task(task_id)
            if task["state"] != "blocked":
                raise PermissionError(f"task {task['key']} is {task['state']}, not blocked")
            last = self.db.execute(
                "SELECT kind, data FROM events WHERE task_id=? AND kind IN "
                "('attempt_budget_exhausted','rejected','dependency_blocked','cancelled',"
                "'reopened') ORDER BY seq DESC LIMIT 1", (task["id"],)).fetchone()  # fmt: skip
            kind = last["kind"] if last else None
            if kind == "rejected" and json.loads(last["data"]).get("next_state") != "blocked":
                kind = None
            if kind not in ("attempt_budget_exhausted", "rejected", "dependency_blocked"):
                raise PermissionError(
                    f"task {task['key']} is blocked by {kind or 'an unrecorded cause'}; "
                    "only a budget or dependency block can be reopened")
            before = self.budget(task)
            if before["reopens"] >= MAX_REOPENS:
                raise PermissionError(f"task {task['key']} was already reopened "
                                      f"{before['reopens']} times (limit {MAX_REOPENS})")
            if kind == "dependency_blocked":
                prereqs = list(self.db.execute(
                    "SELECT t.key, t.state FROM dependencies d JOIN tasks t "
                    "ON t.id=d.prerequisite WHERE d.task_id=?", (task["id"],)))  # fmt: skip
                if any(p["state"] in ("blocked", "rejected") for p in prereqs):
                    raise PermissionError(f"task {task['key']} still has a blocked prerequisite")
            grant = {"attempts": attempts, "interruptions": interruptions}
            after = {
                **before,
                "max_attempts": before["max_attempts"] + attempts,
                "max_interruptions": before["max_interruptions"] + interruptions,
            }
            if (after["charged_attempts"] >= after["max_attempts"]
                    or after["infrastructure_interruptions"] >= after["max_interruptions"]
                    or after["operator_stops"] >= MAX_OPERATOR_STOPS):  # fmt: skip
                raise ValueError(f"the grant {grant} leaves task {task['key']} exhausted "
                                 f"({before})")
            data = {"reason": str(reason)[:2000], "by": by, "grant": grant,
                    "blocked_by": kind, "budget_before": before}  # fmt: skip
            self.db.execute("UPDATE tasks SET state='ready',generation=generation+1,"
                            "owner=NULL,lease_until=NULL WHERE id=?", (task["id"],))  # fmt: skip
            self.event(task["id"], "reopened", data)
            keys = [task["key"]] + self._unblock_dependents(task, by)
            return {**data, "tasks": keys}

    def _unblock_dependents(self, task, by) -> list:
        """Dependents blocked only because ``task`` was blocked return to ready with it."""
        keys = []
        for dep in self.db.execute(
                "SELECT t.id, t.key FROM dependencies d JOIN tasks t ON t.id=d.task_id "
                "WHERE d.prerequisite=? AND t.state='blocked'", (task["id"],)):  # fmt: skip
            last = self.db.execute(
                "SELECT kind FROM events WHERE task_id=? AND kind IN "
                "('attempt_budget_exhausted','rejected','dependency_blocked','cancelled',"
                "'reopened') ORDER BY seq DESC LIMIT 1", (dep["id"],)).fetchone()
            if last and last["kind"] == "dependency_blocked":
                self.db.execute("UPDATE tasks SET state='ready',generation=generation+1 "
                                "WHERE id=?", (dep["id"],))  # fmt: skip
                self.event(dep["id"], "reopened", {
                    "reason": f"prerequisite {task['key']} reopened", "by": by,
                    "grant": {"attempts": 0, "interruptions": 0},
                    "blocked_by": "dependency_blocked"})  # fmt: skip
                keys.append(dep["key"])
        return keys

    def cancel(self, task_id, reason):
        """Cancel unintegrated work. The generation bump fences any in-flight holder, so a
        late submission, review or acceptance of the old attempt is refused."""
        with self.transaction():
            task = self.task(task_id)
            if task["state"] in ("integrated", "integrating"):
                raise PermissionError("Integrated work cannot be cancelled")
            if task["state"] == "blocked":
                return False
            self.db.execute(
                "UPDATE tasks SET state='blocked',generation=generation+1,owner=NULL,"
                "lease_until=NULL WHERE id=?",
                (task["id"],),
            )
            self.db.execute("DELETE FROM claims WHERE task_id=?", (task["id"],))
            self.db.execute("UPDATE routes SET cancelled=1 WHERE task_id=?", (task["id"],))
            self.event(task["id"], "cancelled", {"reason": reason, "from_state": task["state"]})
            return True

    def block(self, task_id, generation, reason):
        """Stop retrying a deterministic failure (for example a context over the prompt
        budget, rejected before any inference): the next attempt would fail identically, so
        the task is blocked with an explicit reason instead of exhausting its attempts."""
        with self.transaction():
            task = self.task(task_id)
            if task["generation"] != generation or task["state"] != "ready":
                return False
            self.db.execute("UPDATE tasks SET state='blocked' WHERE id=?", (task["id"],))
            self.db.execute("DELETE FROM claims WHERE task_id=?", (task["id"],))  # D77
            self.event(task["id"], "blocked_nonretryable",
                       {"reason": reason, "generation": generation})  # fmt: skip
            return True

    # ---------------------------------------------------------------- context (ADR-025)
    def record_package(self, manifest, rendered, agent, generation):
        with self.transaction():
            self.db.execute(
                "INSERT INTO context_packages(id,task_id,generation,agent,role,kind,base_commit,"
                "bytes,estimated_tokens,sha256,manifest,rendered,created) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (manifest["package_id"], manifest["task_id"], generation, agent,
                 manifest["role"], manifest["kind"], manifest["base_commit"], manifest["bytes"],
                 manifest["estimated_tokens"], manifest["sha256"], json.dumps(manifest),
                 rendered, time.time()),
            )  # fmt: skip

    def package_retrievals(self, package_id, retrievals):
        with self.transaction():
            self.db.execute("UPDATE context_packages SET retrievals=? WHERE id=?",
                            (json.dumps(retrievals), package_id))  # fmt: skip

    def request_context(self, task_id, generation, agent, paths, reason):
        rid = str(uuid.uuid4())
        with self.transaction():
            self.db.execute(
                "INSERT INTO context_requests(id,task_id,generation,agent,paths,reason,created) "
                "VALUES(?,?,?,?,?,?,?)",
                (rid, task_id, generation, agent, json.dumps(list(paths)), reason, time.time()),
            )
            self.event(task_id, "context_requested",
                       {"agent": agent, "paths": list(paths), "reason": reason[:500]})  # fmt: skip
        return rid

    def pending_context_request(self, task_id):
        return self.db.execute(
            "SELECT * FROM context_requests WHERE task_id=? AND decision IS NULL "
            "ORDER BY created DESC LIMIT 1", (task_id,)).fetchone()  # fmt: skip

    def decide_context_request(self, request_id, decision, decided_by, detail):
        with self.transaction():
            row = self.db.execute("SELECT * FROM context_requests WHERE id=?",
                                  (request_id,)).fetchone()  # fmt: skip
            self.db.execute(
                "UPDATE context_requests SET decision=?, decided_by=?, detail=?, decided=? "
                "WHERE id=?", (decision, decided_by, detail, time.time(), request_id))  # fmt: skip
            self.event(row["task_id"], f"context_{decision}",
                       {"by": decided_by, "paths": json.loads(row["paths"]),
                        "detail": detail})  # fmt: skip

    def context_grants(self, task_id):
        rows = self.db.execute("SELECT paths FROM context_requests WHERE task_id=? AND "
                               "decision='granted' ORDER BY created", (task_id,))  # fmt: skip
        return [p for r in rows for p in json.loads(r["paths"])]

    def record_memory(self, agent, content):
        """Append a new curated-memory version only when the content changed."""
        encoded = json.dumps(content, sort_keys=True)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        with self.transaction():
            last = self.db.execute(
                "SELECT version, sha256 FROM memory_versions WHERE agent=? "
                "ORDER BY version DESC LIMIT 1", (agent,)).fetchone()  # fmt: skip
            if last and last["sha256"] == digest:
                return last["version"]
            version = (last["version"] if last else 0) + 1
            self.db.execute("INSERT INTO memory_versions VALUES(?,?,?,?,?)",
                            (agent, version, digest, encoded, time.time()))  # fmt: skip
            return version

    def latest_memory(self, agent):
        row = self.db.execute("SELECT * FROM memory_versions WHERE agent=? ORDER BY version "
                              "DESC LIMIT 1", (agent,)).fetchone()  # fmt: skip
        if not row:
            return None
        return {"agent": agent, "version": row["version"], "sha256": row["sha256"],
                "content": json.loads(row["content"])}  # fmt: skip

    def add_feedback(self, task_id, items):
        """Append revision context (e.g. an escalation hand-off) without changing state."""
        with self.transaction():
            task = self.task(task_id)
            history = json.loads(task["feedback"]) + list(items)
            self.db.execute(
                "UPDATE tasks SET feedback=? WHERE id=?", (json.dumps(history), task["id"])
            )

    def remember(self, task_id, claim, evidence):
        self.db.execute(
            "INSERT INTO knowledge VALUES(?,?,?,?,?)",
            (str(uuid.uuid4()), task_id, claim, evidence, time.time()),
        )

    def record_symbols(self, commit, symbols, imports):
        """Durable registry rows for one integrated commit (call inside a transaction)."""
        for x in symbols:
            self.db.execute(
                "INSERT OR IGNORE INTO symbols VALUES(?,?,?,?,?,?,?,?)",
                (commit, x.path, x.name, x.kind, x.signature, x.line, x.body_hash, x.size),
            )
        for x in imports:
            self.db.execute(
                "INSERT OR IGNORE INTO imports VALUES(?,?,?,?)", (commit, x.path, x.module, x.name)
            )

    def capabilities(self):
        return {r["name"]: r["paths"] for r in self.db.execute("SELECT * FROM capabilities")}

    # Durable strategic plans (ADR-011). Attempts are charged when a General call
    # starts; an attempt interrupted by infrastructure (guard abort, owner crash) is
    # counted separately, as for tasks (ADR-002). Counters are never reset.

    def request_plan(self, key, objective, source=None, max_attempts=3):
        if not objective.strip() or not 1 <= max_attempts <= 5:
            raise ValueError("A plan needs an objective and bounded attempts")
        with self.transaction():
            row = self.db.execute("SELECT * FROM plans WHERE key=?", (key,)).fetchone()
            if row:
                if row["objective"] != objective:
                    raise ValueError("Plan key reused with a different objective")
                return row["id"]
            plan_id = str(uuid.uuid4())
            self.db.execute(
                "INSERT INTO plans(id,key,objective,source,state,max_attempts,created) "
                "VALUES(?,?,?,?,?,?,?)",
                (plan_id, key, objective, source, "requested", max_attempts, time.time()),
            )
            self.event(None, "plan_requested", {"plan": plan_id, "key": key, "source": source})
            return plan_id

    def plan(self, plan_id):
        row = self.db.execute(
            "SELECT * FROM plans WHERE id=? OR key=?", (plan_id, plan_id)
        ).fetchone()
        if row is None:
            raise KeyError(plan_id)
        return row

    def plans(self, state=None):
        if state is None:
            return list(self.db.execute("SELECT * FROM plans ORDER BY rowid"))
        return list(self.db.execute("SELECT * FROM plans WHERE state=? ORDER BY rowid", (state,)))

    def start_plan_attempt(self, plan_id):
        """Charge one General attempt, or block the plan when its budgets are spent."""
        with self.transaction():
            p = self.plan(plan_id)
            if p["state"] != "requested":
                return None
            charged = p["attempts"] - p["interruptions"]
            if charged >= p["max_attempts"] or p["interruptions"] >= MAX_INTERRUPTIONS:
                self.db.execute("UPDATE plans SET state='blocked' WHERE id=?", (p["id"],))
                self.event(None, "plan_budget_exhausted", {"plan": p["id"], "charged": charged})
                return None
            self.db.execute(
                "UPDATE plans SET attempts=attempts+1, attempt_open=1 WHERE id=?", (p["id"],)
            )
            self.event(
                None, "plan_attempt_started", {"plan": p["id"], "attempt": p["attempts"] + 1}
            )
            return p["attempts"] + 1

    def plan_interrupted(self, plan_id, error):
        with self.transaction():
            p = self.plan(plan_id)
            if not p["attempt_open"]:
                return
            self.db.execute(
                "UPDATE plans SET interruptions=interruptions+1, attempt_open=0 WHERE id=?",
                (p["id"],),
            )
            self.event(None, "plan_interrupted", {"plan": p["id"], "error": str(error)[-2000:]})

    def reject_plan(self, plan_id, errors):
        with self.transaction():
            p = self.plan(plan_id)
            history = json.loads(p["feedback"]) + list(errors)
            charged = p["attempts"] - p["interruptions"]
            state = "requested" if charged < p["max_attempts"] else "blocked"
            self.db.execute(
                "UPDATE plans SET feedback=?, attempt_open=0, state=? WHERE id=?",
                (json.dumps(history), state, p["id"]),
            )
            self.event(None, "plan_rejected", {"plan": p["id"], "errors": errors, "next": state})

    def propose_plan(self, plan_id, planner, plan):
        """Record a validated plan and its tasks (``plan`` is a StrategicPlan)."""
        with self.transaction():
            p = self.plan(plan_id)
            if p["state"] != "requested":
                raise PermissionError("Only a requested plan can be proposed")
            self.db.execute(
                "UPDATE plans SET state='proposed', planner=?, plan=?, attempt_open=0 WHERE id=?",
                (planner, json.dumps(asdict(plan)), p["id"]),
            )
            for task in plan.tasks:
                self.db.execute(
                    "INSERT INTO plan_tasks(plan_id,planned_id,task) VALUES(?,?,?)",
                    (p["id"], task.id, json.dumps(asdict(task))),
                )
            self.event(None, "plan_proposed", {"plan": p["id"], "tasks": len(plan.tasks)})

    def plan_tasks(self, plan_id):
        return list(
            self.db.execute("SELECT * FROM plan_tasks WHERE plan_id=? ORDER BY rowid", (plan_id,))
        )

    def start_check_attempt(self, plan_id, planned_id):
        with self.transaction():
            row = self.db.execute(
                "SELECT * FROM plan_tasks WHERE plan_id=? AND planned_id=?", (plan_id, planned_id)
            ).fetchone()
            if row["checks"] is not None:
                return None
            if row["check_attempts"] >= MAX_CHECK_ATTEMPTS:
                self.db.execute("UPDATE plans SET state='blocked' WHERE id=?", (plan_id,))
                self.event(None, "plan_checks_exhausted", {"plan": plan_id, "task": planned_id})
                return None
            self.db.execute(
                "UPDATE plan_tasks SET check_attempts=check_attempts+1 "
                "WHERE plan_id=? AND planned_id=?",
                (plan_id, planned_id),
            )
            return row["check_attempts"] + 1

    def reject_checks(self, plan_id, planned_id, errors):
        with self.transaction():
            row = self.db.execute(
                "SELECT check_feedback FROM plan_tasks WHERE plan_id=? AND planned_id=?",
                (plan_id, planned_id),
            ).fetchone()
            history = json.loads(row["check_feedback"]) + list(errors)
            self.db.execute(
                "UPDATE plan_tasks SET check_feedback=? WHERE plan_id=? AND planned_id=?",
                (json.dumps(history), plan_id, planned_id),
            )
            self.event(
                None, "checks_rejected", {"plan": plan_id, "task": planned_id, "errors": errors}
            )

    def record_checks(self, plan_id, planned_id, checks, manager):
        with self.transaction():
            self.db.execute(
                "UPDATE plan_tasks SET checks=?, manager=? WHERE plan_id=? AND planned_id=? "
                "AND checks IS NULL",
                (checks, manager, plan_id, planned_id),
            )
            self.event(None, "checks_recorded", {"plan": plan_id, "task": planned_id})

    def materialize_plan(self, plan_id, specs):
        """Create every planned task and dependency in one transaction (idempotent)."""
        with self.transaction():
            p = self.plan(plan_id)
            if p["state"] == "materialized":
                return {r["planned_id"]: r["task_id"] for r in self.plan_tasks(p["id"])}
            if p["state"] != "proposed":
                raise PermissionError("Only a proposed plan can be materialized")
            rows = {r["planned_id"]: r for r in self.plan_tasks(p["id"])}
            if set(specs) != set(rows) or any(r["checks"] is None for r in rows.values()):
                raise PermissionError("Every planned task needs validated acceptance checks")
            mapping = {}
            for planned_id, spec in specs.items():
                mapping[planned_id] = self._create(spec)
                self.db.execute(
                    "UPDATE plan_tasks SET task_id=? WHERE plan_id=? AND planned_id=?",
                    (mapping[planned_id], p["id"], planned_id),
                )
            self.db.execute("UPDATE plans SET state='materialized' WHERE id=?", (p["id"],))
            self.event(None, "plan_materialized", {"plan": p["id"], "tasks": mapping})
            return mapping

    def recover_plans(self):
        """After a restart, an open General attempt was interrupted, not answered."""
        for p in self.plans("requested"):
            if p["attempt_open"]:
                self.plan_interrupted(p["id"], "coordinator restarted during a General attempt")
