"""Strategic memory (2026-11-19): the master architecture registry, the plan hierarchy, durable
messages between the layers, and decisions, in one store that outlives model sessions.

Before this the platform remembered per run root (objectives, items, tasks, verifications) and
per research cycle (``research_registry``), but nothing above a single goal: no record of a
larger program, of what a goal was for, of what had been built across the roots, or of a
question one layer had put to another. Flash proposed goals one at a time from a digest.

Records (``runs/strategy/strategy.db``; every change is also an ``events`` row):

- **Architecture registry.** ``snapshots`` (root, commit), ``components`` (one row per module
  of a root's main: layer, summary, dependencies, dependents, tests, first and last commit
  seen, present/removed), ``symbols`` (the public classes, functions and methods with their
  signatures and docstring lines), ``capabilities`` (one row per goal of a root: what it
  delivers, its status from the root's own records, the verifying commit, the symbols it
  names), ``alternatives`` (intentional duplicates with their recorded reason). Rows are only
  ever written from repository and root evidence (``registry.py``), never from a model claim.
- **Plan hierarchy.** ``programs`` -> ``initiatives`` -> ``milestones`` -> ``packages``. A
  package is one goal of one root (id ``<root>/<goal key>``): the existing goal pipeline (screen,
  fresh-context review, isolated evaluation author, validation, reserve, admission, planning,
  implementation, review, integration, hidden-test verification) turns it into implementation
  tasks; nothing here bypasses it. Status vocabularies are closed.
- **Messages.** Task-linked, typed, owned (``to_role``), bounded (``hops``, ``deadline``, at most
  MAX_OPEN per objective) and terminal: every message ends ``resolved``, ``deferred``,
  ``rejected`` or ``escalated`` with one of the six outcomes of the master prompt (XIX.6), never
  silently. ``source`` makes ingestion of platform events idempotent.
- **Decisions.** Subject, decision, rationale, evidence, who decided, and what it supersedes.
"""

import json
import re
import sqlite3
import time
from contextlib import contextmanager
from math import log
from pathlib import Path

from ..config import HOME

ROOT = HOME
STRATEGY_DB = ROOT / "runs" / "strategy" / "strategy.db"

STATES = {
    "programs": ("active", "paused", "done", "abandoned"),
    "initiatives": ("proposed", "active", "blocked", "done", "deferred", "abandoned"),
    "milestones": ("planned", "active", "blocked", "done", "deferred", "abandoned"),
    "packages": ("proposed", "evaluating", "rejected", "reserved", "admitted", "running",
                 "verified", "parked", "failed", "abandoned"),
}  # fmt: skip
MESSAGE_KINDS = ("assignment", "acknowledgement", "clarification", "question", "progress",
                 "disagreement", "failure", "research_request", "assistance_request",
                 "verification", "integration_conflict", "architecture_proposal")  # fmt: skip
ROLES = ("worker", "manager", "flash", "operator", "platform", "reviewer")
CHAIN = ("worker", "manager", "flash", "operator")  # who a message escalates to, in order
MESSAGE_STATES = ("open", "answered", "escalated", "resolved", "deferred", "rejected")
OUTCOMES = ("resolution", "revised_plan", "experiment", "deferral", "rejection", "escalation")
OUTCOME_STATE = {"resolution": "resolved", "revised_plan": "resolved", "experiment": "resolved",
                 "deferral": "deferred", "rejection": "rejected", "escalation": "escalated"}
MAX_HOPS = 3  # worker -> manager -> flash -> operator
MAX_OPEN = 3  # open messages to one role about one objective
DEADLINES = {"manager": 3600.0, "flash": 24 * 3600.0, "operator": 7 * 24 * 3600.0}
IN_FLIGHT = ("proposed", "evaluating", "reserved", "admitted", "running")
SETTLED_BAD = ("rejected", "parked", "failed", "abandoned")


def _states(table):
    return ", ".join(f"'{s}'" for s in STATES[table])


SCHEMA = f"""
CREATE TABLE IF NOT EXISTS snapshots(root TEXT NOT NULL, commit_id TEXT NOT NULL, at REAL,
 modules INTEGER, symbols INTEGER, PRIMARY KEY(root, commit_id));
CREATE TABLE IF NOT EXISTS components(root TEXT NOT NULL, path TEXT NOT NULL, layer INTEGER,
 summary TEXT, depends TEXT, dependents TEXT, tests TEXT, lines INTEGER, first_commit TEXT,
 last_commit TEXT, status TEXT NOT NULL CHECK(status IN ('present','removed')), updated REAL,
 PRIMARY KEY(root, path));
CREATE TABLE IF NOT EXISTS symbols(root TEXT NOT NULL, path TEXT NOT NULL, name TEXT NOT NULL,
 kind TEXT, signature TEXT, doc TEXT, commit_id TEXT, PRIMARY KEY(root, path, name));
CREATE TABLE IF NOT EXISTS capabilities(root TEXT NOT NULL, key TEXT NOT NULL, title TEXT,
 summary TEXT, status TEXT, provenance TEXT, commit_id TEXT, symbols TEXT, evidence TEXT,
 updated REAL, PRIMARY KEY(root, key));
CREATE TABLE IF NOT EXISTS alternatives(id INTEGER PRIMARY KEY, root TEXT, subject TEXT NOT NULL,
 existing TEXT NOT NULL, reason TEXT NOT NULL, decided_by TEXT NOT NULL, at REAL);
CREATE TABLE IF NOT EXISTS programs(id TEXT PRIMARY KEY, title TEXT NOT NULL,
 purpose TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ({_states('programs')})),
 created_by TEXT NOT NULL, created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS initiatives(id TEXT PRIMARY KEY, program_id TEXT NOT NULL
 REFERENCES programs(id), title TEXT NOT NULL, purpose TEXT NOT NULL, plan TEXT NOT NULL,
 roots TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ({_states('initiatives')})),
 created_by TEXT NOT NULL, created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS milestones(id TEXT PRIMARY KEY, initiative_id TEXT NOT NULL
 REFERENCES initiatives(id), ordinal INTEGER NOT NULL, title TEXT NOT NULL,
 criteria TEXT NOT NULL, depends TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN
 ({_states('milestones')})), evidence TEXT, created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS packages(id TEXT PRIMARY KEY, milestone_id TEXT NOT NULL
 REFERENCES milestones(id), root TEXT NOT NULL, key TEXT NOT NULL, title TEXT NOT NULL,
 depends TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ({_states('packages')})),
 provenance TEXT, goalgen_run TEXT, detail TEXT, created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY,
 kind TEXT NOT NULL CHECK(kind IN ({", ".join(f"'{k}'" for k in MESSAGE_KINDS)})),
 from_role TEXT NOT NULL, from_agent TEXT NOT NULL, to_role TEXT NOT NULL, root TEXT,
 objective TEXT, item TEXT, commit_id TEXT, subject TEXT NOT NULL, body TEXT NOT NULL,
 evidence TEXT, requested TEXT, status TEXT NOT NULL CHECK(status IN
 ({", ".join(f"'{s}'" for s in MESSAGE_STATES)})), outcome TEXT CHECK(outcome IS NULL OR
 outcome IN ({", ".join(f"'{o}'" for o in OUTCOMES)})), resolution TEXT, resolved_by TEXT,
 parent INTEGER, hops INTEGER NOT NULL, deadline REAL, source TEXT UNIQUE, created REAL,
 updated REAL);
CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY, subject TEXT NOT NULL,
 decision TEXT NOT NULL, rationale TEXT NOT NULL, evidence TEXT, decided_by TEXT NOT NULL,
 supersedes INTEGER, at REAL);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL,
 subject TEXT NOT NULL, data TEXT);
CREATE TABLE IF NOT EXISTS equation_requests(doc_id TEXT NOT NULL, page INTEGER NOT NULL,
 passage_id INTEGER, requested_by TEXT NOT NULL, reason TEXT, reads INTEGER NOT NULL DEFAULT 1,
 status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open','extracted','rejected')),
 created REAL, updated REAL, PRIMARY KEY(doc_id, page));
"""

ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,60}$")
STOP = frozenset("the and for with from that this into are its not but all any each one two "
                 "per when than then over under return returns value values given self cls "
                 "none true false list tuple dict int float str bool new".split())


def tokens(text) -> list[str]:
    """Words of identifiers and prose: snake and camel case split, lower case, short and
    common words dropped, a plural ``s`` removed."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text or ""))
    out = []
    for w in re.findall(r"[A-Za-z][A-Za-z0-9]*", text):
        w = w.lower()
        if len(w) < 3 or w in STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


class StrategyStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or STRATEGY_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    @contextmanager
    def tx(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    def _event(self, kind, subject, **data):
        self.db.execute("INSERT INTO events(at, kind, subject, data) VALUES (?,?,?,?)",
                        (time.time(), kind, subject, json.dumps(data, default=str)))

    def events(self, since=0.0, kind=None) -> list[dict]:
        rows = self.db.execute("SELECT * FROM events WHERE at >= ? AND (? IS NULL OR kind = ?) "
                               "ORDER BY id", (since, kind, kind))
        return [dict(r) | {"data": json.loads(r["data"] or "{}")} for r in rows]

    # ---- plan hierarchy

    @staticmethod
    def _check_id(value):
        if not ID_RE.match(str(value)):
            raise ValueError(f"id {value!r}: lowercase letters, digits and dashes")

    def add_program(self, pid, title, purpose, by) -> str:
        self._check_id(pid)
        now = time.time()
        with self.tx():
            if self.db.execute("SELECT 1 FROM programs WHERE id=?", (pid,)).fetchone():
                raise FileExistsError(f"program {pid} exists")
            self.db.execute("INSERT INTO programs VALUES (?,?,?,?,?,?,?)",
                            (pid, title, purpose, "active", by, now, now))
            self._event("program_added", pid, by=by, title=title)
        return pid

    def add_initiative(self, iid, program, title, purpose, plan: dict, roots, by) -> str:
        self._check_id(iid)
        now = time.time()
        with self.tx():
            if not self.db.execute("SELECT 1 FROM programs WHERE id=?", (program,)).fetchone():
                raise KeyError(f"no program {program}")
            if self.db.execute("SELECT 1 FROM initiatives WHERE id=?", (iid,)).fetchone():
                raise FileExistsError(f"initiative {iid} exists")
            self.db.execute("INSERT INTO initiatives VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (iid, program, title, purpose, json.dumps(plan),
                             json.dumps(sorted(roots)), "active", by, now, now))  # fmt: skip
            self._event("initiative_added", iid, by=by, program=program, title=title)
        return iid

    def add_milestone(self, mid, initiative, ordinal, title, criteria, depends=(), by="") -> str:
        self._check_id(mid)
        now = time.time()
        with self.tx():
            if not self.db.execute("SELECT 1 FROM initiatives WHERE id=?",
                                   (initiative,)).fetchone():  # fmt: skip
                raise KeyError(f"no initiative {initiative}")
            for d in depends:
                row = self.db.execute("SELECT initiative_id FROM milestones WHERE id=?",
                                      (d,)).fetchone()  # fmt: skip
                if row is None:
                    raise KeyError(f"milestone {mid} depends on unknown milestone {d}")
            if self.db.execute("SELECT 1 FROM milestones WHERE id=?", (mid,)).fetchone():
                raise FileExistsError(f"milestone {mid} exists")
            self.db.execute("INSERT INTO milestones VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (mid, initiative, int(ordinal), title, criteria,
                             json.dumps(list(depends)), "planned", None, now, now))  # fmt: skip
            self._event("milestone_added", mid, by=by, initiative=initiative, title=title)
        return mid

    def add_package(self, milestone, root, key, title, depends=(), provenance=None,
                    goalgen_run=None, by="") -> str:  # fmt: skip
        pid = f"{root}/{key}"
        now = time.time()
        with self.tx():
            if not self.db.execute("SELECT 1 FROM milestones WHERE id=?",
                                   (milestone,)).fetchone():  # fmt: skip
                raise KeyError(f"no milestone {milestone}")
            for d in depends:
                if not self.db.execute("SELECT 1 FROM packages WHERE id=?", (d,)).fetchone():
                    raise KeyError(f"package {pid} depends on unknown package {d}")
            if self.db.execute("SELECT 1 FROM packages WHERE id=?", (pid,)).fetchone():
                raise FileExistsError(f"package {pid} exists")
            self.db.execute("INSERT INTO packages VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                            (pid, milestone, root, key, title, json.dumps(list(depends)),
                             "proposed", provenance, goalgen_run, "", now, now))  # fmt: skip
            self.db.execute("UPDATE milestones SET status='active', updated=? WHERE id=? AND "
                            "status='planned'", (now, milestone))
            self._event("package_added", pid, by=by, milestone=milestone, title=title)
        return pid

    def set_state(self, table, rid, state, detail="", by="platform", evidence=None) -> bool:
        """Move a plan record to ``state``; False when it already was there."""
        if state not in STATES[table]:
            raise ValueError(f"{table}: state {state!r} not in {STATES[table]}")
        with self.tx():
            row = self.db.execute(f"SELECT status FROM {table} WHERE id=?", (rid,)).fetchone()
            if row is None:
                raise KeyError(f"no {table[:-1]} {rid}")
            if row["status"] == state and table != "packages":
                return False
            if row["status"] == state and table == "packages":
                self.db.execute("UPDATE packages SET detail=? WHERE id=?", (detail[:500], rid))
                return False
            extra, args = "", [state, time.time()]
            if table == "packages":
                extra, args = ", detail=?", args + [detail[:500]]
            elif table == "milestones" and evidence is not None:
                extra, args = ", evidence=?", args + [json.dumps(evidence, default=str)]
            self.db.execute(f"UPDATE {table} SET status=?, updated=?{extra} WHERE id=?",
                            (*args, rid))
            self._event(f"{table[:-1]}_state", rid, before=row["status"], after=state, by=by,
                        detail=detail[:300])  # fmt: skip
        return True

    def program(self, pid):
        return self._one("programs", pid)

    def initiative(self, iid):
        row = self._one("initiatives", iid)
        return row | {"plan": json.loads(row["plan"]), "roots": json.loads(row["roots"])}

    def _one(self, table, rid):
        row = self.db.execute(f"SELECT * FROM {table} WHERE id=?", (rid,)).fetchone()
        if row is None:
            raise KeyError(f"no {table[:-1]} {rid}")
        return dict(row)

    def rows(self, table, where="1", args=()) -> list[dict]:
        out = []
        for r in self.db.execute(f"SELECT * FROM {table} WHERE {where} ORDER BY rowid", args):
            row = dict(r)
            for k in ("depends", "plan", "roots", "evidence", "symbols", "dependents", "tests"):
                if k in row and isinstance(row[k], str) and row[k][:1] in "[{":
                    row[k] = json.loads(row[k])
            out.append(row)
        return out

    def milestones(self, initiative=None):
        if initiative is None:
            return self.rows("milestones")
        return sorted(self.rows("milestones", "initiative_id=?", (initiative,)),
                      key=lambda m: m["ordinal"])

    def packages(self, milestone=None, root=None):
        if milestone is not None:
            return self.rows("packages", "milestone_id=?", (milestone,))
        if root is not None:
            return self.rows("packages", "root=?", (root,))
        return self.rows("packages")

    def ready_milestones(self) -> list[dict]:
        """Milestones of active initiatives whose prerequisites are done and that have no
        package in flight: the next dependency-aware steps."""
        done = {m["id"] for m in self.milestones() if m["status"] == "done"}
        out = []
        for m in self.milestones():
            ini = self._one("initiatives", m["initiative_id"])
            if ini["status"] not in ("active", "blocked") or m["status"] not in ("planned",
                                                                                "active"):
                continue
            if any(d not in done for d in m["depends"]):
                continue
            # without declared dependencies a milestone waits for every earlier one of its
            # initiative (live 2026-11-19: Flash ordered three milestones and declared none;
            # all three were reported ready while the first was in flight)
            if not m["depends"] and any(
                    e["status"] != "done" for e in self.milestones(m["initiative_id"])
                    if e["ordinal"] < m["ordinal"]):  # fmt: skip
                continue
            if any(p["status"] in IN_FLIGHT for p in self.packages(m["id"])):
                continue
            out.append(m)
        return out

    # ---- messages

    def post(self, kind, from_role, from_agent, to_role, subject, body, *, root=None,
             objective=None, item=None, commit=None, evidence=None, requested="", parent=None,
             source=None, deadline=None) -> int:  # fmt: skip
        """A new message (idempotent on ``source``: the existing id is returned)."""
        if kind not in MESSAGE_KINDS:
            raise ValueError(f"message kind {kind!r} not in {MESSAGE_KINDS}")
        if from_role not in ROLES or to_role not in ROLES:
            raise ValueError(f"roles must be in {ROLES}")
        if not str(subject).strip() or not str(body).strip():
            raise ValueError("a message needs a subject and a body")
        now = time.time()
        with self.tx():
            if source is not None:
                row = self.db.execute("SELECT id FROM messages WHERE source=?",
                                      (source,)).fetchone()  # fmt: skip
                if row is not None:
                    return int(row["id"])
            hops = 0
            if parent is not None:
                prow = self.db.execute("SELECT hops FROM messages WHERE id=?",
                                       (parent,)).fetchone()  # fmt: skip
                if prow is None:
                    raise KeyError(f"no message {parent}")
                hops = prow["hops"] + 1
            if hops > MAX_HOPS:
                raise PermissionError(f"message chain longer than {MAX_HOPS} hops")
            if objective is not None and to_role != "operator":
                n = self.db.execute("SELECT COUNT(*) FROM messages WHERE objective=? AND "
                                    "root IS ? AND to_role=? AND status='open'",
                                    (objective, root, to_role)).fetchone()[0]  # fmt: skip
                if n >= MAX_OPEN:
                    raise PermissionError(f"{n} open messages to {to_role} about {objective}")
            cur = self.db.execute(
                "INSERT INTO messages(kind, from_role, from_agent, to_role, root, objective, "
                "item, commit_id, subject, body, evidence, requested, status, parent, hops, "
                "deadline, source, created, updated) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,"
                "?)", (kind, from_role, from_agent, to_role, root, objective, item, commit,
                       str(subject)[:300], str(body)[:12000],
                       json.dumps(evidence or {}, default=str), str(requested)[:2000], "open",
                       parent, hops, deadline if deadline is not None else
                       now + DEADLINES.get(to_role, 24 * 3600.0), source, now, now))  # fmt: skip
            mid = int(cur.lastrowid)
            self._event("message", str(mid), type=kind, frm=from_role, to=to_role,
                        objective=objective, parent=parent)  # fmt: skip
        return mid

    def message(self, mid) -> dict:
        row = self.db.execute("SELECT * FROM messages WHERE id=?", (mid,)).fetchone()
        if row is None:
            raise KeyError(f"no message {mid}")
        return dict(row) | {"evidence": json.loads(row["evidence"] or "{}")}

    def inbox(self, role, statuses=("open",)) -> list[dict]:
        marks = ",".join("?" * len(statuses))
        rows = self.db.execute(f"SELECT id FROM messages WHERE to_role=? AND status IN ({marks}) "
                               "ORDER BY id", (role, *statuses))
        return [self.message(r["id"]) for r in rows]

    def thread(self, mid) -> list[dict]:
        """The message, its ancestors and its replies, oldest first."""
        root = self.message(mid)
        while root["parent"] is not None:
            root = self.message(root["parent"])
        out, todo = [], [root["id"]]
        while todo:
            m = self.message(todo.pop(0))
            out.append(m)
            todo += [r["id"] for r in self.db.execute("SELECT id FROM messages WHERE parent=? "
                                                      "ORDER BY id", (m["id"],))]
        return out

    def answer(self, mid, by, text):
        """A reply that does not close the issue (the asker continues); recorded."""
        with self.tx():
            m = self.db.execute("SELECT status FROM messages WHERE id=?", (mid,)).fetchone()
            if m is None or m["status"] != "open":
                raise PermissionError(f"message {mid} is not open")
            self.db.execute("UPDATE messages SET status='answered', resolution=?, resolved_by=?, "
                            "updated=? WHERE id=?", (str(text)[:12000], by, time.time(), mid))
            self._event("message_answered", str(mid), by=by)

    def resolve(self, mid, by, outcome, text):
        """Close a message with one of the six outcomes (``escalation`` only via escalate)."""
        if outcome not in OUTCOMES or outcome == "escalation":
            raise ValueError(f"outcome must be one of {OUTCOMES[:-1]} (use escalate)")
        if len(str(text).strip()) < 20:
            raise ValueError("a resolution states what was decided and why")
        with self.tx():
            m = self.db.execute("SELECT status FROM messages WHERE id=?", (mid,)).fetchone()
            if m is None or m["status"] not in ("open", "answered"):
                raise PermissionError(f"message {mid} is not open")
            self.db.execute("UPDATE messages SET status=?, outcome=?, resolution=?, "
                            "resolved_by=?, updated=? WHERE id=?",
                            (OUTCOME_STATE[outcome], outcome, str(text)[:12000], by, time.time(),
                             mid))  # fmt: skip
            self._event("message_resolved", str(mid), by=by, outcome=outcome)

    def escalate(self, mid, by, reason, evidence=None) -> int:
        """Pass a message to the next role of the chain (bounded by MAX_HOPS); the original is
        closed ``escalated`` and the new message carries its content and the reason."""
        m = self.message(mid)
        if m["status"] not in ("open", "answered"):
            raise PermissionError(f"message {mid} is not open")
        role = m["to_role"]
        if role not in CHAIN or CHAIN.index(role) == len(CHAIN) - 1:
            raise PermissionError(f"no role above {role}")
        nxt = CHAIN[CHAIN.index(role) + 1]
        child = self.post(m["kind"], role, by, nxt, m["subject"],
                          m["body"] + f"\n\nESCALATED BY {by} ({role}): {reason}",
                          root=m["root"], objective=m["objective"], item=m["item"],
                          commit=m["commit_id"], evidence={**m["evidence"], **(evidence or {})},
                          requested=m["requested"], parent=mid)  # fmt: skip
        with self.tx():
            self.db.execute("UPDATE messages SET status='escalated', outcome='escalation', "
                            "resolution=?, resolved_by=?, updated=? WHERE id=?",
                            (f"escalated to {nxt} as message {child}: {reason}"[:2000], by,
                             time.time(), mid))  # fmt: skip
        return child

    def expire(self, now=None) -> list[int]:
        """Messages past their deadline are escalated with the reason (a worker's or manager's
        unanswered question reaches the next role; Flash's reaches the operator). Operator
        messages never expire. Returns the new message ids."""
        now = time.time() if now is None else now
        out = []
        for r in self.db.execute("SELECT id, to_role FROM messages WHERE status='open' AND "
                                 "deadline < ? AND to_role != 'operator'", (now,)).fetchall():
            try:
                out.append(self.escalate(r["id"], "platform (deadline)",
                                         f"no answer from {r['to_role']} by the deadline"))
            except PermissionError:
                continue
        return out

    # ---- equation extraction requests (2026-11-19)

    def request_equation(self, doc_id, page, passage_id, by, reason="read with an equation"):
        """A page whose formulas a strategic session needed: queued for page-vision extraction
        (two-extractor agreement, math_store) in priority of how often it was read."""
        now = time.time()
        with self.tx():
            self.db.execute("INSERT INTO equation_requests(doc_id, page, passage_id, requested_by,"
                            " reason, created, updated) VALUES (?,?,?,?,?,?,?) ON CONFLICT(doc_id,"
                            " page) DO UPDATE SET reads = reads + 1, updated = excluded.updated",
                            (doc_id, int(page), passage_id, by, reason, now, now))  # fmt: skip

    def equation_queue(self, status="open") -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM equation_requests WHERE status=? ORDER BY reads DESC, created",
            (status,))]  # fmt: skip

    # ---- decisions and alternatives

    def decide(self, subject, decision, rationale, by, evidence=None, supersedes=None) -> int:
        if len(str(rationale).strip()) < 20:
            raise ValueError("a decision needs its rationale")
        with self.tx():
            cur = self.db.execute("INSERT INTO decisions(subject, decision, rationale, evidence, "
                                  "decided_by, supersedes, at) VALUES (?,?,?,?,?,?,?)",
                                  (subject, decision, rationale,
                                   json.dumps(evidence or {}, default=str), by, supersedes,
                                   time.time()))  # fmt: skip
            self._event("decision", subject, by=by, id=cur.lastrowid)
        return int(cur.lastrowid)

    def decisions(self, subject_prefix="") -> list[dict]:
        return [dict(r) | {"evidence": json.loads(r["evidence"] or "{}")} for r in
                self.db.execute("SELECT * FROM decisions WHERE subject LIKE ? ORDER BY id",
                                (subject_prefix + "%",))]  # fmt: skip

    def allow_alternative(self, root, subject, existing, reason, by) -> int:
        if len(str(reason).strip()) < 30:
            raise ValueError("an intentional alternative needs its reason (benchmark, "
                             "comparison, reliability, or an architectural requirement)")
        with self.tx():
            cur = self.db.execute("INSERT INTO alternatives(root, subject, existing, reason, "
                                  "decided_by, at) VALUES (?,?,?,?,?,?)",
                                  (root, subject, existing, reason, by, time.time()))
            self._event("alternative", subject, root=root, existing=existing, by=by)
        return int(cur.lastrowid)

    # ---- architecture registry (written by registry.py from repository evidence)

    def has_snapshot(self, root, commit) -> bool:
        return self.db.execute("SELECT 1 FROM snapshots WHERE root=? AND commit_id=?",
                               (root, commit)).fetchone() is not None  # fmt: skip

    def record_snapshot(self, root, commit, modules: list[dict], symbols: list[dict]) -> dict:
        """Replace a root's module and symbol records with those of ``commit``; modules no
        longer present are kept as ``removed``. Returns what changed."""
        now = time.time()
        with self.tx():
            before = {r["path"]: dict(r) for r in self.db.execute(
                "SELECT * FROM components WHERE root=?", (root,))}  # fmt: skip
            seen = set()
            for m in modules:
                seen.add(m["path"])
                old = before.get(m["path"])
                self.db.execute(
                    "INSERT OR REPLACE INTO components VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (root, m["path"], m["layer"], m["summary"], json.dumps(m["depends"]),
                     json.dumps(m["dependents"]), json.dumps(m["tests"]), m["lines"],
                     old["first_commit"] if old and old["status"] == "present" else commit,
                     commit, "present", now))  # fmt: skip
            removed = [p for p, r in before.items() if p not in seen and r["status"] == "present"]
            for p in removed:
                self.db.execute("UPDATE components SET status='removed', updated=? WHERE root=? "
                                "AND path=?", (now, root, p))
            self.db.execute("DELETE FROM symbols WHERE root=?", (root,))
            self.db.executemany("INSERT OR REPLACE INTO symbols VALUES (?,?,?,?,?,?,?)",
                                [(root, s["path"], s["name"], s["kind"], s["signature"],
                                  s["doc"], commit) for s in symbols])  # fmt: skip
            self.db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?,?)",
                            (root, commit, now, len(modules), len(symbols)))
            added = [p for p in seen if p not in before or before[p]["status"] != "present"]
            self._event("snapshot", root, commit=commit, modules=len(modules),
                        symbols=len(symbols), added=added, removed=removed)  # fmt: skip
        return {"added": sorted(added), "removed": sorted(removed)}

    def set_capability(self, root, key, title, summary, status, provenance, commit, symbols,
                       evidence) -> bool:  # fmt: skip
        """Upsert one capability; True when its status changed (an event is recorded)."""
        with self.tx():
            old = self.db.execute("SELECT status FROM capabilities WHERE root=? AND key=?",
                                  (root, key)).fetchone()  # fmt: skip
            self.db.execute("INSERT OR REPLACE INTO capabilities VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (root, key, title, summary[:1500], status, provenance, commit,
                             json.dumps(sorted(symbols)), json.dumps(evidence, default=str),
                             time.time()))  # fmt: skip
            changed = old is None or old["status"] != status
            if changed:
                self._event("capability", f"{root}/{key}", before=old["status"] if old else None,
                            after=status, commit=commit)  # fmt: skip
        return changed

    def components(self, root=None, present=True):
        where = ("root=? AND " if root else "") + ("status='present'" if present else "1")
        return self.rows("components", where, (root,) if root else ())

    def symbols(self, root=None):
        return self.rows("symbols", "root=?" if root else "1", (root,) if root else ())

    def capabilities(self, root=None):
        return self.rows("capabilities", "root=?" if root else "1", (root,) if root else ())

    def similar(self, text, root=None, k=8, extra_names=()) -> list[dict]:
        """What already exists, is planned or is being built that resembles ``text``: public
        symbols, capabilities (goals of every state) and work packages, ranked by the summed
        inverse document frequency of shared words; an exact name match of a symbol is always
        first. Deterministic evidence for a duplication check, not a verdict."""
        docs = []
        for s in self.symbols(root):
            docs.append(("symbol", f"{s['root']}:{s['path']}::{s['name']}",
                         f"{s['name']} {s['signature']} {s['doc']} {s['path']}", s["name"],
                         s["signature"]))  # fmt: skip
        for c in self.capabilities(root):
            docs.append(("capability", f"{c['root']}/{c['key']} [{c['status']}]",
                         f"{c['key']} {c['title']} {c['summary']}", c["key"], c["title"]))
        for p in self.packages(root=root) if root else self.packages():
            docs.append(("package", f"{p['id']} [{p['status']}]", f"{p['key']} {p['title']}",
                         p["key"], p["title"]))  # fmt: skip
        if not docs:
            return []
        bags = [set(tokens(d[2])) for d in docs]
        df = {}
        for bag in bags:
            for w in bag:
                df[w] = df.get(w, 0) + 1
        query = set(tokens(text))
        names = {str(n).split("(")[0].split(".")[-1] for n in extra_names}
        scored = []
        for d, bag in zip(docs, bags, strict=True):
            shared = query & bag
            score = sum(log(1 + len(docs) / df[w]) for w in shared)
            exact = d[0] == "symbol" and d[3] in names
            if exact:
                score += 100.0
            if score > 0:
                scored.append({"kind": d[0], "where": d[1], "score": round(score, 2),
                               "shared": sorted(shared)[:8], "detail": d[4][:160],
                               "exact_name": exact})  # fmt: skip
        scored.sort(key=lambda r: (-r["score"], r["where"]))
        return scored[:k]

    def alternatives(self, root=None):
        return self.rows("alternatives", "root=?" if root else "1", (root,) if root else ())
