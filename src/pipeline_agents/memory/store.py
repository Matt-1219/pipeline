"""Layered agent memory with provenance and exact invalidation (D217, 2026-11-21).

The Elephant-Goldfish evaluation (docs/FRAMEWORK_EVALUATIONS.md) adopted two principles: memory
is curated from durable records (never transcripts), and reviewers stay goldfish (no memory).
This store holds the layers the platform lacked:

- **agent** memory (``agent:<name>``): conventions, tool limits, pitfalls of one agent's role;
- **shared project** memory (``root:<root>``, ``module:<root>/<path>``): verified facts about the
  code, conventions, decisions, known defects, interface contracts.

(Task memory stays in ``objectives.db`` checkpoints and drafts; strategic memory in
``strategy.db``.) The rules:

- every entry has **provenance** (author, the records it came from) and a **basis**: the commit
  and the blob hash of each file it describes;
- invalidation is exact and lazy: at retrieval an entry whose basis blobs differ from the root's
  current ``main`` is **stale**; a stale entry is never served as fact (it is shown as possibly
  outdated, below the current ones), so repository evidence wins;
- writes are transactional and append-only (``history``); duplicates (same scope, normalized
  text) are merged; an entry about the same subject that disagrees with an active one is
  **conflicted** (both shown, with the conflict); nobody overwrites another author's entry
  (``supersede`` is the author's or a manager's);
- retrieval is ranked (term overlap with the query, verified first, recency) and budgeted; every
  served entry is logged (``serves``), so its effect can be measured.

Kinds of knowledge are kept apart (2026-12-01):

- a **hypothesis** (what a coding agent reports on the peer channel, an unverified suggestion)
  becomes a **fact** only when someone other than its author with curating authority (a
  manager, the strategic planner, the operator) verifies it, with the evidence recorded;
- only those curators record **decision** entries (binding decisions themselves live in the
  run root's ``decisions.db``, see ``engineering/binding.py``; memory only remembers them);
- ranking puts relevant entries first, then by authority: a verified entry above an unverified
  one, a hypothesis last, so a newer suggestion never outranks verified knowledge;
- an unverified entry that disagrees with a *verified* one does not demote it: the newcomer is
  marked conflicted, the verified entry stays active;
- an agent's own scope (``agent:<name>``) is private: another coding agent cannot read it
  (curators can).
"""

import hashlib
import json
import re
import sqlite3
import subprocess
import time
from pathlib import Path

# D230: live 11-21 the first agent-scope serve gave a tinydb task two pitfalls about numkit input
# validation (zero terms in common); an entry from another root needs this many shared terms
CROSS_ROOT_MIN_OVERLAP = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries(id INTEGER PRIMARY KEY, created REAL NOT NULL, root TEXT,
    scope TEXT NOT NULL, kind TEXT NOT NULL, subject TEXT NOT NULL, text TEXT NOT NULL,
    author TEXT NOT NULL, provenance TEXT NOT NULL DEFAULT '{}', basis_commit TEXT,
    basis TEXT NOT NULL DEFAULT '{}', verified_by TEXT, status TEXT NOT NULL DEFAULT 'active',
    supersedes INTEGER, conflicts_with INTEGER, dedup TEXT UNIQUE);
CREATE INDEX IF NOT EXISTS entries_scope ON entries(scope, status);
CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, entry_id INTEGER NOT NULL,
    time REAL NOT NULL, action TEXT NOT NULL, by TEXT NOT NULL, detail TEXT);
CREATE TABLE IF NOT EXISTS serves(id INTEGER PRIMARY KEY, entry_id INTEGER NOT NULL,
    time REAL NOT NULL, agent TEXT, task TEXT, stale INTEGER NOT NULL DEFAULT 0);
"""
KINDS = ("fact", "hypothesis", "decision", "convention", "pitfall")
try:
    from ..models import MANAGERS as _CONFIGURED_MANAGERS
except ImportError:  # pragma: no cover
    _CONFIGURED_MANAGERS = ()
# identities that may curate memory: the regional managers, the strategic planner, the operator
# and an external operator agent
MANAGERS = (*_CONFIGURED_MANAGERS, "flash", "operator", "claude")
STOP = set("the a an of to in on for and or is are be it this that with as by at from not".split())


def _authority(entry: dict) -> int:
    """Rank of an entry's standing: verified > recorded by a curator > unverified > hypothesis;
    an entry contesting verified knowledge ranks below every unverified one."""
    if entry["kind"] == "hypothesis":
        return 0
    if entry["verified_by"]:
        return 3
    if entry["status"] == "conflicted":
        return 0
    return 2 if entry["author"] in MANAGERS else 1


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _terms(text: str) -> set:
    return {w for w in re.findall(r"[a-z_][a-z0-9_]{2,}", str(text).lower()) if w not in STOP}


def blob_shas(repo: Path, commit: str, paths) -> dict:
    """{path: blob sha at commit} (None for a path that does not exist there)."""
    out = {}
    for path in sorted(set(paths)):
        res = subprocess.run(["git", "-C", str(repo), "rev-parse", f"{commit}:{path}"],
                             capture_output=True, text=True)  # fmt: skip
        out[path] = res.stdout.strip() if res.returncode == 0 else None
    return out


class MemoryStore:
    def __init__(self, path: Path, clock=time.time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.executescript(SCHEMA)
        self.clock = clock

    def close(self):
        self.db.close()

    def _log(self, entry_id, action, by, detail=""):
        self.db.execute("INSERT INTO history(entry_id, time, action, by, detail) "
                        "VALUES(?,?,?,?,?)", (entry_id, self.clock(), action, by,
                                              str(detail)[:2000]))  # fmt: skip

    def entry(self, entry_id) -> dict | None:
        row = self.db.execute("SELECT * FROM entries WHERE id=?", (entry_id,)).fetchone()
        return self._row(row) if row else None

    @staticmethod
    def _row(row) -> dict:
        d = dict(row)
        d["provenance"], d["basis"] = json.loads(d["provenance"]), json.loads(d["basis"])
        return d

    # ---- writing

    def add(self, *, scope, kind, subject, text, author, root=None, provenance=None,
            repo: Path | None = None, commit=None, paths=(), verified_by=None) -> dict:
        """Add an entry (or return the existing duplicate). Returns {"id", "status",
        "duplicate", "conflicts_with"}."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if kind == "decision" and author not in MANAGERS:
            raise PermissionError("only a manager, the strategic planner or the operator "
                                  "records a decision")
        if verified_by is not None and (verified_by == author or verified_by not in MANAGERS):
            raise PermissionError("an entry is verified by a curator other than its author")
        if not scope or ":" not in scope:
            raise ValueError("scope is agent:<name>, root:<root> or module:<root>/<path>")
        text, subject = str(text).strip(), str(subject).strip()
        if len(text) < 15 or not subject:
            raise ValueError("an entry needs a subject and a precise text")
        if kind in ("fact", "pitfall", "convention") and paths and not commit:
            raise ValueError("an entry about code needs the commit it was true at")
        basis = blob_shas(repo, commit, paths) if (repo and commit and paths) else {}
        dedup = hashlib.sha256(f"{scope}|{_norm(text)}".encode()).hexdigest()
        self.db.execute("BEGIN IMMEDIATE")
        try:
            dup = self.db.execute("SELECT id, status FROM entries WHERE dedup=?",
                                  (dedup,)).fetchone()  # fmt: skip
            if dup is not None:
                self.db.execute("COMMIT")
                return {"id": dup["id"], "status": dup["status"], "duplicate": True,
                        "conflicts_with": None}  # fmt: skip
            rival = self.db.execute(
                "SELECT id, verified_by FROM entries WHERE scope=? AND lower(subject)=lower(?) "
                "AND status='active' AND kind IN (?, 'fact', 'hypothesis') ORDER BY id DESC "
                "LIMIT 1", (scope, subject, kind)).fetchone()  # fmt: skip
            status = "conflicted" if rival is not None else "active"
            # an unverified entry never demotes verified knowledge: only the newcomer is marked
            protect = rival is not None and rival["verified_by"] and verified_by is None
            cur = self.db.execute(
                "INSERT INTO entries(created, root, scope, kind, subject, text, author, "
                "provenance, basis_commit, basis, verified_by, status, conflicts_with, dedup) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (self.clock(), root, scope, kind, subject[:200], text[:3000], author,
                 json.dumps(provenance or {}), commit, json.dumps(basis), verified_by, status,
                 rival["id"] if rival else None, dedup))  # fmt: skip
            eid = cur.lastrowid
            self._log(eid, "add", author, f"status {status}")
            if rival is not None and not protect:
                self.db.execute("UPDATE entries SET status='conflicted', conflicts_with=? "
                                "WHERE id=?", (eid, rival["id"]))  # fmt: skip
                self._log(rival["id"], "conflict", author, f"entry {eid} disagrees")
            elif rival is not None:
                self._log(rival["id"], "contested", author,
                          f"unverified entry {eid} disagrees; this verified entry stands")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return {"id": eid, "status": status, "duplicate": False,
                "conflicts_with": rival["id"] if rival else None}  # fmt: skip

    def verify(self, entry_id, by, evidence: str) -> dict:
        """A curator other than the author confirms an entry with evidence (a test run, a
        review, a commit). A hypothesis becomes a fact."""
        entry = self.entry(entry_id)
        if entry is None:
            raise ValueError(f"no entry {entry_id}")
        if by not in MANAGERS or by == entry["author"]:
            raise PermissionError("an entry is verified by a curator other than its author")
        if len(str(evidence).strip()) < 10:
            raise ValueError("verification needs its evidence")
        kind = "fact" if entry["kind"] == "hypothesis" else entry["kind"]
        self.db.execute("UPDATE entries SET verified_by=?, kind=? WHERE id=?",
                        (by, kind, entry_id))  # fmt: skip
        self._log(entry_id, "verified", by, str(evidence).strip()[:2000])
        return self.entry(entry_id)

    def supersede(self, old_id, by, **new) -> dict:
        """Replace an entry: only its author or a manager may; the old one is retired."""
        old = self.entry(old_id)
        if old is None:
            raise ValueError(f"no entry {old_id}")
        if by != old["author"] and by not in MANAGERS:
            raise PermissionError(f"{by} may not supersede an entry of {old['author']}")
        out = self.add(author=by, scope=new.pop("scope", old["scope"]),
                       kind=new.pop("kind", old["kind"]),
                       subject=new.pop("subject", old["subject"]), root=old["root"], **new)
        self.db.execute("UPDATE entries SET status='retired' WHERE id=?", (old_id,))
        self.db.execute("UPDATE entries SET supersedes=?, status='active', conflicts_with=NULL "
                        "WHERE id=?", (old_id, out["id"]))  # fmt: skip
        self._log(old_id, "superseded", by, f"by {out['id']}")
        return {**out, "status": "active"}

    def resolve_conflict(self, keep_id, by):
        """A manager settles a conflict: ``keep_id`` stays active, the rival is retired."""
        if by not in MANAGERS:
            raise PermissionError("only a manager settles a memory conflict")
        keep = self.entry(keep_id)
        rival = keep and keep["conflicts_with"]
        self.db.execute("UPDATE entries SET status='active', conflicts_with=NULL WHERE id=?",
                        (keep_id,))  # fmt: skip
        if rival:
            self.db.execute("UPDATE entries SET status='retired' WHERE id=?", (rival,))
            self._log(rival, "retired", by, f"conflict settled for {keep_id}")
        self._log(keep_id, "kept", by, "conflict settled")

    # ---- reading

    def freshness(self, entry: dict, repo: Path | None, commit: str | None) -> str:
        """``current`` | ``stale`` (a basis file changed or vanished) | ``unbased``."""
        if not entry["basis"]:
            return "unbased"
        if repo is None or commit is None:
            return "current"
        now = blob_shas(repo, commit, entry["basis"])
        return "current" if now == entry["basis"] else "stale"

    def retrieve(self, scopes, query="", *, repo=None, commit=None, budget=2500, agent=None,
                 task=None, limit=12, root=None) -> list[dict]:
        """Ranked entries of ``scopes`` (active and conflicted), each with ``freshness``;
        stale ones are marked and ranked last. Serves are logged. With ``root`` (the requesting
        task's run root), an entry recorded under another root is served only when it shares at
        least ``CROSS_ROOT_MIN_OVERLAP`` terms with the query (D230)."""
        if not scopes:
            return []
        private = [s for s in scopes if s.startswith("agent:") and s != f"agent:{agent}"]
        if private and agent is not None and agent not in MANAGERS:  # None: the platform
            raise PermissionError(f"{agent!r} may not read another agent's memory: {private}")
        marks = ",".join("?" * len(scopes))
        rows = [self._row(r) for r in self.db.execute(
            f"SELECT * FROM entries WHERE scope IN ({marks}) AND status IN "
            "('active','conflicted')", tuple(scopes))]  # fmt: skip
        q = _terms(query)
        scored = []
        for e in rows:
            e["freshness"] = self.freshness(e, repo, commit)
            overlap = len(q & _terms(e["subject"] + " " + e["text"])) if q else 0
            if root is not None and e["root"] and e["root"] != root and (
                    overlap < CROSS_ROOT_MIN_OVERLAP):  # fmt: skip
                continue  # D230: another repository's lesson with nothing in common
            score = (e["freshness"] != "stale", overlap > 0, _authority(e), overlap,
                     e["created"])  # fmt: skip
            scored.append((score, e))
        scored.sort(key=lambda x: x[0], reverse=True)
        out, used = [], 0
        for _, e in scored[:limit]:
            size = len(e["text"]) + len(e["subject"]) + 60
            if used + size > budget:
                break
            used += size
            out.append(e)
            self.db.execute("INSERT INTO serves(entry_id, time, agent, task, stale) "
                            "VALUES(?,?,?,?,?)", (e["id"], self.clock(), agent, task,
                                                  int(e["freshness"] == "stale")))
        return out

    @staticmethod
    def render(entries) -> str:
        if not entries:
            return ""
        lines = []
        for e in entries:
            tags = [e["kind"]]
            if e["freshness"] == "stale":
                tags.append("POSSIBLY OUTDATED: the code it describes changed since")
            if e["status"] == "conflicted":
                tags.append(f"CONFLICTS with #{e['conflicts_with']}")
            if e["verified_by"]:
                tags.append(f"verified: {e['verified_by']}")
            src = ", ".join(sorted(e["basis"])) or "no code basis"
            lines.append(f"- #{e['id']} [{'; '.join(tags)}] {e['subject']}: {e['text'][:600]} "
                         f"(by {e['author']}; {src})")
        return ("MEMORY (shared notes of earlier agents, with their sources; the repository is "
                "the authority when they disagree):\n" + "\n".join(lines))

    def stats(self) -> dict:
        out = {f"entries:{r['status']}": r["n"] for r in self.db.execute(
            "SELECT status, COUNT(*) AS n FROM entries GROUP BY status")}  # fmt: skip
        out["serves"] = self.db.execute("SELECT COUNT(*) FROM serves").fetchone()[0]
        out["stale_serves"] = self.db.execute("SELECT COUNT(*) FROM serves WHERE stale=1"
                                              ).fetchone()[0]  # fmt: skip
        return out
