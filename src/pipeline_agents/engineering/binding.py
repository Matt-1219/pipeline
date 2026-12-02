"""Binding decisions: recorded, scoped, enforceable decisions of the hierarchy.

Levels of authority, highest first:

``operator``
    The person running the platform (``pipeline driver decide``).
``strategic``
    The strategic planner, through its operator-initiated windows.
``manager``
    A regional manager (an adjudication, a settled dispute, a design ruling).

Coding agents cannot record binding decisions. What they say to each other (the peer
channel), a reviewer's finding or a memory hypothesis is a *suggestion*: it informs work and
never overrides a decision.

A decision has a **scope** (an objective, or the whole run root; optionally a set of paths),
**provenance** (author, authority, where it came from), and optionally **compliance checks**:
pytest source that states the decision executably. Its ``enforce`` mode:

- ``preserve`` (default): a change must not break it. At the gate, a candidate whose decision
  checks pass on its base and fail on the candidate is rejected, whatever else passes.
- ``require``: work in its scope must satisfy it. A candidate that touches the decision's
  paths fails the gate while the checks fail on it, and an objective in its scope is not
  verified until they pass on main.

A passing ordinary test suite never overrides a decision: the checks run in addition to the
acceptance tests and decide on their own. Decisions are append-only; one is replaced only by a
later decision that names it in ``supersedes`` with at least the same authority, or revoked
with a reason. A new decision whose checks contradict an active decision in the same scope
(the same constant call expected to give different results) is refused unless it supersedes
that decision. Every delivery of active decisions to a task is acknowledged (recorded with
the task and its generation), and every compliance evaluation is recorded.
"""

from __future__ import annotations

import ast
import json
import sqlite3
import time
from pathlib import Path

from .dependencies import contradiction_problems

AUTHORITY = {"operator": 3, "strategic": 2, "manager": 1}
ENFORCE = ("preserve", "require")
SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions(
 id INTEGER PRIMARY KEY, created REAL NOT NULL, author TEXT NOT NULL, authority TEXT NOT NULL,
 objective TEXT, paths TEXT NOT NULL DEFAULT '[]', text TEXT NOT NULL,
 rationale TEXT NOT NULL, checks TEXT NOT NULL DEFAULT '', enforce TEXT NOT NULL,
 status TEXT NOT NULL DEFAULT 'active', supersedes INTEGER, superseded_by INTEGER,
 provenance TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS acknowledgements(
 decision INTEGER NOT NULL, task TEXT NOT NULL, generation INTEGER NOT NULL,
 agent TEXT, time REAL NOT NULL, PRIMARY KEY(decision, task, generation));
CREATE TABLE IF NOT EXISTS compliance(
 id INTEGER PRIMARY KEY, decision INTEGER NOT NULL, subject TEXT NOT NULL,
 commit_id TEXT NOT NULL, outcome TEXT NOT NULL, detail TEXT NOT NULL, time REAL NOT NULL);
CREATE TABLE IF NOT EXISTS history(
 id INTEGER PRIMARY KEY, decision INTEGER NOT NULL, time REAL NOT NULL, action TEXT NOT NULL,
 by TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '');
"""


class DecisionError(ValueError):
    pass


class ContradictoryDecision(DecisionError):
    pass


def _managers() -> tuple:
    try:
        from ..models import MANAGERS

        return tuple(MANAGERS)
    except ImportError:  # pragma: no cover
        return ()


STRATEGIC_AUTHORS = ("strategic", "flash")


def may_decide(author: str, authority: str) -> bool:
    """Whether ``author`` holds ``authority`` (coding agents hold none)."""
    if authority == "operator":
        return author == "operator"
    if authority == "strategic":
        return author in STRATEGIC_AUTHORS
    if authority == "manager":
        return author in _managers()
    return False


def _test_names(source: str) -> list[str]:
    tree = ast.parse(source)
    return [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name.startswith("test")]


def _covers(paths: list, changed) -> bool:
    if not paths:
        return True
    for p in changed:
        for scope in paths:
            if p == scope or p.startswith(scope.rstrip("/") + "/"):
                return True
    return False


class Decisions:
    """The binding decisions of one run root (``<root>/decisions.db``)."""

    def __init__(self, path: Path, clock=time.time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.clock = clock

    @classmethod
    def of(cls, root: Path) -> "Decisions":
        return cls(Path(root) / "decisions.db")

    def close(self):
        self.db.close()

    # ---- writing

    def _log(self, decision, action, by, detail=""):
        self.db.execute("INSERT INTO history(decision, time, action, by, detail) "
                        "VALUES(?,?,?,?,?)", (decision, self.clock(), action, by, detail))

    def record(self, text: str, rationale: str, author: str, authority: str, *, paths=(),
               objective: str | None = None, checks: str = "", enforce: str = "preserve",
               supersedes: int | None = None, provenance: dict | None = None) -> dict:
        if authority not in AUTHORITY:
            raise DecisionError(f"authority must be one of {tuple(AUTHORITY)}")
        if not may_decide(author, authority):
            raise PermissionError(f"{author!r} does not hold {authority!r} authority: coding "
                                  "agents and reviewers make suggestions, not decisions")
        if enforce not in ENFORCE:
            raise DecisionError(f"enforce must be one of {ENFORCE}")
        text, rationale = str(text).strip(), str(rationale).strip()
        if len(text) < 10 or not rationale:
            raise DecisionError("a decision needs a precise text and a rationale")
        if checks.strip():
            try:
                names = _test_names(checks)
            except SyntaxError as exc:
                raise DecisionError(f"the compliance checks do not parse: {exc}") from exc
            if not names:
                raise DecisionError("the compliance checks define no test function")
        elif enforce == "require":
            raise DecisionError("a 'require' decision needs compliance checks")
        paths = sorted({str(p).strip("/") for p in paths if str(p).strip()})
        self.db.execute("BEGIN IMMEDIATE")
        try:
            old = None
            if supersedes is not None:
                old = self.decision(supersedes)
                if old is None or old["status"] != "active":
                    raise DecisionError(f"decision {supersedes} is not active")
                if AUTHORITY[authority] < AUTHORITY[old["authority"]]:
                    raise PermissionError(f"a {authority} decision cannot supersede an "
                                          f"{old['authority']} decision")
            if checks.strip():
                for other in self._active_rows(objective, paths):
                    if other["id"] == supersedes or not other["checks"].strip():
                        continue
                    found = contradiction_problems({f"decision {other['id']}": {
                        "tests": other["checks"]}, "the new decision": {"tests": checks}})
                    if found:
                        raise ContradictoryDecision(
                            f"contradicts active decision {other['id']} ({other['text'][:120]})"
                            f": {found[0]} Supersede it explicitly if it is wrong.")
            cur = self.db.execute(
                "INSERT INTO decisions(created, author, authority, objective, paths, text, "
                "rationale, checks, enforce, supersedes, provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (self.clock(), author, authority, objective, json.dumps(paths), text, rationale,
                 checks, enforce, supersedes, json.dumps(provenance or {})))
            new = cur.lastrowid
            self._log(new, "recorded", author, f"{authority}; {enforce}")
            if old is not None:
                self.db.execute("UPDATE decisions SET status='superseded', superseded_by=? "
                                "WHERE id=?", (new, old["id"]))
                self._log(old["id"], "superseded", author, f"by {new}")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return self.decision(new)

    def revoke(self, decision_id: int, by: str, authority: str, reason: str):
        old = self.decision(decision_id)
        if old is None or old["status"] != "active":
            raise DecisionError(f"decision {decision_id} is not active")
        if not may_decide(by, authority) or AUTHORITY[authority] < AUTHORITY[old["authority"]]:
            raise PermissionError(f"{by!r} may not revoke a {old['authority']} decision")
        if not reason.strip():
            raise DecisionError("a revocation needs a reason")
        self.db.execute("UPDATE decisions SET status='revoked' WHERE id=?", (decision_id,))
        self._log(decision_id, "revoked", by, reason.strip()[:2000])

    def acknowledge(self, ids, task: str, generation: int, agent: str | None = None):
        for i in ids:
            self.db.execute("INSERT OR IGNORE INTO acknowledgements VALUES(?,?,?,?,?)",
                            (i, task, int(generation), agent, self.clock()))

    def record_compliance(self, decision_id, subject, commit, outcome, detail=""):
        self.db.execute("INSERT INTO compliance(decision, subject, commit_id, outcome, detail, "
                        "time) VALUES(?,?,?,?,?,?)",
                        (decision_id, subject, commit, outcome, detail[:4000], self.clock()))

    # ---- reading

    @staticmethod
    def _row(row) -> dict | None:
        if row is None:
            return None
        d = dict(row)
        d["paths"] = json.loads(d["paths"])
        d["provenance"] = json.loads(d["provenance"])
        return d

    def decision(self, decision_id) -> dict | None:
        return self._row(self.db.execute("SELECT * FROM decisions WHERE id=?",
                                         (decision_id,)).fetchone())

    def _active_rows(self, objective, paths=()):
        rows = [self._row(r) for r in self.db.execute(
            "SELECT * FROM decisions WHERE status='active' ORDER BY id")]
        out = []
        for d in rows:
            if d["objective"] not in (None, objective):
                continue
            if paths and d["paths"] and not (_covers(d["paths"], paths)
                                             or _covers(paths, d["paths"])):
                continue
            out.append(d)
        return out

    def active(self, objective: str | None = None, paths=()) -> list[dict]:
        """Decisions binding work of ``objective`` (root-wide ones included) that touches
        ``paths`` (all of them when ``paths`` is empty)."""
        return self._active_rows(objective, list(paths))

    def acknowledged(self, task: str) -> list[int]:
        return [r["decision"] for r in self.db.execute(
            "SELECT DISTINCT decision FROM acknowledgements WHERE task=? ORDER BY decision",
            (task,))]

    def history(self, decision_id) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM history WHERE decision=? ORDER BY id", (decision_id,))]


def brief(decisions: list[dict]) -> list[str]:
    """One line per decision, for task contexts (implementers, reviewers, planners)."""
    out = []
    for d in decisions:
        scope = ", ".join(d["paths"]) if d["paths"] else "the whole repository"
        checks = " It has compliance checks the gate runs." if d["checks"].strip() else ""
        out.append(f"#{d['id']} [{d['authority']} decision by {d['author']}; {d['enforce']}; "
                   f"scope: {scope}] {d['text']} (why: {d['rationale'][:300]}){checks}")
    return out


def _check_files(decisions: list[dict]) -> dict:
    return {f"test_decision_{d['id']}.py": d["checks"] for d in decisions if d["checks"].strip()}


def _failing(report, decision_id) -> list[str]:
    prefix = f"test_decision_{decision_id}.py"
    return sorted(t.split("::")[-1] for t, o in (report.outcomes or {}).items()
                  if t.split("::")[0].endswith(prefix) and o in ("fail", "error"))


def gate_violations(tests, base: str, commit: str, decisions: list[dict], changed) -> list[dict]:
    """Violations of ``decisions`` by the change ``base`` -> ``commit`` (see the module
    docstring). ``tests``: a TestService (``run(commit, None, [], files)``)."""
    files = _check_files(decisions)
    if not files:
        return []
    after = tests.run(commit, None, [], files)
    if not after.reported:
        return [{"decision": d["id"], "text": d["text"], "authority": d["authority"],
                 "tests": [], "why": "the compliance checks could not run on the change"}
                for d in decisions if d["checks"].strip()]
    before = None
    out = []
    for d in decisions:
        if not d["checks"].strip():
            continue
        failing = _failing(after, d["id"])
        if not failing:
            continue
        if d["enforce"] == "require":
            if _covers(d["paths"], changed):
                out.append({"decision": d["id"], "text": d["text"], "authority": d["authority"],
                            "tests": failing, "why": "required in the paths this change touches"})
            continue
        if before is None:
            before = tests.run(base, None, [], files)
        broken = [t for t in failing if t not in _failing(before, d["id"])] if (
            before.reported) else failing
        if broken:
            out.append({"decision": d["id"], "text": d["text"], "authority": d["authority"],
                        "tests": broken, "why": "they pass on the base and fail on the change"})
    return out


def verification_violations(tests, head: str, decisions: list[dict]) -> list[dict]:
    """Decisions in an objective's scope whose checks fail on main (objective verification):
    a ``require`` decision must hold there, and a ``preserve`` one held when it was made."""
    files = _check_files(decisions)
    if not files:
        return []
    report = tests.run(head, None, [], files)
    out = []
    for d in decisions:
        if not d["checks"].strip():
            continue
        failing = _failing(report, d["id"]) if report.reported else ["(the checks did not run)"]
        if failing:
            out.append({"decision": d["id"], "text": d["text"], "authority": d["authority"],
                        "tests": failing, "why": "fails on main"})
    return out


def render_violations(violations: list[dict]) -> str:
    return "\n".join(
        f"BINDING DECISION VIOLATED: #{v['decision']} ({v['authority']}): {v['text'][:300]} "
        f"- compliance test(s) {', '.join(v['tests']) or '(none ran)'}: {v['why']}. A binding "
        "decision overrides passing ordinary tests: follow it, or raise the disagreement with "
        "the manager (the decision stands until its author's level supersedes it)."
        for v in violations)
