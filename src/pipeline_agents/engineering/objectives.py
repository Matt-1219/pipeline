"""Durable engineering objectives and their work-item graph (ADR-044).

A scheduler run ends; an engineering goal usually does not. An *objective* is the durable
record of a goal that outlives runs and sessions: what it is, the work items it has been
broken into, which items depend on which, what has been decided and why, and what has been
integrated so far.

- **Items form a dependency graph.** An item becomes dispatchable when every prerequisite
  is integrated. Prerequisites must exist when an item is added, so the graph cannot
  contain a cycle.
- **Dispatch is idempotent.** ``dispatch`` creates a scheduler task for each ready item
  (the task key is the item key, and the store is idempotent on it); ``sync`` copies task
  outcomes back. Both can be repeated at any time, by any later session.
- **Conflicts are visible before work starts.** ``overlaps`` lists open items whose write
  scopes intersect a new item's: two items that would edit the same files are either the
  same work described twice or must be ordered.
- **Decisions and checkpoints are part of the record**, so a later session (or a planning
  model given ``brief``) continues from what was decided instead of rediscovering it.

This module owns no execution: tasks run under the existing store, scheduler and
integrator. It is the layer that remembers across them.
"""

import json
import re
import time
from pathlib import Path

import apsw

from ..contracts import TaskSpec

SCHEMA = """
CREATE TABLE IF NOT EXISTS objectives(
 key TEXT PRIMARY KEY, title TEXT NOT NULL, description TEXT NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('active','done','abandoned','parked')),
 created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS items(
 key TEXT PRIMARY KEY, objective TEXT NOT NULL REFERENCES objectives(key),
 title TEXT NOT NULL,
 kind TEXT NOT NULL CHECK(kind IN ('repair','feature','refactor','investigate')),
 spec TEXT NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('proposed','submitted','integrated','blocked',
  'abandoned')),
 task_key TEXT, result TEXT, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS item_deps(
 item TEXT NOT NULL REFERENCES items(key), prerequisite TEXT NOT NULL REFERENCES items(key),
 PRIMARY KEY(item, prerequisite));
CREATE TABLE IF NOT EXISTS decisions(
 id INTEGER PRIMARY KEY, objective TEXT NOT NULL REFERENCES objectives(key), item TEXT,
 text TEXT NOT NULL, rationale TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS acceptance(
 objective TEXT PRIMARY KEY REFERENCES objectives(key), checks TEXT NOT NULL,
 base TEXT NOT NULL, provenance TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS verifications(
 id INTEGER PRIMARY KEY, objective TEXT NOT NULL REFERENCES objectives(key),
 commit_id TEXT NOT NULL, verified INTEGER NOT NULL, report TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS parkings(
 id INTEGER PRIMARY KEY, objective TEXT NOT NULL REFERENCES objectives(key),
 reason TEXT NOT NULL, evidence TEXT NOT NULL, parked REAL NOT NULL,
 resumed REAL, resumed_by TEXT, resume_reason TEXT);
CREATE TABLE IF NOT EXISTS checkpoints(
 id INTEGER PRIMARY KEY, objective TEXT NOT NULL REFERENCES objectives(key),
 commit_id TEXT NOT NULL, note TEXT NOT NULL, stats TEXT NOT NULL, created REAL NOT NULL);
"""
OPEN = ("proposed", "submitted")
SPEC_KEYS = ("objective", "scope", "checks", "record", "tier", "manager", "max_attempts",
             "claims", "contract")  # fmt: skip


def exclusive_claims(kind, spec):
    """The paths an item's task holds exclusively (D77). An explicit ``claims`` wins. A
    generated repair holds only its top-ranked file: the rest of its scope is localization's
    guess and, if edited, integrates through a verified merge. Anything else holds its whole
    scope, as before."""
    if spec.get("claims"):
        return tuple(spec["claims"])
    if kind == "repair":
        return tuple(spec["scope"][:1])
    return ()


def scopes_overlap(a, b):
    def one(p, q):
        p, q = p.rstrip("/"), q.rstrip("/")
        return p == q or p.startswith(q + "/") or q.startswith(p + "/")

    return any(one(p, q) for p in a for q in b)


class Objectives:
    def __init__(self, path: Path):
        self.path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = apsw.Connection(str(path))
        self.db.set_busy_timeout(10000)
        self.db.execute("PRAGMA journal_mode=WAL")
        self._migrate()
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute(SCHEMA)
        self.db.row_trace = lambda cursor, row: {d[0]: v for d, v in zip(
            cursor.get_description(), row, strict=True)}  # fmt: skip

    def close(self):
        self.db.close()

    def _migrate(self):
        """D163: objectives recorded before parking existed have a state CHECK without
        ``parked``: rebuild that table once, rows unchanged (the SQLite table-rebuild
        procedure, foreign keys off, in one exclusive transaction)."""
        def old():
            row = self.db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND "
                                  "name='objectives'").fetchone()  # fmt: skip
            return row is not None and "'parked'" not in row[0]

        if not old():
            return
        self.db.execute("PRAGMA foreign_keys=OFF")
        self.db.execute("BEGIN EXCLUSIVE")
        try:
            if old():  # another process may have migrated meanwhile
                table = SCHEMA.split("CREATE TABLE IF NOT EXISTS items", 1)[0].replace(
                    "CREATE TABLE IF NOT EXISTS objectives(", "CREATE TABLE objectives_new(")
                self.db.execute(table)
                self.db.execute("INSERT INTO objectives_new SELECT key,title,description,"
                                "state,created,updated FROM objectives")  # fmt: skip
                self.db.execute("DROP TABLE objectives")
                self.db.execute("ALTER TABLE objectives_new RENAME TO objectives")
                if list(self.db.execute("PRAGMA foreign_key_check")):
                    raise RuntimeError("objectives migration broke a foreign key")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    # ---- objectives
    def create(self, key, title, description=""):
        """Create an objective (idempotent on ``key`` with the same title)."""
        now = time.time()
        existing = self.objective(key, missing_ok=True)
        if existing:
            if existing["title"] != title:
                raise ValueError(f"objective {key!r} exists with a different title")
            return existing
        self.db.execute("INSERT INTO objectives VALUES(?,?,?,?,?,?)",
                        (key, title, description, "active", now, now))  # fmt: skip
        return self.objective(key)

    def objective(self, key, missing_ok=False):
        row = self.db.execute("SELECT * FROM objectives WHERE key=?", (key,)).fetchone()
        if row is None and not missing_ok:
            raise KeyError(f"no objective {key!r}")
        return row

    # ---- items
    def add_item(self, objective, key, title, kind, spec: dict, deps=()):
        """Add a work item. ``spec`` holds what a task needs: objective text, scope,
        checks, engineering record, first tier. Prerequisites must already exist (no
        cycles). Returns the open items whose scope overlaps this one."""
        self.objective(objective)
        unknown = set(spec) - set(SPEC_KEYS)
        missing = [k for k in ("objective", "scope", "checks") if not spec.get(k)]
        if unknown or missing:
            raise ValueError(f"item spec: unknown keys {sorted(unknown)}, missing {missing}")
        encoded = json.dumps(spec, sort_keys=True)
        existing = self.item(key, missing_ok=True)
        if existing:
            if existing["spec"] != encoded or existing["objective"] != objective:
                raise ValueError(f"item {key!r} exists with a different specification")
            return self.overlaps(key)
        for dep in deps:
            if self.item(dep)["objective"] != objective:
                raise ValueError(f"prerequisite {dep!r} belongs to another objective")
        now = time.time()
        with self.db:
            self.db.execute("INSERT INTO items VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (key, objective, title, kind, encoded, "proposed", None, None,
                             now, now))  # fmt: skip
            for dep in dict.fromkeys(deps):
                self.db.execute("INSERT INTO item_deps VALUES(?,?)", (key, dep))
        return self.overlaps(key)

    def item(self, key, missing_ok=False):
        row = self.db.execute("SELECT * FROM items WHERE key=?", (key,)).fetchone()
        if row is None and not missing_ok:
            raise KeyError(f"no item {key!r}")
        return row

    def items(self, objective, states=None):
        rows = list(self.db.execute("SELECT * FROM items WHERE objective=? ORDER BY created, key",
                                    (objective,)))  # fmt: skip
        return [r for r in rows if states is None or r["state"] in states]

    def deps(self, key):
        return [r["prerequisite"] for r in self.db.execute(
            "SELECT prerequisite FROM item_deps WHERE item=? ORDER BY prerequisite", (key,))]

    def add_dependency(self, key, prerequisite, evidence) -> bool:
        """D155: record an edge found at dispatch (the scheduler task already waits on it)
        and the evidence as a decision of the objective (planners of a replan read it).
        False when it exists, would close a cycle, or crosses objectives."""
        item, pre = self.item(key), self.item(prerequisite, missing_ok=True)
        if pre is None or pre["objective"] != item["objective"] or key == prerequisite:
            return False
        if prerequisite in self.deps(key) or key in self._ancestors(prerequisite):
            return False
        self.db.execute("INSERT INTO item_deps VALUES(?,?)", (key, prerequisite))
        self.decide(item["objective"], f"{key} now depends on {prerequisite} (found at "
                    "dispatch, D155)", evidence, item=key)  # fmt: skip
        return True

    def overlaps(self, key):
        """Keys of other open items of the same objective whose scope intersects this
        item's and that are not ordered relative to it by a dependency."""
        item = self.item(key)
        scope = json.loads(item["spec"])["scope"]
        ordered = self._ancestors(key) | self._descendants(key)
        return [other["key"] for other in self.items(item["objective"], OPEN)
                if other["key"] != key and other["key"] not in ordered
                and scopes_overlap(scope, json.loads(other["spec"])["scope"])]  # fmt: skip

    def _ancestors(self, key):
        seen, frontier = set(), [key]
        while frontier:
            for dep in self.deps(frontier.pop()):
                if dep not in seen:
                    seen.add(dep)
                    frontier.append(dep)
        return seen

    def _descendants(self, key):
        seen, frontier = set(), [key]
        while frontier:
            node = frontier.pop()
            for row in self.db.execute("SELECT item FROM item_deps WHERE prerequisite=?",
                                       (node,)):  # fmt: skip
                if row["item"] not in seen:
                    seen.add(row["item"])
                    frontier.append(row["item"])
        return seen

    def ready(self, objective):
        """Proposed items whose prerequisites are all integrated. An item with a blocked or
        abandoned prerequisite is blocked with it."""
        out = []
        for item in self.items(objective, ("proposed",)):
            states = [self.item(d)["state"] for d in self.deps(item["key"])]
            if any(s in ("blocked", "abandoned") for s in states):
                self._set(item["key"], "blocked", {"reason": "a prerequisite is blocked"})
            elif all(s == "integrated" for s in states):
                out.append(item)
        return out

    def _set(self, key, state, result=None, task_key=None):
        with self.db:
            self.db.execute(
                "UPDATE items SET state=?, result=coalesce(?, result), "
                "task_key=coalesce(?, task_key), updated=? WHERE key=?",
                (state, json.dumps(result) if result is not None else None, task_key,
                 time.time(), key))  # fmt: skip

    def abandon(self, key, reason):
        self._set(key, "abandoned", {"reason": reason})

    # ---- parking (D163)
    def park(self, objective, reason, evidence: dict):
        """Park an active objective whose automatic recovery is spent: state ``parked``, one
        open parking with the reason and the evidence index, and a decision. Idempotent: a
        parked objective keeps its open parking. Items, tasks, plans, drafts, transcripts
        and verifications are not touched; nothing about other objectives changes."""
        with self.db:
            row = self.objective(objective)
            if row["state"] == "parked":
                return self.parking(objective)
            if row["state"] != "active":
                raise ValueError(f"objective {objective!r} is {row['state']}, not active")
            now = time.time()
            self.db.execute("UPDATE objectives SET state='parked', updated=? WHERE key=?",
                            (now, objective))  # fmt: skip
            self.db.execute("INSERT INTO parkings(objective,reason,evidence,parked) "
                            "VALUES(?,?,?,?)", (objective, str(reason)[:2000],
                                                json.dumps(evidence, sort_keys=True), now))
            self.db.execute("INSERT INTO decisions(objective,item,text,rationale,created) "
                            "VALUES(?,?,?,?,?)", (objective, None, "objective parked (D163)",
                                                  str(reason)[:2000], now))  # fmt: skip
        return self.parking(objective)

    def parking(self, objective):
        """The open parking of an objective, or None."""
        return self.db.execute("SELECT * FROM parkings WHERE objective=? AND resumed IS NULL "
                               "ORDER BY id DESC LIMIT 1", (objective,)).fetchone()  # fmt: skip

    def parkings(self, objective=None):
        if objective is None:
            return list(self.db.execute("SELECT * FROM parkings ORDER BY id"))
        return list(self.db.execute("SELECT * FROM parkings WHERE objective=? ORDER BY id",
                                    (objective,)))  # fmt: skip

    def unpark(self, objective, by, reason, decision=None):
        """Return a parked objective to ``active`` and close its parking (who and why), with
        an optional decision recorded in the same transaction (an operator's grant)."""
        with self.db:
            row = self.objective(objective)
            if row["state"] != "parked":
                raise ValueError(f"objective {objective!r} is {row['state']}, not parked")
            now = time.time()
            self.db.execute("UPDATE objectives SET state='active', updated=? WHERE key=?",
                            (now, objective))  # fmt: skip
            self.db.execute("UPDATE parkings SET resumed=?, resumed_by=?, resume_reason=? "
                            "WHERE objective=? AND resumed IS NULL",
                            (now, by, str(reason)[:2000], objective))  # fmt: skip
            if decision is not None:
                text, rationale = decision
                self.db.execute("INSERT INTO decisions(objective,item,text,rationale,created) "
                                "VALUES(?,?,?,?,?)", (objective, None, text,
                                                      str(rationale)[:2000], now))  # fmt: skip

    def abandon_parked(self, objective, by, reason):
        """D199: the operator closes a parked objective for good: state ``abandoned``, its
        parking closed (who and why), a decision recorded. Items, tasks, attempts, grants and
        verifications stay as recorded."""
        with self.db:
            row = self.objective(objective)
            if row["state"] != "parked":
                raise ValueError(f"objective {objective!r} is {row['state']}, not parked")
            now = time.time()
            self.db.execute("UPDATE objectives SET state='abandoned', updated=? WHERE key=?",
                            (now, objective))  # fmt: skip
            self.db.execute("UPDATE parkings SET resumed=?, resumed_by=?, resume_reason=? "
                            "WHERE objective=? AND resumed IS NULL",
                            (now, by, "abandoned: " + str(reason)[:1980], objective))  # fmt: skip
            self.db.execute("INSERT INTO decisions(objective,item,text,rationale,created) "
                            "VALUES(?,?,?,?,?)", (objective, None,
                                                  f"objective abandoned by {by} (D199)",
                                                  str(reason)[:2000], now))  # fmt: skip

    def supersede(self, objective, successor, reason):
        """D118: close an active objective that a successor objective continues: its state
        becomes ``abandoned`` and the decision records the successor and why. Items,
        attempts, grants and verifications stay as recorded."""
        row = self.objective(objective)
        if row["state"] == "abandoned" and self.db.execute(
                "SELECT 1 FROM decisions WHERE objective=? AND text=?",
                (objective, f"continued by {successor}")).fetchone():  # fmt: skip
            return
        if row["state"] != "active":
            raise ValueError(f"objective {objective!r} is {row['state']}, not active")
        with self.db:
            self.db.execute("UPDATE objectives SET state='abandoned', updated=? WHERE key=?",
                            (time.time(), objective))  # fmt: skip
            self.db.execute("INSERT INTO decisions(objective,item,text,rationale,created) "
                            "VALUES(?,?,?,?,?)", (objective, None, f"continued by {successor}",
                                                  str(reason)[:2000], time.time()))  # fmt: skip

    # ---- acceptance and verification (D78)
    def set_acceptance(self, objective, checks, base, provenance="operator"):
        """The tests that decide whether the whole objective is achieved, and the commit it
        started from. Immutable once set (idempotent with the same values)."""
        self.objective(objective)
        row = self.acceptance(objective)
        if row is not None:
            if (row["checks"], row["base"]) != (checks, base):
                raise ValueError(f"objective {objective!r} already has other acceptance tests")
            return
        self.db.execute("INSERT INTO acceptance VALUES(?,?,?,?,?)",
                        (objective, checks, base, provenance, time.time()))  # fmt: skip

    def acceptance(self, objective):
        return self.db.execute("SELECT * FROM acceptance WHERE objective=?",
                               (objective,)).fetchone()  # fmt: skip

    def record_verification(self, objective, commit, report):
        self.db.execute("INSERT INTO verifications(objective,commit_id,verified,report,created) "
                        "VALUES(?,?,?,?,?)", (objective, commit, int(bool(report["verified"])),
                                              json.dumps(report), time.time()))  # fmt: skip
        self.decide(objective, f"verification at {commit[:12]}: "
                    + ("verified" if report["verified"] else "NOT verified"),
                    "goal tests, regression comparison, diagnostics, cycles and contracts on "
                    "the integrated main")  # fmt: skip

    def verification(self, objective):
        """The latest verification record of an objective, or None."""
        row = self.db.execute("SELECT * FROM verifications WHERE objective=? ORDER BY id DESC "
                              "LIMIT 1", (objective,)).fetchone()  # fmt: skip
        return None if row is None else {**row, "report": json.loads(row["report"])}

    # ---- execution bridge
    def dispatch(self, objective, scheduler, default_manager=None,
                 precheck=None, freshness=None):  # fmt: skip
        """Create a scheduler task for every ready item. Returns the keys dispatched.

        ``precheck(item, spec)`` may return problems that make an item undispatchable now
        (for example a symbol it relies on that its prerequisites did not deliver); the
        item is blocked with them instead of being run against a broken premise.

        ``freshness(item, spec, base)`` (D85) compares the item's plan with the current main:
        ``None`` when nothing in its scope changed; otherwise ``{"drift": text, "satisfied":
        bool, "head": commit}``. A satisfied item (its own frozen tests already pass on
        main) is settled as integrated without a model, and the items it unblocks are
        considered in the same call; the drift text goes to the implementer."""
        if default_manager is None:
            from ..models import PLANNER as default_manager
        out, settled = [], True
        while settled:
            settled = False
            for item in self.ready(objective):
                settled |= self._dispatch_one(objective, item, scheduler, default_manager,
                                              precheck, freshness, out)  # fmt: skip
        # live 2026-11-17: the last item settled here (its tests already passed on main) and
        # the objective stayed active, unverified, until a later scheduler pass's sync
        self.close_if_settled(objective)
        return out

    def _dispatch_one(self, objective, item, scheduler, default_manager, precheck, freshness,
                      out) -> bool:  # fmt: skip
        """Dispatch one ready item; True if it was settled without dispatch (satisfied)."""
        spec = json.loads(item["spec"])
        provenance = (spec.get("record") or {}).get("provenance", "operator")
        if provenance == "planned" and self.acceptance(objective) is None:
            raise PermissionError("a planned item needs its objective's operator tests")
        problems = precheck(item, spec) if precheck else []
        if problems:
            self._set(item["key"], "blocked", {"reason": "; ".join(problems)[:1500]})
            return False
        acceptance = self.acceptance(objective) or {}
        fresh = freshness(item, spec, acceptance.get("base")) if freshness else None
        if fresh and fresh.get("satisfied"):
            self._set(item["key"], "integrated", {
                "satisfied": fresh["head"], "attempts": 0, "units": [],
                "reason": "its tests already pass on main (changed since it was planned: "
                          + ", ".join(fresh.get("changed", [])) + ")"})  # fmt: skip
            self.decide(objective, f"{item['key']} settled without implementation",
                        f"its frozen tests pass on main {fresh['head'][:12]}: the work "
                        "was done by changes made after the plan")  # fmt: skip
            return True
        task = TaskSpec(item["key"], spec["objective"], tuple(spec["scope"]),
                        f"engineering.{item['key']}", spec["checks"], (),
                        int(spec.get("max_attempts", 3)),
                        exclusive_claims(item["kind"], spec))  # fmt: skip
        record = dict(spec.get("record") or {})
        if provenance == "planned":
            # D106: the review judges a planned item against the operator's goal, not only
            # against the planner's text derived from it
            goal = self.objective(objective, missing_ok=True)
            if goal is not None and (goal["description"] or "").strip():
                record["requirements"] = goal["description"]
        specs = self.specifications(objective)
        if specs:  # D134: the operator's specifications reach implementers and reviewers
            record["specifications"] = specs
        binding = self.binding_decisions(objective, spec.get("scope") or (), item["key"])
        if binding:  # binding decisions reach implementers and reviewers, acknowledged
            record["binding_decisions"] = binding
        if provenance == "planned":
            plan = self.plan_outline(objective, item["key"])
            if plan.count("\n"):  # D264: more than this item: the reviewer sees who owns what
                record["plan"] = plan
            contracts = self.plan_contracts(objective)
            if contracts:  # D273: what every item provides (goal-wide requirements)
                record["plan_contracts"] = contracts
        built_on = self.prerequisite_summary(item["key"])
        if fresh and fresh.get("drift"):
            built_on = (built_on + "\n\n" if built_on else "") + fresh["drift"]
        if built_on:
            record["prerequisites"] = built_on
        scheduler.submit_engineering(task, spec.get("tier", "worker"),
                                     spec.get("manager", default_manager), record,
                                     checks_provenance=provenance)  # fmt: skip
        self._set(item["key"], "submitted", task_key=item["key"])
        out.append(item["key"])
        return False

    def plan_outline(self, objective, item=None, limit=3000) -> str:
        """D264: the items of ``objective`` (key, state, title, scope, order; ``item`` marked), so
        the review of one item sees which requirements other items of the plan own."""
        deps = {}
        for r in self.db.execute("SELECT item, prerequisite FROM item_deps"):
            deps.setdefault(r["item"], []).append(r["prerequisite"])
        lines = []
        for r in self.items(objective):
            try:
                scope = json.loads(r["spec"]).get("scope") or []
            except ValueError:
                scope = []
            after = deps.get(r["key"]) or []
            lines.append(f"- {r['key']}{'  <- THIS ITEM' if r['key'] == item else ''} "
                         f"[{r['state']}] {r['title'][:80]}; scope: {', '.join(scope[:6])}"
                         + (f"; after {', '.join(after)}" if after else ""))
        return "\n".join(lines)[:limit]

    def plan_contracts(self, objective) -> list:
        """D273: the contract entries of every item of ``objective``, in item order."""
        out = []
        for r in self.items(objective):
            try:
                spec = json.loads(r["spec"])
            except ValueError:
                continue
            out += [str(e) for e in (spec.get("record") or {}).get("contract") or []]
        return out

    def binding_decisions(self, objective, scope=(), task=None) -> list[str]:
        """The active binding decisions (``binding.Decisions``) for work of ``objective`` in
        ``scope``, one line each; their delivery to ``task`` is acknowledged."""
        from .binding import Decisions, brief

        path = self.path.parent / "decisions.db"
        if not path.exists():
            return []
        reg = Decisions(path)
        try:
            active = reg.active(objective, list(scope))
            if task and active:
                reg.acknowledge([d["id"] for d in active], task, 0, agent="dispatch")
            return brief(active)
        finally:
            reg.close()

    SPEC_PREFIX = "specification"

    def specifications(self, objective) -> list:
        """D134: the operator's specification decisions of an objective (decision texts that
        start with "specification"), oldest first. Before, they reached only planners (and,
        until D133, not even those): `tinydb-transactions-v2`'s adopted item told its
        implementer to restore `_next_id` on commit while the operator's specification, from
        requirement 9 and the holdout tests, said the opposite."""
        return [r["text"] for r in self.db.execute(
            "SELECT text FROM decisions WHERE objective=? AND text LIKE ? ORDER BY id",
            (objective, self.SPEC_PREFIX + "%"))]  # fmt: skip

    def prerequisite_summary(self, key, limit=2500) -> str:
        """What an item's integrated prerequisites delivered: title, contract and the files
        their tasks changed (context for its implementer; the item spec is unchanged)."""
        lines = []
        for dep in sorted(self._ancestors(key)):
            item = self.item(dep)
            if item["state"] != "integrated":
                continue
            spec = json.loads(item["spec"])
            lines.append(f"- {dep}: {item['title']}")
            for entry in (spec.get("record") or {}).get("contract") or []:
                lines.append(f"    provides {entry}")
            result = json.loads(item["result"]) if item["result"] else {}
            if result.get("changed"):
                lines.append(f"    changed {', '.join(result['changed'])}")
        text = "\n".join(lines)
        return text[:limit]

    def sync(self, objective, store, repo=None):
        """Copy task outcomes from a run's store into the items; record a checkpoint when
        anything was integrated; close the objective when every item is settled. Returns
        the keys whose state changed."""
        changed = []
        self._record_blockers(objective, store)
        for item in self.items(objective, ("blocked",)):
            # D93: a task reopened by the operator (``Store.reopen``) is live again: its item
            # follows it (this also completes a reopening interrupted between the two stores)
            row = item["task_key"] and store.db.execute(
                "SELECT state FROM tasks WHERE key=?", (item["task_key"],)).fetchone()
            if row and row["state"] in ("ready", "running", "review", "accepted", "integrating"):
                self._set(item["key"], "submitted")
        for item in self.items(objective, ("submitted",)):
            row = store.db.execute("SELECT * FROM tasks WHERE key=?", (item["task_key"],)
                                   ).fetchone()  # fmt: skip
            if row is None or row["state"] not in ("integrated", "blocked"):
                continue
            units = [dict(u) for u in store.db.execute(
                "SELECT kind, agent, model, outcome FROM assignments WHERE task_id=? AND "
                "agent!='scheduler' ORDER BY started", (row["id"],))]
            result = {"attempts": row["attempts"], "candidate": row["candidate_commit"],
                      "units": units}  # fmt: skip
            if repo is not None and row["state"] == "integrated" and row["candidate_commit"]:
                from ..repository import git

                try:
                    result["changed"] = [p for p in git(
                        repo, "diff", "--name-only", f"{row['candidate_commit']}^",
                        row["candidate_commit"]).splitlines() if p][:20]  # fmt: skip
                except RuntimeError:
                    pass
            if row["state"] == "blocked":
                result["feedback"] = (json.loads(row["feedback"]) or [""])[-1][:600]
            self._set(item["key"], row["state"], result)
            changed.append(item["key"])
        integrated = [k for k in changed if self.item(k)["state"] == "integrated"]
        if integrated and repo is not None:
            from ..repository import git

            self.checkpoint(objective, git(repo, "rev-parse", "refs/heads/main"),
                            f"integrated {', '.join(integrated)}")  # fmt: skip
        self.ready(objective)  # propagates blocked prerequisites
        self.close_if_settled(objective)
        return changed

    def held_by_failed_verification(self, objective) -> bool:
        """D269: the latest verification failed and nothing happened since (no item changed,
        no resume from parking): the objective was returned to active for a replan (D152) and
        settled items alone do not make it done again."""
        last = self.verification(objective)
        if last is None or last["verified"]:
            return False
        changed = self.db.execute("SELECT max(updated) AS t FROM items WHERE objective=?",
                                  (objective,)).fetchone()["t"] or 0  # fmt: skip
        resumed = self.db.execute("SELECT max(resumed) AS t FROM parkings WHERE objective=?",
                                  (objective,)).fetchone()["t"] or 0  # fmt: skip
        return max(changed, resumed) <= last["created"]

    NOT_FOLLOWED = "strategic decision not followed:"  # D274 (driver.check_decision_compliance)

    def held_by_decision(self, objective) -> bool:
        """D274: the latest compliance check found integrated work contradicting a strategic
        decision of the objective's dispute, and nothing happened since (no item changed, no
        resume from parking): held open for a replan bound by the decision (D271), as D269
        holds one after a failed verification."""
        row = self.db.execute("SELECT max(created) AS t FROM decisions WHERE objective=? AND "
                              "text LIKE ?", (objective, self.NOT_FOLLOWED + "%")).fetchone()
        if not row["t"]:
            return False
        changed = self.db.execute("SELECT max(updated) AS t FROM items WHERE objective=?",
                                  (objective,)).fetchone()["t"] or 0  # fmt: skip
        resumed = self.db.execute("SELECT max(resumed) AS t FROM parkings WHERE objective=?",
                                  (objective,)).fetchone()["t"] or 0  # fmt: skip
        return max(changed, resumed) <= row["t"]

    def close_if_settled(self, objective) -> bool:
        """An active objective whose items are all integrated or abandoned is done (True),
        unless a failed verification (D269) or a decision not followed (D274) holds it open
        for its replan."""
        states = [i["state"] for i in self.items(objective)]
        row = self.objective(objective, missing_ok=True)
        if row is None or row["state"] != "active" or not states:
            return False
        if self.held_by_failed_verification(objective) or self.held_by_decision(objective):
            return False
        if all(s in ("integrated", "abandoned") for s in states):
            self.db.execute("UPDATE objectives SET state='done', updated=? WHERE key=?",
                            (time.time(), objective))  # fmt: skip
            return True
        return False

    BLOCKER_MARK = "Implementation blocked:"  # D159 (adapter.BLOCKER_PREFIX)

    def _record_blockers(self, objective, store):
        """D159: an implementer's report that its item cannot be done as specified becomes a
        decision of the objective (once per report), which reaches replans' planners
        (D133); the item's feedback alone reached them as 160 characters."""
        seen = {r["rationale"] for r in self.db.execute(
            "SELECT rationale FROM decisions WHERE objective=? AND text LIKE 'finding:%'",
            (objective,))}  # fmt: skip
        for item in self.items(objective):
            if not item["task_key"]:
                continue
            row = store.db.execute("SELECT feedback FROM tasks WHERE key=?",
                                   (item["task_key"],)).fetchone()  # fmt: skip
            for entry in json.loads((row and row["feedback"]) or "[]") or []:
                at = str(entry).find(self.BLOCKER_MARK)
                if at < 0:
                    continue
                report = str(entry)[at + len(self.BLOCKER_MARK):].strip()
                report = re.sub(r"\s*\(session [^)]*\)\s*$", "", report)[:2000]
                if report in seen:
                    continue
                seen.add(report)
                self.decide(objective, f"finding: {item['key']} cannot be done as planned "
                            "(reported by its implementer from the code)", report,
                            item=item["key"])  # fmt: skip

    # ---- memory
    def decide(self, objective, text, rationale, item=None):
        self.objective(objective)
        self.db.execute("INSERT INTO decisions(objective,item,text,rationale,created) "
                        "VALUES(?,?,?,?,?)", (objective, item, text, rationale, time.time()))

    def checkpoint(self, objective, commit, note):
        self.db.execute("INSERT INTO checkpoints(objective,commit_id,note,stats,created) "
                        "VALUES(?,?,?,?,?)", (objective, commit, note,
                                              json.dumps(self.status(objective)["counts"]),
                                              time.time()))  # fmt: skip

    def status(self, objective):
        o = self.objective(objective)
        items = self.items(objective)
        counts = {}
        for item in items:
            counts[item["state"]] = counts.get(item["state"], 0) + 1
        checkpoints = list(self.db.execute(
            "SELECT commit_id, note, created FROM checkpoints WHERE objective=? ORDER BY id",
            (objective,)))
        return {"key": o["key"], "title": o["title"], "state": o["state"], "counts": counts,
                "items": [{"key": i["key"], "title": i["title"], "kind": i["kind"],
                           "state": i["state"], "deps": self.deps(i["key"]),
                           "result": json.loads(i["result"]) if i["result"] else None}
                          for i in items],
                "checkpoints": checkpoints,
                "ready": [i["key"] for i in self.ready(objective)]}  # fmt: skip

    def brief(self, objective, limit=4000) -> str:
        """The objective as persistent context for a later session or a planning model:
        the goal, what is done, what is open and why, and the decisions taken."""
        s = self.status(objective)
        o = self.objective(objective)
        lines = [f"OBJECTIVE {s['key']}: {s['title']} [{s['state']}]", o["description"].strip()]
        decisions = list(self.db.execute(
            "SELECT item, text, rationale FROM decisions WHERE objective=? ORDER BY id",
            (objective,)))
        if decisions:  # D133: before the items, rationales bounded (the record has them whole)
            lines.append("Decisions:")
            lines += [f"- {d['text']} (why: {_short(d['rationale'], 300)})"
                      + (f" [{d['item']}]" if d["item"] else "") for d in decisions]
        lines.append("Progress: " + ", ".join(f"{n} {state}" for state, n in
                                              sorted(s["counts"].items())))  # fmt: skip
        for item in s["items"]:
            line = f"- [{item['state']}] {item['key']} ({item['kind']}): {item['title']}"
            if item["deps"]:
                line += f"; after {', '.join(item['deps'])}"
            if item["state"] == "blocked" and item["result"]:
                reason = item["result"].get("feedback") or item["result"].get("reason", "")
                line += f"; blocked: {reason[:160]}"
            lines.append(line)
        if s["checkpoints"]:
            last = s["checkpoints"][-1]
            lines.append(f"Last checkpoint: {last['commit_id'][:12]} ({last['note']})")
        text = "\n".join(x for x in lines if x)
        if len(text) <= limit:
            return text
        # D133 (2026-11-15): the brief was cut from the end, so with a long goal text the
        # decisions never reached a planner (tinydb-transactions-v2: 3,441 characters of goal
        # text; neither the operator's flush specification nor a later one was ever shown).
        # The goal text is what a planner also gets in full on its own: it is shortened first.
        description = o["description"].strip()
        rest = len(text) - len(description)
        keep = max(0, limit - rest - 40)
        if keep < len(description):
            short = description[:keep] + " ...[goal text shortened; see the goal]"
            text = text.replace(description, short, 1)
        return text if len(text) <= limit else text[:limit] + "\n...[truncated]"


def _short(text, limit):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit] + "..."
