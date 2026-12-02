"""The coding agents' channel (D216, 2026-11-21): bounded, durable peer communication.

Until now an implementer could ask its manager (``ask_manager``) and report a blocker; nothing
let two agents working on one objective tell each other anything. This module is that channel,
in the strategy database beside the upward ``messages``:

- **presence**: each implementer session announces itself (agent, root, objective, task, the
  files it may change); a peer is another live session on the same objective;
- **messages** (``peer_messages``): unique id, sender, recipient (an agent or the objective's
  group), objective, kind, time, context references (path, path:line, path::symbol, commits),
  whether a response is required, status, correlation id, and an idempotency key (a retried
  call never posts twice);
- **kinds**: ``question`` (needs an answer), ``answer``, ``finding`` (a fact about the code, for
  the group), ``proposal`` / ``interface`` (a negotiation), ``review_request``, ``handoff``,
  ``dispute`` (a technical disagreement, which leaves the channel: see ``dispute``);
- **delivery** is asynchronous: an agent's new messages are appended to its next tool result
  (the session footer); nobody waits for a peer;
- **bounds**: at most MAX_OPEN open questions per sender, MAX_PER_CORRELATION messages per
  exchange (then the exchange is closed: no loops), and a question unanswered for
  ANSWER_TIMEOUT seconds expires and is escalated to the manager by the asking session;
- **disputes** go up: both positions and the original evidence become an upward
  ``disagreement`` message to the manager layer, decided by a fresh-context 27B; if the manager
  cannot settle it, the message is escalated to Flash with the evidence (the existing chain).

Reviewers never get a channel (goldfish isolation is unchanged).
"""

import hashlib
import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS peer_messages(id INTEGER PRIMARY KEY, created REAL NOT NULL,
    sender TEXT NOT NULL, recipient TEXT NOT NULL, root TEXT, objective TEXT, task TEXT,
    kind TEXT NOT NULL, body TEXT NOT NULL, refs TEXT NOT NULL DEFAULT '[]',
    requires_response INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'open',
    correlation TEXT NOT NULL, idem TEXT UNIQUE, answer TEXT, answered_by TEXT,
    answered_at REAL, escalated_message INTEGER, delivered TEXT NOT NULL DEFAULT '[]');
CREATE INDEX IF NOT EXISTS peer_by_objective ON peer_messages(root, objective);
CREATE TABLE IF NOT EXISTS agent_presence(agent TEXT PRIMARY KEY, root TEXT, objective TEXT,
    task TEXT, files TEXT NOT NULL DEFAULT '[]', updated REAL NOT NULL);
"""
KINDS = ("question", "answer", "finding", "proposal", "interface", "review_request", "handoff",
         "dispute")  # fmt: skip
STATUSES = ("open", "answered", "expired", "escalated", "resolved", "closed")
MAX_OPEN = 3
MAX_PER_CORRELATION = 4
MAX_ASKS_PER_SESSION = 2
ANSWER_TIMEOUT = 900.0
PRESENCE_SECONDS = 1800.0
BODY_LIMIT = 2000


class ChannelError(ValueError):
    """A refused channel call: the message is the tool's answer to the agent."""


def _db(path: Path):
    db = sqlite3.connect(str(path), timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=30000")
    db.executescript(SCHEMA)
    return db


class Channel:
    def __init__(self, path: Path, agent: str, root: str, objective: str, task: str,
                 files=(), clock=time.time):
        self.path = Path(path)
        self.agent, self.root, self.objective, self.task = agent, root, objective, task
        self.files = sorted(set(files))
        self.clock = clock
        self.db = _db(self.path)
        self.asked = 0
        self.group = f"group:{root}/{objective}"
        self.remember = None  # D217: callable(finding, refs, message id), set by the adapter
        self.commit = None
        self.announce()

    def close(self):
        self.db.close()

    # ---- presence

    def announce(self, files=None):
        if files is not None:
            self.files = sorted(set(files))
        self.db.execute("INSERT INTO agent_presence(agent, root, objective, task, files, updated)"
                        " VALUES(?,?,?,?,?,?) ON CONFLICT(agent) DO UPDATE SET root=excluded.root,"
                        " objective=excluded.objective, task=excluded.task, files=excluded.files,"
                        " updated=excluded.updated",
                        (self.agent, self.root, self.objective, self.task,
                         json.dumps(self.files), self.clock()))  # fmt: skip

    def leave(self):
        self.db.execute("DELETE FROM agent_presence WHERE agent=? AND task=?",
                        (self.agent, self.task))  # fmt: skip

    def peers(self) -> list[dict]:
        rows = self.db.execute("SELECT * FROM agent_presence WHERE root=? AND objective=? AND "
                               "agent != ? AND updated >= ?",
                               (self.root, self.objective, self.agent,
                                self.clock() - PRESENCE_SECONDS)).fetchall()  # fmt: skip
        return [dict(r, files=json.loads(r["files"])) for r in rows]

    # ---- posting

    def _post(self, kind, recipient, body, refs=(), requires=False, correlation=None,
              idem=None) -> int:
        if kind not in KINDS:
            raise ChannelError(f"kind must be one of {KINDS}")
        body = str(body).strip()
        if len(body) < 20:
            raise ChannelError("Say it precisely (what, where, and why it matters).")
        correlation = correlation or hashlib.sha256(
            f"{self.agent}|{self.task}|{body}|{self.clock()}".encode()).hexdigest()[:16]
        count = self.db.execute("SELECT COUNT(*) FROM peer_messages WHERE correlation=?",
                                (correlation,)).fetchone()[0]  # fmt: skip
        if count >= MAX_PER_CORRELATION:
            self.db.execute("UPDATE peer_messages SET status='closed' WHERE correlation=? AND "
                            "status='open'", (correlation,))  # fmt: skip
            raise ChannelError("This exchange has reached its message limit and is closed: "
                               "decide, or ask_manager.")  # fmt: skip
        idem = idem or hashlib.sha256(f"{self.agent}|{self.task}|{kind}|{recipient}|{body}"
                                      .encode()).hexdigest()  # fmt: skip
        row = self.db.execute("SELECT id FROM peer_messages WHERE idem=?", (idem,)).fetchone()
        if row is not None:
            return int(row["id"])  # idempotent: the same call after a retry or a resume
        cur = self.db.execute(
            "INSERT INTO peer_messages(created, sender, recipient, root, objective, task, kind, "
            "body, refs, requires_response, correlation, idem, delivered) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.clock(), self.agent, recipient, self.root, self.objective, self.task, kind,
             body[:BODY_LIMIT], json.dumps(list(refs)[:12]), int(bool(requires)), correlation,
             idem, json.dumps([self.agent])))  # fmt: skip
        return cur.lastrowid

    def ask(self, question: str, refs=(), to: str = "") -> dict:
        """A question for the peer whose files overlap the references (else the group)."""
        if self.asked >= MAX_ASKS_PER_SESSION:
            raise ChannelError(f"You have asked {self.asked} peer questions in this session: "
                               "decide, or ask_manager.")  # fmt: skip
        open_mine = self.db.execute("SELECT COUNT(*) FROM peer_messages WHERE sender=? AND "
                                    "kind='question' AND status='open'",
                                    (self.agent,)).fetchone()[0]  # fmt: skip
        if open_mine >= MAX_OPEN:
            raise ChannelError(f"You already have {open_mine} open questions.")
        peers = self.peers()
        if not peers:
            raise ChannelError("No other agent is working on this objective now: use "
                               "ask_manager, or decide on the most literal reading.")  # fmt: skip
        named = [p for p in peers if p["agent"] == to]
        wanted = {str(r).split(":")[0] for r in refs}
        overlap = [p for p in peers if wanted & set(p["files"])]
        target = (named or overlap or [None])[0]
        recipient = target["agent"] if target else self.group
        mid = self._post("question", recipient, question, refs, requires=True)
        self.asked += 1
        return {"id": mid, "to": recipient}

    def answer(self, message_id: int, text: str) -> dict:
        row = self.db.execute("SELECT * FROM peer_messages WHERE id=?",
                              (int(message_id),)).fetchone()  # fmt: skip
        if row is None or row["kind"] != "question":
            raise ChannelError(f"No question {message_id}.")
        if row["recipient"] not in (self.agent, self.group) or row["sender"] == self.agent:
            raise ChannelError(f"Question {message_id} is not addressed to you.")
        if row["status"] != "open":
            raise ChannelError(f"Question {message_id} is {row['status']}.")
        text = str(text).strip()
        if len(text) < 10:
            raise ChannelError("Answer precisely.")
        self.db.execute("UPDATE peer_messages SET status='answered', answer=?, answered_by=?, "
                        "answered_at=? WHERE id=? AND status='open'",
                        (text[:BODY_LIMIT], self.agent, self.clock(), row["id"]))  # fmt: skip
        self._post("answer", row["sender"], text, json.loads(row["refs"]),
                   correlation=row["correlation"])  # fmt: skip
        return {"id": row["id"], "to": row["sender"]}

    def share(self, finding: str, refs=()) -> int:
        if not refs:
            raise ChannelError("A finding needs at least one code reference (path, path:line or "
                               "path::symbol).")  # fmt: skip
        mid = self._post("finding", self.group, finding, refs)
        if self.remember is not None:  # D217: a shared fact with its code basis
            try:
                self.remember(finding, refs, mid)
            except Exception:  # noqa: BLE001 - memory never refuses a finding
                pass
        return mid

    def propose(self, kind: str, text: str, refs=(), to: str = "") -> int:
        if kind not in ("proposal", "interface", "review_request", "handoff"):
            raise ChannelError("kind must be proposal, interface, review_request or handoff")
        return self._post(kind, to or self.group, text, refs, requires=kind != "handoff")

    # ---- delivery

    def inbox(self) -> list[dict]:
        """Undelivered messages for this agent (addressed to it or its group); marked delivered."""
        rows = self.db.execute("SELECT * FROM peer_messages WHERE root=? AND objective=? AND "
                               "recipient IN (?, ?) AND sender != ? ORDER BY id",
                               (self.root, self.objective, self.agent, self.group,
                                self.agent)).fetchall()  # fmt: skip
        out = []
        for r in rows:
            seen = json.loads(r["delivered"])
            if self.agent in seen:
                continue
            seen.append(self.agent)
            self.db.execute("UPDATE peer_messages SET delivered=? WHERE id=?",
                            (json.dumps(seen), r["id"]))  # fmt: skip
            out.append(dict(r, refs=json.loads(r["refs"])))
        return out

    def expired(self, timeout=ANSWER_TIMEOUT) -> list[dict]:
        """This agent's questions nobody answered in time (now ``expired``: escalate them)."""
        rows = self.db.execute("SELECT * FROM peer_messages WHERE sender=? AND task=? AND "
                               "kind='question' AND status='open' AND created <= ?",
                               (self.agent, self.task, self.clock() - timeout)).fetchall()
        for r in rows:
            self.db.execute("UPDATE peer_messages SET status='expired' WHERE id=?", (r["id"],))
        return [dict(r) for r in rows]

    def mark_escalated(self, message_id: int, upward_id: int | None):
        self.db.execute("UPDATE peer_messages SET status='escalated', escalated_message=? "
                        "WHERE id=?", (upward_id, int(message_id)))  # fmt: skip

    def render(self, messages: list[dict]) -> str:
        lines = []
        for m in messages:
            refs = f" [{', '.join(m['refs'])}]" if m.get("refs") else ""
            how = (f" (reply with answer_peer id={m['id']})" if m["kind"] == "question"
                   and m["requires_response"] else "")  # fmt: skip
            lines.append(f"- #{m['id']} {m['kind']} from {m['sender']}{refs}: "
                         f"{m['body'][:600]}{how}")
        return "MAILBOX (from the other agents on this objective):\n" + "\n".join(lines)

    # ---- disputes

    def dispute(self, claim: str, mine: str, theirs: str, evidence: str, with_agent: str,
                resolver) -> dict:
        """Record the disagreement, then let ``resolver`` (a fresh-context 27B, or the manager
        panel) decide; returns {"id", "decision", "escalated", "upward"}."""
        text = (f"CLAIM: {claim}\nPOSITION OF {self.agent}: {mine}\nPOSITION OF "
                f"{with_agent or 'the other side'}: {theirs}\nEVIDENCE: {evidence}")
        mid = self._post("dispute", with_agent or self.group, text, requires=True)
        decision = resolver({"claim": claim, "mine": mine, "theirs": theirs,
                             "evidence": evidence, "agent": self.agent,
                             "other": with_agent, "root": self.root,
                             "objective": self.objective, "task": self.task,
                             "channel_id": mid})  # fmt: skip
        status = "escalated" if decision.get("escalated") else "resolved"
        self.db.execute("UPDATE peer_messages SET status=?, answer=?, answered_by=?, "
                        "answered_at=?, escalated_message=? WHERE id=?",
                        (status, str(decision.get("decision") or "")[:BODY_LIMIT],
                         decision.get("by", "manager"), self.clock(), decision.get("upward"),
                         mid))  # fmt: skip
        return {"id": mid, **decision}

    # ---- reporting

    def counts(self, root=None) -> dict:
        q = "SELECT kind, status, COUNT(*) AS n FROM peer_messages"
        args = ()
        if root:
            q, args = q + " WHERE root=?", (root,)
        return {f"{r['kind']}:{r['status']}": r["n"] for r in
                self.db.execute(q + " GROUP BY kind, status", args)}  # fmt: skip
