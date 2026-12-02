"""Durable agent identities, memory, histories and mailboxes (M2, ADR-016).

Agents are logical: an agent keeps its identity, memory and conversation history even
while its model is unloaded. Everything lives in the coordination database (schema
v4, additive) and is framework-free.

- **Roster** (configuration). By default two regional managers (research and
  mathematics; engineering and experiments) and eight coding agents: builders 1-4 and
  verification 5-8, of which ``hierarchy.worker_slots`` run concurrently.
  Specializations are defaults, and tasks may be assigned dynamically.
- **Memory.** Per-agent key/value memory. ``memory_snapshot`` freezes it at session
  start; writes during a session apply to the next one. This is the Hermes design,
  and it keeps llama.cpp prefix caches valid.
- **History.** Append-only per-agent turns.
- **Mailboxes.** At-least-once delivery with leases and fencing tokens:
  - ``receive`` leases the oldest due message and increments its delivery token;
  - ``ack`` must present the current token, so a stale holder is refused;
  - an expired lease is redelivered, and after ``MAX_DELIVERIES`` the message is
    dead-lettered;
  - per-recipient queue limits give backpressure;
  - messages past their deadline expire;
  - a thread whose back-and-forth exceeds ``MAX_THREAD_TURNS`` without a resolving
    message is flagged nonproductive.
"""

import json
import time
import uuid

from .config import CONFIG
from .models import PRIMARY, WORKER_ASSIGNMENT

AGENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS agents(
 id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL,
 role TEXT NOT NULL CHECK(role IN ('general','manager','worker','reviewer','referee')),
 specialization TEXT NOT NULL, model TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS agent_memory(
 agent_id TEXT NOT NULL REFERENCES agents(id), key TEXT NOT NULL, value TEXT NOT NULL,
 updated REAL NOT NULL, PRIMARY KEY(agent_id, key));
CREATE TABLE IF NOT EXISTS agent_turns(
 seq INTEGER PRIMARY KEY, agent_id TEXT NOT NULL REFERENCES agents(id), session TEXT NOT NULL,
 role TEXT NOT NULL, content TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages(
 id TEXT PRIMARY KEY, thread TEXT NOT NULL, sender TEXT NOT NULL REFERENCES agents(id),
 recipient TEXT NOT NULL REFERENCES agents(id),
 kind TEXT NOT NULL CHECK(kind IN ('request','reply','challenge','revision','status','resolution')),
 body TEXT NOT NULL, created REAL NOT NULL, deadline REAL,
 state TEXT NOT NULL CHECK(state IN ('queued','leased','acked','expired','dead')),
 token INTEGER NOT NULL DEFAULT 0, lease_until REAL, deliveries INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS messages_inbox ON messages(recipient, state, created);
"""
MAX_QUEUE = 50
MAX_DELIVERIES = 3
MAX_THREAD_TURNS = 12
LEASE_SECONDS = 600

# The roster comes from the configuration (``hierarchy.managers`` / ``hierarchy.workers``);
# a worker's model comes from models.WORKER_ASSIGNMENT (the only role-to-model mapping).
ROSTER = [
    *[(m["name"], "manager", m.get("specialization", "manager"), PRIMARY)
      for m in CONFIG["hierarchy"]["managers"]],
    *[(w["name"], "worker", w.get("specialization", "coding agent"), WORKER_ASSIGNMENT[w["name"]])
      for w in CONFIG["hierarchy"]["workers"]],
]


class QueueFull(RuntimeError):
    pass


class Agents:
    """Operations over a ``storage.Store`` (which creates the schema)."""

    def __init__(self, store):
        self.store, self.db = store, store.db

    def register(self, name, role, specialization, model):
        with self.store.transaction():
            row = self.db.execute("SELECT * FROM agents WHERE name=?", (name,)).fetchone()
            if row:
                if (row["role"], row["model"]) != (role, model):
                    raise ValueError(f"agent {name} exists with a different role or model")
                return row["id"]
            agent_id = str(uuid.uuid4())
            self.db.execute(
                "INSERT INTO agents VALUES(?,?,?,?,?,?)",
                (agent_id, name, role, specialization, model, time.time()),
            )
            self.store.event(None, "agent_registered", {"agent": name, "role": role})
            return agent_id

    def ensure_roster(self):
        return {n: self.register(n, role, spec, model) for n, role, spec, model in ROSTER}

    def agent(self, name):
        row = self.db.execute("SELECT * FROM agents WHERE name=? OR id=?", (name, name)).fetchone()
        if row is None:
            raise KeyError(name)
        return row

    def remember(self, agent, key, value):
        a = self.agent(agent)
        with self.store.transaction():
            self.db.execute(
                "INSERT INTO agent_memory VALUES(?,?,?,?) ON CONFLICT(agent_id,key) "
                "DO UPDATE SET value=excluded.value, updated=excluded.updated",
                (a["id"], key, json.dumps(value), time.time()),
            )

    def memory_snapshot(self, agent):
        """Frozen at session start; later writes apply to the next session."""
        a = self.agent(agent)
        rows = self.db.execute(
            "SELECT key, value FROM agent_memory WHERE agent_id=? ORDER BY key", (a["id"],)
        )
        return {r["key"]: json.loads(r["value"]) for r in rows}

    def append_turn(self, agent, session, role, content):
        a = self.agent(agent)
        with self.store.transaction():
            self.db.execute(
                "INSERT INTO agent_turns(agent_id,session,role,content,created) VALUES(?,?,?,?,?)",
                (a["id"], session, role, content, time.time()),
            )

    def history(self, agent, session=None, limit=200):
        a = self.agent(agent)
        query, args = "SELECT session, role, content FROM agent_turns WHERE agent_id=?", [a["id"]]
        if session:
            query += " AND session=?"
            args.append(session)
        rows = list(self.db.execute(query + " ORDER BY seq DESC LIMIT ?", (*args, limit)))
        return list(reversed(rows))

    def send(self, sender, recipient, kind, body, thread=None, deadline=None):
        s, r = self.agent(sender), self.agent(recipient)
        with self.store.transaction():
            depth = self.db.execute(
                "SELECT count(*) AS n FROM messages WHERE recipient=? "
                "AND state IN ('queued','leased')",
                (r["id"],),
            ).fetchone()["n"]
            if depth >= MAX_QUEUE:
                raise QueueFull(f"mailbox of {r['name']} is full ({depth})")
            message_id = str(uuid.uuid4())
            self.db.execute(
                "INSERT INTO messages(id,thread,sender,recipient,kind,body,created,deadline,state)"
                " VALUES(?,?,?,?,?,?,?,?,'queued')",
                (message_id, thread or message_id, s["id"], r["id"], kind, json.dumps(body),
                 time.time(), deadline),
            )  # fmt: skip
            info = {"message": message_id, "kind": kind, "from": s["name"], "to": r["name"]}
            self.store.event(None, "message_sent", info)
            return message_id

    def receive(self, recipient, now=None, lease=LEASE_SECONDS):
        """Lease the oldest due message; returns (message, token) or None."""
        r = self.agent(recipient)
        now = time.time() if now is None else now
        with self.store.transaction():
            self._sweep(now)
            row = self.db.execute(
                "SELECT * FROM messages WHERE recipient=? AND state='queued' "
                "ORDER BY created LIMIT 1",
                (r["id"],),
            ).fetchone()
            if row is None:
                return None
            token = row["token"] + 1
            self.db.execute(
                "UPDATE messages SET state='leased', token=?, lease_until=?, "
                "deliveries=deliveries+1 WHERE id=?",
                (token, now + lease, row["id"]),
            )
            return {**row, "body": json.loads(row["body"]), "token": token}, token

    def ack(self, message_id, token):
        with self.store.transaction():
            row = self.db.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone()
            if row is None or row["state"] != "leased" or row["token"] != token:
                raise PermissionError("stale or unknown message lease")
            self.db.execute(
                "UPDATE messages SET state='acked', lease_until=NULL WHERE id=?", (message_id,)
            )

    def _sweep(self, now):
        """Expire deadlines, redeliver expired leases, dead-letter after MAX_DELIVERIES."""
        self.db.execute(
            "UPDATE messages SET state='expired' WHERE state IN ('queued','leased') "
            "AND deadline IS NOT NULL AND deadline < ?",
            (now,),
        )
        self.db.execute(
            "UPDATE messages SET state=CASE WHEN deliveries >= ? THEN 'dead' ELSE 'queued' END, "
            "lease_until=NULL WHERE state='leased' AND lease_until < ?",
            (MAX_DELIVERIES, now),
        )

    def thread_health(self, thread):
        rows = list(
            self.db.execute(
                "SELECT kind, state FROM messages WHERE thread=? ORDER BY created", (thread,)
            )  # fmt: skip
        )
        resolved = any(r["kind"] == "resolution" for r in rows)
        return {
            "messages": len(rows),
            "resolved": resolved,
            "nonproductive": not resolved and len(rows) > MAX_THREAD_TURNS,
            "dead": sum(r["state"] == "dead" for r in rows),
        }
