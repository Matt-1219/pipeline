"""Upward communication between the layers, built on what the platform already records
(2026-11-19).

The hierarchy already produced upward signals, but each stayed inside its own mechanism and
nothing above a single objective saw them: an implementer's ``report_blocker`` (D159) reached
the next planner; a parked objective (D163) waited for the operator; a plan the plan reviewer
would not approve ended the goal as "failed (planning)". Here each becomes a durable, typed,
owned message of ``StrategyStore`` with a bounded life:

- **Ingestion** (``ingest``, idempotent by source key): a blocker is a ``failure`` report from
  the worker to its manager; a parked objective is an ``assistance_request`` from the manager
  layer to Flash (linked to the blocker message of the same objective when there is one); an
  unapproved plan is a ``disagreement`` between the two 27B managers (planner and plan
  reviewer) escalated to Flash with both positions.
- **Settlement** (``settle``): a manager message is resolved ``revised_plan`` when the
  objective was planned again after it, or escalated to Flash when the objective parked; a
  Flash message whose subject was resumed, abandoned or verified by anyone is resolved with
  what happened. Deadlines escalate unanswered messages (``StrategyStore.expire``).
- **Clarification** (``clarify``): an implementer asks its manager a question during its
  session; a fresh-context 27B answers from the task text, the code excerpt and the question
  (never a hidden test: the manager sees what the implementer sees), or escalates to Flash
  when the answer would be an architectural or specification decision. Both outcomes are
  recorded; the implementer is never left waiting (an escalated question is answered at the
  next strategic window, and the implementer continues on the most literal reading).
"""

import json
import re
from pathlib import Path

from .store import StrategyStore

BLOCKER_MARK = "Implementation blocked:"
MAX_QUESTIONS = 2  # per implementation session
MANAGER = "manager (qwen3.8:27b, fresh context)"

ASK_SYSTEM = """You are an engineering manager (a 27B model) answering a question from the
implementer of one bounded task. You see the task as the implementer sees it, the code excerpt it
sent, and its question. Answer routine questions yourself: what the task text and the code
decide, conventions the task states, where something lives, which of two readings the text
supports. Do not invent a requirement the task does not state, and do not decide an
architectural question (a new interface, a change to another module's contract, a behaviour the
task leaves open that tests may depend on): escalate those to the strategic level. When the plan
around the item is shown, use it: work another item of the plan owns (its scope names the file,
or it comes after this one) is not this item's; answer that, without escalating.

Answer with one JSON object and nothing else:
{"answer": "<your answer, precise and short; when escalating, the most literal reading of the
task the implementer should follow meanwhile>", "escalate": true|false, "reason": "<when
escalating: the decision that is needed and why the task does not settle it>"}"""


def _items(root: Path):
    from ..storage import readonly

    db = Path(root) / "objectives.db"
    if not db.exists():
        return [], [], []
    con = readonly(db)  # D267: a process may hold objectives.db through apsw
    try:
        items = [dict(r) for r in con.execute("SELECT * FROM items")]
        parkings = [dict(r) for r in con.execute("SELECT * FROM parkings")]
        objectives = [dict(r) for r in con.execute("SELECT * FROM objectives")]
    finally:
        con.close()
    return items, parkings, objectives


def _head(root: Path):
    from .registry import main_commit

    try:
        return main_commit(root)
    except Exception:  # noqa: BLE001 - a message is still useful without its commit
        return None


def ingest(store: StrategyStore, roots) -> list[int]:
    """Messages for every recorded blocker, parking and unapproved plan (idempotent)."""
    new = []
    for root in roots:
        root = Path(root)
        items, parkings, objectives = _items(root)
        head = _head(root)
        blocker_of = {}
        for item in items:
            if item["state"] != "blocked" or BLOCKER_MARK not in (item["result"] or ""):
                continue
            text = item["result"][item["result"].index(BLOCKER_MARK):]
            before = _count(store)
            mid = store.post("failure", "worker", "implementer (report_blocker, D159)", "manager",
                             f"{item['objective']}: item {item['key']} cannot be done as "
                             f"planned", text, root=root.name, objective=item["objective"],
                             item=item["key"], commit=head,
                             evidence={"item": item["key"], "title": item["title"]},
                             requested="replan the objective around the finding",
                             source=f"blocker:{root.name}:{item['key']}")  # fmt: skip
            blocker_of.setdefault(item["objective"], mid)
            if _count(store) > before:
                new.append(mid)
        for p in parkings:
            if p["resumed"] is not None:
                continue
            ev = json.loads(p["evidence"] or "{}")
            snapshot = root / ev.get("snapshot", "")
            detail = {}
            if snapshot.is_file():
                detail = json.loads(snapshot.read_text())
            tasks = detail.get("tasks", {})
            lines = [f"why: {p['reason'][:600]}"]
            for key, t in list(tasks.items())[:6]:
                lines.append(f"task {key}: {t.get('state')}, {t.get('charged_attempts')}/"
                             f"{t.get('max_attempts')} attempts; last feedback: "
                             f"{t.get('last_feedback', '')[:300]}")
            goal = next((o for o in objectives if o["key"] == p["objective"]), {})
            before = _count(store)
            parent = blocker_of.get(p["objective"])
            body = (f"Objective {p['objective']} ({goal.get('title', '')}) of {root.name} spent "
                    "its automatic recovery (attempts, replans, grants) and is parked; the queue "
                    "continues without it.\n" + "\n".join(lines))
            kwargs = dict(root=root.name, objective=p["objective"], commit=head,
                          evidence={"parking": p["id"], "snapshot": ev.get("snapshot"),
                                    "items": detail.get("items", [])},
                          requested="decide: resume with instructions (one bounded replan), "
                                    "defer, reject, or escalate to the operator",
                          source=f"park:{root.name}:{p['objective']}:{p['id']}")  # fmt: skip
            if parent is not None and store.message(parent)["status"] in ("open", "answered"):
                mid = store.escalate(parent, "platform (parking, D163)", body, kwargs["evidence"])
                store.db.execute("UPDATE messages SET source=? WHERE id=?",
                                 (kwargs["source"], mid))  # fmt: skip
            else:
                mid = store.post("assistance_request", "manager", "platform (parking, D163)",
                                 "flash", f"{p['objective']} parked: recovery spent", body,
                                 **kwargs)  # fmt: skip
            if _count(store) > before:
                new.append(mid)
        for outcome in sorted((root / "plans").glob("*/outcome.json")) if (
                root / "plans").is_dir() else []:  # fmt: skip
            try:
                o = json.loads(outcome.read_text())
            except ValueError:
                continue
            reviewed = [r for r in o.get("rounds", []) if r.get("review_status")]
            if o.get("approved") or not reviewed:
                continue  # approved, or the planner never produced a plan (not a disagreement)
            findings = []
            for r in reviewed:
                findings += [f.get("problem", str(f)) if isinstance(f, dict) else str(f)
                             for f in r.get("findings", [])]
            before = _count(store)
            mid = store.post(
                "disagreement", "manager", "plan reviewer (qwen3.8:27b) vs planner "
                "(qwen3.8:27b)", "flash", f"{o.get('goal', outcome.parent.name)}: plan not "
                "approved", f"The planner and the plan reviewer (two fresh-context 27B "
                f"sessions) did not converge in {len(reviewed)} review round(s). Planner's last "
                f"plan: {len(o.get('draft') or [])} item(s); reason recorded: "
                f"{o.get('reason', '')[:400]}\nReviewer's findings:\n- "
                + "\n- ".join(x[:400] for x in findings[:6]), root=root.name,
                objective=o.get("goal", outcome.parent.name), commit=head,
                evidence={"outcome": str(outcome.relative_to(root)), "rounds": len(reviewed)},
                requested="decide on the evidence: re-specify the goal, accept one position, "
                          "design an experiment, defer, or reject",
                source=f"planfail:{root.name}:{outcome.parent.name}:{o.get('finished')}")
            if _count(store) > before:
                new.append(mid)
    return new


def _count(store):
    return store.db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]


def settle(store: StrategyStore, roots) -> list[int]:
    """Close messages whose subject the platform or the operator has dealt with."""
    closed = []
    by_name = {Path(r).name: Path(r) for r in roots}
    for m in store.inbox("manager", ("open", "answered")) + store.inbox("flash",
                                                                        ("open", "answered")):
        root = by_name.get(m["root"] or "")
        if root is None or not m["objective"]:
            continue
        items, parkings, objectives = _items(root)
        obj = next((o for o in objectives if o["key"] == m["objective"]), None)
        if obj is None:
            continue
        if m["to_role"] == "manager" and m["kind"] == "failure":
            later = [i for i in items if i["objective"] == m["objective"]
                     and i["created"] > m["created"]]  # fmt: skip
            if obj["state"] == "parked":
                continue  # ingest escalates it to Flash with the parking
            if later:
                store.resolve(m["id"], "manager (replan, D159)", "revised_plan",
                              f"the objective was planned again: {len(later)} new item(s) "
                              f"({', '.join(i['key'] for i in later[:4])})")
                closed.append(m["id"])
            elif obj["state"] in ("done", "abandoned"):
                store.resolve(m["id"], "platform", "resolution" if obj["state"] == "done"
                              else "rejection", f"the objective ended {obj['state']}")
                closed.append(m["id"])
        elif m["to_role"] == "flash" and m["kind"] == "assistance_request":
            p = next((x for x in parkings if x["id"] == m["evidence"].get("parking")), None)
            if p is not None and p["resumed"] is not None:
                store.resolve(m["id"], str(p["resumed_by"]), "revised_plan",
                              f"resumed by {p['resumed_by']}: {p['resume_reason']}"[:2000])
                closed.append(m["id"])
            elif obj["state"] in ("done", "abandoned"):
                store.resolve(m["id"], "platform", "resolution" if obj["state"] == "done"
                              else "rejection", f"the objective ended {obj['state']}")
                closed.append(m["id"])
    store.expire()
    return closed


def _json_object(text):
    for candidate in reversed(re.findall(r"\{.*\}", text or "", re.S) or [text or ""]):
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


# D231: a question an earlier attempt already asked about the same item (live 11-21: S4's 27B
# attempt re-asked worker-1's escalated question; a second manager escalated it again, so Flash
# had it twice). Similar = this share of the shorter question's terms in common.
SAME_QUESTION = 0.5


def _qterms(text) -> set:
    import re

    return {w for w in re.findall(r"[a-z_][a-z0-9_]{2,}", str(text).lower())
            if w not in ("the", "and", "for", "which", "what", "should", "this", "that",
                         "with", "reading", "question", "open")}


def _earlier_clarification(store, mid, root, objective, item, question):
    """The most recent earlier clarification of the same root, objective and item whose
    question is similar, with the outcome to reuse, or None."""
    rows = store.db.execute(
        "SELECT id FROM messages WHERE kind='clarification' AND from_role='worker' AND id<? "
        "AND root IS ? AND objective IS ? AND item IS ? ORDER BY id DESC",
        (mid, root, objective, item)).fetchall()  # fmt: skip
    mine = _qterms(question)
    for r in rows:
        m = store.message(r["id"])
        if str(m["resolution"] or "").startswith("Already asked (message"):
            continue  # a repeat itself: the original it points to is further down the list
        theirs = _qterms(m["body"].split("\n\nCODE THE WORKER CITES:")[0])
        if not mine or not theirs:
            continue
        if len(mine & theirs) / min(len(mine), len(theirs)) >= SAME_QUESTION:
            return m
    return None


def _reuse(store, mid, earlier) -> dict:
    """Answer a repeated question from the earlier one's outcome, without a new manager call
    or a second escalation: Flash's decision once there is one, else the earlier answer."""
    eid = earlier["id"]
    child = None
    for m in store.thread(eid):
        if m["parent"] == eid and m["to_role"] == "flash":
            child = m
    if child is not None and child["status"] not in ("open", "answered"):
        text = (f"Already asked (message {eid}) and decided at the strategic level (message "
                f"{child['id']}, {child['outcome']}): {child['resolution']}")
        store.resolve(mid, MANAGER, "resolution", text)
        return {"text": text, "message": mid, "escalated": False, "duplicate_of": eid}
    if child is not None:
        reading = (child.get("evidence") or {}).get("manager_reading") or (
            "follow the most literal reading of the task")
        text = (f"Already asked (message {eid}) and escalated to the strategic level as message "
                f"{child['id']}, not decided yet. Meanwhile: {reading} -- state this assumption "
                "in your submit summary.")
        store.resolve(mid, MANAGER, "resolution", text)
        return {"text": text, "message": mid, "escalated": False, "duplicate_of": eid}
    if earlier["resolution"]:
        text = f"Already asked (message {eid}); the answer then: {earlier['resolution']}"
        store.resolve(mid, MANAGER, "resolution", text)
        return {"text": text, "message": mid, "escalated": False, "duplicate_of": eid}
    return {"text": f"Already asked (message {eid}), not answered yet: continue on the most "
                    "literal reading of the task and state your assumption in your submit "
                    "summary.", "message": mid, "escalated": False, "duplicate_of": eid}


def plan_context(root, objective, item, limit=3000) -> str:
    """D263: the items of ``objective`` (key, title, state, scope, order), so a manager answering
    an implementer's question sees which item owns what; "" when the root has no plan."""
    import apsw

    from ..storage import readonly

    db = Path(root) / "objectives.db"
    if not objective or not db.exists():
        return ""
    try:
        con = readonly(db)  # D267
        try:
            rows = con.execute("SELECT key, title, state, spec FROM items WHERE objective=? "
                               "ORDER BY created, key", (objective,)).fetchall()  # fmt: skip
            deps = {}
            for r in con.execute("SELECT item, prerequisite FROM item_deps"):
                deps.setdefault(r["item"], []).append(r["prerequisite"])
        finally:
            con.close()
    except apsw.Error:
        return ""
    lines = []
    for r in rows:
        try:
            scope = json.loads(r["spec"]).get("scope") or []
        except ValueError:
            scope = []
        after = deps.get(r["key"]) or []
        lines.append(f"- {r['key']}{'  <- THIS ITEM' if r['key'] == item else ''} [{r['state']}]"
                     f" {r['title'][:80]}; scope: {', '.join(scope[:6])}"
                     + (f"; after {', '.join(after)}" if after else ""))
    return "\n".join(lines)[:limit]


def clarify(store: StrategyStore, client, *, root, objective, item, commit, agent, task_text,
            question, excerpt="", timeout=600, plan="") -> dict:  # fmt: skip
    """One worker question to a fresh-context manager; returns {"text", "message",
    "escalated"}. Infrastructure failures of the manager call are an unanswered question
    (recorded open; it expires to Flash), never an exception in the worker's session."""
    question = str(question).strip()
    mid = store.post("clarification", "worker", agent, "manager", question[:200],
                     question + (f"\n\nCODE THE WORKER CITES:\n{excerpt[:3000]}" if excerpt
                                 else ""), root=root, objective=objective, item=item,
                     commit=commit, requested="answer the question")  # fmt: skip
    earlier = _earlier_clarification(store, mid, root, objective, item, question)
    if earlier is not None:
        return _reuse(store, mid, earlier)
    prompt = (f"THE TASK (as the implementer sees it):\n{task_text[:9000]}\n\n"
              + (f"THE PLAN AROUND THIS ITEM (the objective's items, D263):\n{plan}\n\n"
                 if plan else "")
              + (f"CODE THE IMPLEMENTER CITES:\n{excerpt[:3000]}\n\n" if excerpt else "")
              + f"QUESTION:\n{question[:2000]}")
    try:
        answer = client.chat([{"role": "system", "content": ASK_SYSTEM},
                              {"role": "user", "content": prompt}], None, 3072, timeout)
        parsed = _json_object(answer.get("content", "")) or {}
    except Exception as exc:  # noqa: BLE001 - the question stays open and expires upward
        return {"text": f"the manager could not be reached ({type(exc).__name__}); the "
                        "question is recorded. Continue on the most literal reading of the "
                        "task and state your assumption in your submit summary.",
                "message": mid, "escalated": False}  # fmt: skip
    text = str(parsed.get("answer") or "").strip()
    if parsed.get("escalate"):
        reason = str(parsed.get("reason") or "the task does not settle it").strip()
        child = store.escalate(mid, MANAGER, reason, {"manager_reading": text[:2000]})
        meanwhile = text or "follow the most literal reading of the task"
        return {"text": f"ESCALATED to the strategic level (message {child}): {reason}\n"
                        f"Meanwhile: {meanwhile} -- state this assumption in your submit "
                        "summary.",
                "message": mid, "escalated": True}  # fmt: skip
    if len(text) < 20:
        text = (text + " (the manager gave no usable answer; continue on the most literal "
                "reading of the task)").strip()
        store.answer(mid, MANAGER, text)
    else:
        store.resolve(mid, MANAGER, "resolution", text)
    return {"text": text, "message": mid, "escalated": False}


DISPUTE_SYSTEM = """You are the engineering manager (a 27B model, fresh context) of a coding
objective. Two parties disagree: an implementer and another agent, the task text, or an
instruction. You see the claim, both positions and the evidence exactly as the implementer gave
them. Decide on the evidence, not on who is senior; an instruction from above can be wrong. If the
dispute is mathematical or statistical and the evidence does not settle it (no derivation, no
computed check), or it needs an architectural decision beyond this objective, escalate: the
strategic level receives the original evidence. Recompute any numbers the evidence gives before
relying on them. A decision names the side to follow (or the exact rule to implement instead);
repeating the task's own process instructions back ("record the conflict", "implement the
decision") is not a decision: when you cannot decide, escalate.

Answer with one JSON object and nothing else:
{"decision": "<what the implementer should do now, precise>", "winner": "implementer" |
"other" | "neither", "escalate": true|false, "reason": "<the technical reasons>",
"check": "<the test or computation that would confirm the decision>"}"""


def _earlier_dispute(store, mid, dispute):
    """D241 (live 11-22, S2c: a later attempt raised the dispute message 29 had decided): the most
    recent earlier disagreement of the same root, objective and item with a similar claim."""
    rows = store.db.execute(
        "SELECT id FROM messages WHERE kind='disagreement' AND from_role='worker' AND id<? "
        "AND root IS ? AND objective IS ? AND item IS ? ORDER BY id DESC",
        (mid, dispute.get("root"), dispute.get("objective"), dispute.get("task"))).fetchall()
    mine = _qterms(dispute.get("claim"))
    for r in rows:
        m = store.message(r["id"])
        if str(m["resolution"] or "").startswith("Already disputed (message"):
            continue  # a repeat itself
        theirs = _qterms(m["subject"])
        if mine and theirs and len(mine & theirs) / min(len(mine), len(theirs)) >= SAME_QUESTION:
            return m
    return None


def _reuse_dispute(store, mid, earlier) -> dict:
    """The earlier decision for a repeated dispute: Flash's once it has decided an escalated
    one, else the escalation's interim reading, else the manager's recorded decision."""
    eid = earlier["id"]
    child = None
    for m in store.thread(eid):
        if m["parent"] == eid and m["to_role"] == "flash":
            child = m
    if child is not None and child["status"] in ("open", "answered"):
        reading = (child.get("evidence") or {}).get("manager_reading") or (
            "follow the task text literally")
        text = (f"Already disputed (message {eid}); escalated as message {child['id']}, not "
                f"decided yet. Meanwhile: {reading}")
        store.resolve(mid, MANAGER, "resolution", text)
        return {"decision": text, "escalated": False, "upward": mid, "by": MANAGER,
                "duplicate_of": eid}
    source = child if child is not None else earlier
    text = f"Already disputed (message {eid}); the decision: {source['resolution']}"
    store.resolve(mid, MANAGER, "resolution", text[:12000])
    return {"decision": text, "escalated": False, "upward": mid, "by": MANAGER,
            "duplicate_of": eid}


# D272 (live 11-26, E6b, A63): both implementers disputed one conflict (messages 80 and 81, both
# escalated to Flash); zscores' next attempt disputed it again in other words (84: claim
# similarity 0.18 to its own item's 80, so D241 did not see a repeat) and a fresh manager
# decided it while Flash still held 82-83: two levels deciding one question. A dispute now joins
# an escalated dispute of the same objective, whichever item raised it, when the claims are
# similar or cite a common numbered requirement (84 and 81: 0.68, requirements 3 and 4).
JOIN_SIMILAR = 0.25  # the claim similarity that suffices with a common numbered requirement
_REQ = re.compile(r"\b(?:requirements?|reqs?\.?)\s*#?\s*(\d+(?:\s*(?:,|and|&|or)\s*\d+)*)",
                  re.IGNORECASE)


def _requirements(text) -> set:
    """The numbers of the requirements ``text`` cites ("requirements 2 and 4", "Req 3")."""
    return {n for group in _REQ.findall(str(text)) for n in re.findall(r"\d+", group)}


def _claim(message) -> str:
    return str(message["body"]).split("\n\nPOSITION OF")[0].removeprefix("CLAIM: ")


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _escalated_disputes(store, mid, dispute) -> list[tuple[dict, dict]]:
    """(first message, its Flash message) of each earlier implementers' dispute of the same root
    and objective, any item, that was escalated to Flash; oldest first, repeats skipped."""
    rows = store.db.execute(
        "SELECT id FROM messages WHERE kind='disagreement' AND from_role='worker' AND id<? "
        "AND parent IS NULL AND root IS ? AND objective IS ? ORDER BY id",
        (mid, dispute.get("root"), dispute.get("objective"))).fetchall()  # fmt: skip
    out = []
    for r in rows:
        first = store.message(r["id"])
        if str(first["resolution"] or "").startswith("Already disputed (message"):
            continue
        child = None
        for m in store.thread(first["id"]):
            if m["parent"] == first["id"] and m["to_role"] == "flash":
                child = m
        if child is not None:
            out.append((first, child))
    return out


def _same_escalated(escalated, claim):
    """The most recent escalated dispute whose claim is the same question as ``claim``."""
    mine, cited = _qterms(claim), _requirements(claim)
    for first, _ in reversed(escalated):
        theirs = _qterms(_claim(first))
        if not mine or not theirs:
            continue
        similar = len(mine & theirs) / min(len(mine), len(theirs))
        if similar >= SAME_QUESTION or (
                similar >= JOIN_SIMILAR and cited & _requirements(_claim(first))):
            return first
    return None


def _pending_block(pending) -> str:
    lines = [f"- message {first['id']}" + (f" [item {first['item']}]" if first["item"] else "")
             + f": {' '.join(_claim(first).split())[:400]}" for first, _ in pending]
    return ("\n\nDISPUTES OF THIS OBJECTIVE ESCALATED TO THE STRATEGIC LEVEL AND NOT DECIDED YET "
            "(D272). Do not decide one of these questions here: if this dispute is the same "
            "question as one of them (whatever the item), answer with \"joins\": <its message "
            "id> in the JSON object instead.\n" + "\n".join(lines))


DECISION_LIMIT = 1500  # characters of one decision shown to a later plan (D271)


def dispute_decisions(store: StrategyStore, root, objective) -> list[str]:
    """D271 (live 11-26, E6b, A64): the implementers' disputes of an objective as later plans
    must see them. The manager (message 84) and Flash (82, 83, binding on both items) decided
    the Bessel convention; the failed verification's replan never saw either decision, chose
    the population convention itself, and its item rewrote the Bessel module to match the
    already-integrated checker. One line per dispute, oldest first: the deepest decided message
    of its thread wins (Flash's decision replaces the manager's once it is decided); an
    escalation still undecided says so. Repeats ("Already disputed") are skipped; one joined from
    another item (D272) is named on the line of the dispute it joined."""
    rows = store.db.execute(
        "SELECT id FROM messages WHERE kind='disagreement' AND from_role='worker' "
        "AND parent IS NULL AND root IS ? AND objective IS ? ORDER BY id",
        (root, objective)).fetchall()  # fmt: skip
    out, joined = [], {}
    for r in rows:  # D272: a dispute joined from another item is named on the line it joined
        m = store.message(r["id"])
        to = re.match(r"Already disputed \(message (\d+)\)", str(m["resolution"] or ""))
        if to and m["item"]:
            joined.setdefault(int(to.group(1)), []).append(m)
    for r in rows:
        first = store.message(r["id"])
        if str(first["resolution"] or "").startswith("Already disputed (message"):
            continue
        thread = store.thread(first["id"])
        decided = [m for m in thread if m["status"] == "resolved" and m["outcome"] != "escalation"
                   and str(m["resolution"] or "").strip()]  # fmt: skip
        others = [f"item {m['item']} (message {m['id']})" for m in joined.get(first["id"], [])
                  if m["item"] != first["item"]]
        where = (f"message {first['id']}" + (f" [item {first['item']}]" if first["item"] else "")
                 + (f" [also disputed for {', '.join(others)}]" if others else ""))
        claim = " ".join(str(first["subject"]).split())[:200]
        if decided:
            last = max(decided, key=lambda m: (m["hops"], m["id"]))
            by = last["resolved_by"] or last["to_role"]
            via = f", message {last['id']}" if last["id"] != first["id"] else ""
            text = " ".join(str(last["resolution"]).split())
            if len(text) > DECISION_LIMIT:
                text = text[:DECISION_LIMIT] + " ...[decision shortened]"
            out.append(f"{where}: {claim} -- DECIDED by {by}{via}: {text}")
        elif any(m["status"] in ("open", "answered") for m in thread):
            out.append(f"{where}: {claim} -- escalated, NOT decided yet (do not decide it in "
                       "the plan: keep the items' requirements as written)")
    return out


def decided_escalations(store: StrategyStore, root, since=0.0) -> list[dict]:
    """D274 (A63, second half): the implementers' disputes of run root ``root`` that were
    escalated to Flash and that Flash decided at or after ``since``, oldest first. Each is
    {"message", "flash", "objective", "items", "claim", "decision", "decided"}: ``items`` are
    the disputing item and the items whose disputes joined it (D272), whose integrated work
    the decision binds."""
    rows = store.db.execute(
        "SELECT c.id AS child, f.id AS first FROM messages c JOIN messages f ON c.parent=f.id "
        "WHERE c.kind='disagreement' AND c.to_role='flash' AND c.status='resolved' "
        "AND c.outcome IS NOT 'escalation' AND c.updated >= ? AND f.from_role='worker' "
        "AND f.parent IS NULL AND f.root IS ? ORDER BY c.id", (since, root)).fetchall()
    out = []
    for r in rows:
        first, child = store.message(r["first"]), store.message(r["child"])
        decision = str(child["resolution"] or "").strip()
        if not decision:
            continue
        items = [first["item"]] if first["item"] else []
        for j in store.db.execute(
                "SELECT item FROM messages WHERE kind='disagreement' AND parent IS NULL AND "
                "root IS ? AND objective IS ? AND id>? AND resolution LIKE ? ORDER BY id",
                (root, first["objective"], first["id"],
                 f"Already disputed (message {first['id']})%")):  # fmt: skip
            if j["item"] and j["item"] not in items:
                items.append(j["item"])
        out.append({"message": first["id"], "flash": child["id"],
                    "objective": first["objective"], "items": items,
                    "claim": _claim(first), "decision": decision,
                    "decided": child["updated"]})  # fmt: skip
    return out


def adjudicate_dispute(store: StrategyStore, client, dispute: dict, task_text="",
                       timeout=600) -> dict:
    """D216: a channel dispute goes up as a ``disagreement`` (both positions, the original
    evidence); a fresh-context 27B decides or escalates it to Flash. Returns {"decision",
    "escalated", "upward", "by"}; a failed manager call leaves the message open (it expires
    upward) and tells the implementer to follow its own position, stated in its summary."""
    body = (f"CLAIM: {dispute['claim']}\n\nPOSITION OF {dispute['agent']}: {dispute['mine']}\n\n"
            f"POSITION OF {dispute.get('other') or 'the other side'}: {dispute['theirs']}\n\n"
            f"EVIDENCE (as given): {dispute['evidence']}")
    mid = store.post("disagreement", "worker", dispute["agent"], "manager",
                     str(dispute["claim"])[:200], body, root=dispute.get("root"),
                     objective=dispute.get("objective"), item=dispute.get("task"),
                     requested="decide the dispute",
                     source=f"channel:{dispute.get('channel_id')}")  # fmt: skip
    earlier = _earlier_dispute(store, mid, dispute)
    if earlier is not None:
        return _reuse_dispute(store, mid, earlier)
    escalated = _escalated_disputes(store, mid, dispute)
    joined = _same_escalated(escalated, str(dispute["claim"]))
    if joined is not None:  # D272: decided above (or pending there), not again here
        return {**_reuse_dispute(store, mid, joined), "joined": joined["id"]}
    pending = [(f, c) for f, c in escalated if c["status"] in ("open", "answered")]
    prompt = (f"THE TASK (as the implementer sees it):\n{str(task_text)[:7000]}\n\n{body[:6000]}"
              + (_pending_block(pending) if pending else ""))
    try:
        answer = client.chat([{"role": "system", "content": DISPUTE_SYSTEM},
                              {"role": "user", "content": prompt}], None, 3072, timeout)
        parsed = _json_object(answer.get("content", "")) or {}
    except Exception as exc:  # noqa: BLE001 - recorded open; it expires to Flash
        return {"decision": f"the manager could not be reached ({type(exc).__name__}); the "
                            "dispute is recorded and goes to the strategic level when it "
                            "expires. Follow your own position and state it in your summary.",
                "escalated": False, "upward": mid, "by": MANAGER}  # fmt: skip
    target = {f["id"]: f for f, _ in pending}.get(_as_int(parsed.get("joins")))
    if target is not None:  # the manager recognized a pending question (D272)
        return {**_reuse_dispute(store, mid, target), "joined": target["id"]}
    decision = str(parsed.get("decision") or "").strip() or "follow the task text literally"
    winner = str(parsed.get("winner") or "").strip().lower()
    if not parsed.get("escalate") and winner not in ("implementer", "other"):
        # D236 (live 11-21, S2b): a "neither" (or no) winner closed a dispute with a circular
        # non-decision; without a side the strategic level decides, with the original evidence
        parsed = {**parsed, "escalate": True, "reason": "the manager named no side ("
                  f"winner {winner or 'missing'}): " + str(parsed.get("reason") or "")}
    if parsed.get("escalate"):
        child = store.escalate(mid, MANAGER, str(parsed.get("reason") or "unsettled")[:1500],
                               {"manager_reading": decision[:2000],
                                "check": str(parsed.get("check") or "")[:1000]})  # fmt: skip
        return {"decision": decision, "escalated": True, "upward": child, "by": MANAGER}
    store.resolve(mid, MANAGER, "resolution", f"{decision}\n\nREASON: "
                  f"{str(parsed.get('reason') or '')[:1500]}\nCHECK: "
                  f"{str(parsed.get('check') or '')[:800]}")  # fmt: skip
    return {"decision": decision, "escalated": False, "upward": mid, "by": MANAGER,
            "winner": parsed.get("winner")}


PANEL_SYSTEM = """You are one of two engineering managers (27B models) asked the same technical
question independently; you do not see the other's answer. Decide on the evidence given. Answer
with one JSON object and nothing else:
{"position": "<your decision in one sentence>", "choice": "<a short label of the option you
choose>", "reasoning": "<the technical reasons, specific>", "evidence_that_would_change_it":
"<the observation or experiment that would show you wrong>"}"""


def panel(store: StrategyStore, clients, question, context, *, options=(), root=None,
          objective=None, commit=None, timeout=900) -> dict:
    """XIX.3: two fresh-context managers answer independently. The same choice is recorded as
    an agreement (not proof: the message stays answered, never verified); different choices
    become one ``disagreement`` message to Flash with both positions and what would decide."""
    prompt = (f"CONTEXT:\n{context[:9000]}\n\nQUESTION:\n{question}"
              + (f"\n\nOPTIONS (choose one label): {', '.join(options)}" if options else ""))
    answers = []
    for client in clients[:2]:
        try:
            out = client.chat([{"role": "system", "content": PANEL_SYSTEM},
                               {"role": "user", "content": prompt}], None, 3072, timeout)
            answers.append(_json_object(out.get("content", "")) or {"position": "(unparsable)",
                                                                   "choice": "?"})
        except Exception as exc:  # noqa: BLE001 - an unavailable manager is recorded
            answers.append({"position": f"(no answer: {type(exc).__name__})", "choice": "?"})
    a, b = answers
    same = str(a.get("choice", "")).strip().lower() == str(b.get("choice", "")).strip().lower() \
        and a.get("choice") not in ("?", None, "")
    body = "\n\n".join(
        f"MANAGER {n} ({MANAGER}): {x.get('position')}\nchoice: {x.get('choice')}\nreasoning: "
        f"{str(x.get('reasoning', ''))[:1500]}\nwould change with: "
        f"{str(x.get('evidence_that_would_change_it', ''))[:600]}" for n, x in ((1, a), (2, b)))
    mid = store.post("disagreement" if not same else "question", "manager",
                     "manager panel (two fresh-context 27B sessions)",
                     "flash" if not same else "manager", question[:200],
                     f"QUESTION: {question}\n\n{body}", root=root, objective=objective,
                     commit=commit, evidence={"answers": answers, "options": list(options)},
                     requested="decide on the evidence (an experiment if it cannot be decided "
                               "otherwise)" if not same else "none: recorded agreement")
    if same:
        store.answer(mid, "manager panel", f"both managers chose {a.get('choice')!r} "
                     "independently (agreement is not proof; recorded)")
    return {"message": mid, "agreed": same, "answers": answers}


def render_inbox(store: StrategyStore, role="flash", limit=6000) -> str:
    """Open messages to ``role``, newest last, each with its thread."""
    lines = []
    for m in store.inbox(role):
        thread = store.thread(m["id"])
        lines.append(f"### message {m['id']} [{m['kind']}] from {m['from_role']} "
                     f"({m['from_agent']}) about {m['root']}/{m['objective']} "
                     f"(item {m['item'] or '-'}, commit {(m['commit_id'] or '?')[:10]}, "
                     f"hop {m['hops']})\n{m['subject']}\n{m['body'][:1800]}\n"
                     f"REQUESTED: {m['requested']}")  # fmt: skip
        earlier = [t for t in thread if t["id"] != m["id"]]
        for t in earlier[-3:]:
            lines.append(f"  (thread) message {t['id']} {t['from_role']}->{t['to_role']} "
                         f"[{t['status']}]: {t['subject'][:120]} -- "
                         f"{str(t['resolution'] or '')[:200]}")
    text = "\n\n".join(lines) or "(no open messages)"
    return text if len(text) <= limit else text[:limit] + "\n...[truncated: read_message ID]"
