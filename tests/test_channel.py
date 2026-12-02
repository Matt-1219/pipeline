"""D216: the coding agents' channel (strategy.channel) and its tools in a real session loop.
Scripted model fixtures only: these tests show the mechanics, never model ability."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_engineering_graph import TREE  # noqa: E402
from test_engineering_session import Scripted  # noqa: E402

from pipeline_agents.engineering.session import EngineeringTask, EngineerSession  # noqa: E402
from pipeline_agents.engineering.workspace import Workspace  # noqa: E402
from pipeline_agents.strategy import channel as ch  # noqa: E402
from pipeline_agents.strategy import messages  # noqa: E402
from pipeline_agents.strategy.store import StrategyStore  # noqa: E402


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def two(tmp_path, clock=None):
    clock = clock or Clock()
    db = tmp_path / "strategy.db"
    a = ch.Channel(db, "worker-1", "eng-x", "obj", "item-a", ["pkg/a.py"], clock=clock)
    b = ch.Channel(db, "worker-2", "eng-x", "obj", "item-b", ["pkg/b.py"], clock=clock)
    return a, b, clock


def test_a_question_reaches_the_peer_owning_the_file_and_the_answer_comes_back(tmp_path):
    a, b, _ = two(tmp_path)
    out = a.ask("Does pkg/b.py keep the list sorted after insert, or must I sort it?",
                refs=["pkg/b.py::insert"])
    assert out["to"] == "worker-2"
    got = b.inbox()
    assert [m["kind"] for m in got] == ["question"] and b.inbox() == []  # delivered once
    assert "answer_peer id=" in b.render(got)
    b.answer(got[0]["id"], "Yes: insert keeps it sorted (bisect.insort).")
    back = a.inbox()
    assert back[0]["kind"] == "answer" and "bisect" in back[0]["body"]
    row = a.db.execute("SELECT status, answered_by FROM peer_messages WHERE id=?",
                       (out["id"],)).fetchone()  # fmt: skip
    assert tuple(row) == ("answered", "worker-2")


def test_bounds_idempotency_and_no_peer(tmp_path):
    a, b, _ = two(tmp_path)
    q = "Which module owns the cache invalidation contract for the table layer?"
    first = a.ask(q, refs=["pkg/b.py"])
    a.asked = 0
    assert a.ask(q, refs=["pkg/b.py"])["id"] == first["id"]  # a retried call posts nothing new
    a.asked = ch.MAX_ASKS_PER_SESSION
    with pytest.raises(ch.ChannelError, match="peer questions in this session"):
        a.ask("Another question about the table layer and its contract please?")
    lone = ch.Channel(tmp_path / "other.db", "worker-3", "eng-x", "obj2", "t", ["x.py"])
    with pytest.raises(ch.ChannelError, match="No other agent"):
        lone.ask("Is anyone else working on this objective right now at all?")
    with pytest.raises(ch.ChannelError, match="code reference"):
        a.share("The cache is keyed by table name and doc id only.")
    assert a.share("The cache is keyed by table name and doc id only.", ["pkg/a.py:10"])
    assert [m["kind"] for m in b.inbox()] == ["question", "finding"]


def test_an_exchange_is_closed_at_its_message_limit(tmp_path):
    a, b, _ = two(tmp_path)
    for i in range(ch.MAX_PER_CORRELATION):
        a._post("proposal", "worker-2", f"proposal number {i} for the shared interface shape",
                correlation="c1")  # fmt: skip
    with pytest.raises(ch.ChannelError, match="closed"):
        a._post("proposal", "worker-2", "one more proposal for the shared interface shape",
                correlation="c1")  # fmt: skip


def test_an_unanswered_question_expires_for_escalation(tmp_path):
    a, b, clock = two(tmp_path)
    out = a.ask("Should pkg/b.py raise KeyError or return None for a missing key?",
                refs=["pkg/b.py"])
    assert a.expired() == []
    clock.t += ch.ANSWER_TIMEOUT + 1
    gone = a.expired()
    assert [g["id"] for g in gone] == [out["id"]] and a.expired() == []


class Manager:
    """A fresh-context 27B fixture answering one JSON object."""

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def chat(self, messages_, tools, max_tokens, timeout):
        self.prompts.append(messages_)
        return {"content": json.dumps(self.reply)}


def test_a_dispute_goes_up_with_both_positions_and_is_decided_or_escalated(tmp_path):
    db = tmp_path / "strategy.db"
    store = StrategyStore(db)
    dispute = {"claim": "the incremental alpha test", "mine": "use the slope t of y on the "
               "residualized signal", "theirs": "use the mean of residualize(y, X)",
               "evidence": "the residual mean is 1.5e-16 for a series of mean 0.7",
               "agent": "worker-1", "other": "worker-2", "root": "eng-x", "objective": "obj",
               "task": "item-a", "channel_id": 7}  # fmt: skip
    out = messages.adjudicate_dispute(store, Manager({"decision": "Use the slope t.",
                                                      "winner": "implementer",
                                                      "escalate": False, "reason": "the mean "
                                                      "is zero by construction",
                                                      "check": "simulate"}), dispute)
    assert not out["escalated"] and out["decision"] == "Use the slope t."
    m = store.message(out["upward"])
    assert m["kind"] == "disagreement" and "1.5e-16" in m["body"] and m["status"] == "resolved"
    dispute["channel_id"], dispute["task"] = 8, "item-b"  # another item: not a repeat (D241)
    up = messages.adjudicate_dispute(store, Manager({"decision": "Follow the task meanwhile.",
                                                     "escalate": True, "reason": "a "
                                                     "statistical question for Flash"}), dispute)
    assert up["escalated"] and store.message(up["upward"])["to_role"] == "flash"
    store.close()



def test_a_decision_that_names_no_side_goes_to_flash(tmp_path):
    """D236 (live 11-21, S2b): the manager closed a dispute with winner "neither" and a
    decision that repeated the task's process instructions; such an answer now escalates
    with the original evidence."""
    store = StrategyStore(tmp_path / "strategy.db")
    dispute = {"claim": "R1 and R2 contradict for even n", "mine": "R1 linear interpolation",
               "theirs": "R2 Tukey hinges", "evidence": "[1,2,3,4]: 1.5 against 2.0",
               "agent": "worker-1", "root": "eng-x", "objective": "obj", "task": "item-a",
               "channel_id": 9}  # fmt: skip
    for n, reply in enumerate(({"decision": "Do not choose silently; implement the decision "
                                "received from the dispute process.", "winner": "neither",
                                "escalate": False, "reason": "incompatible"},
                               {"decision": "Use R1.", "escalate": False})):
        # not repeats (D241) and not one question of one objective (D272)
        dispute["channel_id"], dispute["task"], dispute["objective"] = 9 + n, f"item-{n}", f"o{n}"
        up = messages.adjudicate_dispute(store, Manager(reply), dispute)
        assert up["escalated"], reply
        flash = store.message(up["upward"])
        assert flash["to_role"] == "flash" and "1.5 against 2.0" in flash["body"]
        assert "named no side" in store.message(flash["parent"])["resolution"]
    assert "is not a decision" in messages.DISPUTE_SYSTEM
    assert "Recompute" in messages.DISPUTE_SYSTEM
    store.close()

def test_the_session_offers_the_tools_and_delivers_the_mailbox(tmp_path):
    db = tmp_path / "strategy.db"
    clock = Clock(5000.0)
    peer = ch.Channel(db, "worker-2", "eng-x", "obj", "item-b", ["pkg/b.py"], clock=clock)
    mine = ch.Channel(db, "worker-1", "eng-x", "obj", "item-a", ["pkg/a.py"], clock=clock)
    peer.share("pkg/b.py::helper returns a tuple (value, found), not the value alone.",
               ["pkg/b.py::helper"])
    asked = []
    disputes = []
    client = Scripted([
        [("ask_peer", {"question": "Does helper ever return found=False for a present key?",
                       "refs": "pkg/b.py::helper"})],
        [("dispute", {"claim": "requirement 3", "position": "raise ValueError",
                      "other_position": "return None", "evidence": "task text line 4",
                      "with_agent": "worker-2"})],
        [("create_file", {"path": "pkg/uses_helper.py", "content": "X = 1\n"})],
        [("submit", {"summary": "done"})],
        [("submit", {"summary": "done"})],
    ])  # fmt: skip
    task = EngineeringTask("Use helper from pkg/b.py in pkg/a.py.", planned=True)
    session = EngineerSession(Workspace(dict(TREE), base_commit="0" * 40), client,
                              tmp_path / "s", task, ask=lambda q, c, t: asked.append(q) or "x",
                              channel=mine,
                              resolver=lambda d: disputes.append(d) or {"decision": "raise",
                                                                        "escalated": False})
    names = {t.name for t in session.tools()}
    assert {"ask_peer", "answer_peer", "share_finding", "dispute"} <= names
    result = session.run()
    assert result.status == "submitted"
    text = json.dumps(client.prompts[1])
    assert "MAILBOX" in text and "returns a tuple" in text  # the peer's finding arrived
    assert "Asked worker-2" in text
    assert disputes and disputes[0]["theirs"] == "return None"
    assert "DECISION: raise" in json.dumps(client.prompts[2])
    q = peer.inbox()
    assert [m["kind"] for m in q] == ["question", "dispute"]


def test_a_repeated_dispute_gets_the_earlier_decision_without_a_manager_call(tmp_path):
    """D241 (live 11-22, S2c): a later attempt disputed what message 29 had decided."""
    store = StrategyStore(tmp_path / "strategy.db")
    base = {"mine": "R1 pure peek", "theirs": "R2 counts as a use", "evidence": "order changes",
            "agent": "worker-1", "root": "eng-x", "objective": "obj", "task": "item-a"}
    first = messages.adjudicate_dispute(store, Manager({
        "decision": "Implement R1: lru_item is a pure peek.", "winner": "implementer",
        "escalate": False, "reason": "R1 is explicit"}), {**base, "channel_id": 1,
        "claim": "Requirements 1 and 2 of lru_item are mutually exclusive"})  # fmt: skip
    again = Manager({"decision": "must not be asked"})
    out = messages.adjudicate_dispute(store, again, {**base, "channel_id": 2, "claim":
        "Requirements 1 and 2 of the lru_item feature are mutually exclusive"})  # fmt: skip
    assert not again.prompts and out["duplicate_of"] == first["upward"]
    assert "pure peek" in out["decision"] and not out["escalated"]
    other = Manager({"decision": "Return a tuple.", "winner": "other", "escalate": False})
    out = messages.adjudicate_dispute(store, other, {**base, "channel_id": 3,
                                                     "claim": "the return type is unclear"})
    assert other.prompts and "duplicate_of" not in out
    store.close()


def test_dispute_decisions_of_an_objective_prefer_flash_and_skip_repeats(tmp_path):
    """D271 (live 11-26, E6b, A64): what a later plan of the objective must follow."""
    from pipeline_agents.engineering.driver import objective_dispute_decisions

    store = StrategyStore(tmp_path / "strategy.db")
    base = {"mine": "divisor n-1", "theirs": "divisor n", "evidence": "variance 0.8 for 1..5",
            "agent": "worker-1", "root": "eng-x", "objective": "obj"}
    up = messages.adjudicate_dispute(store, Manager({
        "decision": "Follow the task meanwhile.", "escalate": True,
        "reason": "a convention for the whole root"}), {**base, "channel_id": 1, "task": "zs",
        "claim": "requirements 2 and 4 cannot both hold for zscores"})  # fmt: skip
    flash = store.message(up["upward"])
    store.resolve(flash["id"], "flash (strategic window)", "revised_plan",
                  "DECISION: the Bessel convention wins for both modules (divisor n-1).")
    messages.adjudicate_dispute(store, Manager({
        "decision": "Use divisor n-1 in the checker too.", "winner": "implementer",
        "escalate": False, "reason": "requirement 2 is explicit"}), {**base, "channel_id": 2,
        "task": "zc", "claim": "requirement 3 contradicts the joint requirement 4"})  # fmt: skip
    again = Manager({"decision": "must not be asked"})
    messages.adjudicate_dispute(store, again, {**base, "channel_id": 3, "task": "zc",
                                               "claim": "requirement 3 contradicts the joint "
                                               "requirement 4 of the checker"})  # fmt: skip
    assert not again.prompts  # a repeat (D241)
    pending = messages.adjudicate_dispute(store, Manager({
        "decision": "Follow the task meanwhile.", "escalate": True, "reason": "for Flash"}),
        {**base, "channel_id": 4, "task": "zz", "claim": "the tolerance is unspecified"})
    assert pending["escalated"]
    messages.adjudicate_dispute(store, Manager({
        "decision": "Use R1.", "winner": "implementer", "escalate": False, "reason": "R1"}),
        {**base, "objective": "other", "channel_id": 5, "task": "zs", "claim": "R1 or R2"})
    found = messages.dispute_decisions(store, "eng-x", "obj")
    assert len(found) == 3, found
    assert "[item zs]" in found[0] and "DECIDED by flash" in found[0]
    assert "Bessel convention wins" in found[0] and "meanwhile" not in found[0]
    assert "[item zc]" in found[1] and "checker too" in found[1] and "manager" in found[1]
    assert "[item zz]" in found[2] and "NOT decided yet" in found[2]
    assert messages.dispute_decisions(store, "eng-y", "obj") == []
    logged = []
    assert objective_dispute_decisions(tmp_path / "eng-x", "obj", logged.append,
                                       store=store) == found  # fmt: skip
    assert logged and "3 dispute decision(s)" in logged[0]
    store.close()

    class Broken:
        @property
        def db(self):
            raise RuntimeError("database is locked")

    logged = []
    assert objective_dispute_decisions(tmp_path / "eng-x", "obj", logged.append,
                                       store=Broken()) == []  # fmt: skip
    assert "not read" in logged[0]


def test_a_dispute_joins_an_escalated_dispute_of_the_same_objective(tmp_path):
    """D272 (live 11-26, E6b, A63): zscores' second attempt disputed the conflict that messages
    80/81 had escalated, in other words; a fresh manager decided it while Flash held 82-83."""
    store = StrategyStore(tmp_path / "strategy.db")
    base = {"mine": "divisor n-1", "theirs": "divisor n", "evidence": "variance 0.8 for 1..5",
            "agent": "worker-1", "root": "eng-x", "objective": "obj"}
    up = messages.adjudicate_dispute(store, Manager({
        "decision": "Follow the task meanwhile: divisor n-1 for zscores.", "escalate": True,
        "reason": "a convention for the whole root"}), {**base, "channel_id": 1, "task": "zc",
        "claim": "Requirement 3 says is_zscored uses the population variance (divisor n); "
                 "requirement 4 needs is_zscored(zscores(xs)) for the Bessel zscores"})
    first = store.message(up["upward"])["parent"]
    silent = Manager({"decision": "must not be asked"})
    out = messages.adjudicate_dispute(store, silent, {**base, "channel_id": 2, "task": "zs",
        "claim": "The joint requirement 4 cannot hold with zscores on Bessel n-1 and the "
                 "checker of requirement 3 on divisor n"})  # fmt: skip
    assert not silent.prompts and out["joined"] == first and not out["escalated"]
    assert "not decided yet" in out["decision"] and "divisor n-1 for zscores" in out["decision"]
    assert store.message(out["upward"])["status"] == "resolved"
    assert len(store.inbox("flash")) == 1  # Flash still has one question, not two
    # no similar claim: the manager sees the pending escalation and may join it
    asked = Manager({"joins": first, "decision": "x"})
    out = messages.adjudicate_dispute(store, asked, {**base, "channel_id": 3, "task": "zs",
                                                     "claim": "how should the two modules "
                                                     "agree on scaling"})  # fmt: skip
    assert out["joined"] == first and "NOT DECIDED YET" in json.dumps(asked.prompts[0])
    bogus = Manager({"joins": 999, "decision": "Use a tolerance of 1e-9.", "winner": "other",
                     "escalate": False})
    out = messages.adjudicate_dispute(store, bogus, {**base, "channel_id": 4, "task": "zs",
                                                     "claim": "the tolerance is unspecified"})
    assert "joined" not in out and out["decision"] == "Use a tolerance of 1e-9."
    # another objective is another question
    other = Manager({"decision": "Use divisor n.", "winner": "other", "escalate": False})
    messages.adjudicate_dispute(store, other, {**base, "objective": "obj2", "channel_id": 5,
        "task": "zs", "claim": "The joint requirement 4 cannot hold with zscores on Bessel "
                               "n-1 and the checker of requirement 3 on divisor n"})  # fmt: skip
    assert other.prompts
    # once Flash decides, a later dispute of the same question gets Flash's decision
    store.resolve(up["upward"], "flash (strategic window)", "revised_plan",
                  "DECISION (binding, both items): the Bessel convention, divisor n-1.")
    late = Manager({"decision": "must not be asked"})
    out = messages.adjudicate_dispute(store, late, {**base, "channel_id": 6, "task": "zs",
        "claim": "requirements 3 and 4 conflict for the zscores divisor n or n-1"})  # fmt: skip
    assert not late.prompts and "binding, both items" in out["decision"]
    found = messages.dispute_decisions(store, "eng-x", "obj")
    assert len(found) == 2, found
    assert found[0].startswith(f"message {first} [item zc] [also disputed for item zs")
    assert "DECIDED by flash" in found[0] and "tolerance" in found[1]
    assert messages._requirements("requirements 2 and 4; Req 3, R5") == {"2", "3", "4"}
    store.close()
