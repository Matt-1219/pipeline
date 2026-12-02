"""D274 (A63, second half; live 11-26, E6b): integrated work of a dispute that Flash decided
later is compared with the decision, and work that does not follow it holds the objective open
for a replan bound by the decision (D271)."""

import json
import subprocess
import time

import pytest

from pipeline_agents.engineering import driver
from pipeline_agents.engineering.objectives import Objectives
from pipeline_agents.strategy import messages
from pipeline_agents.strategy.store import StrategyStore


class Manager:
    """A fresh-context 27B fixture answering one JSON object (or raising)."""

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def chat(self, messages_, tools, max_tokens, timeout):
        self.prompts.append(messages_)
        reply = self.reply(messages_) if callable(self.reply) else self.reply
        if isinstance(reply, Exception):
            raise reply
        return {"content": json.dumps(reply)}


BASE = {"mine": "divisor n-1", "theirs": "divisor n", "evidence": "variance 2.5 for 1..5",
        "agent": "worker-1", "root": "eng-x", "objective": "obj"}
CLAIM = "requirements 3 and 4 conflict: the checker's divisor n against zscores' n-1"


@pytest.fixture
def since_zero(monkeypatch):
    monkeypatch.setattr(driver, "COMPLIANCE_SINCE", 0.0)


def _decided(store, decided_text="DECISION: the Bessel convention (divisor n-1) binds both"):
    """zc disputes and is escalated; zs's dispute of the same question joins it (D272);
    Flash then decides. Returns the Flash message id."""
    up = messages.adjudicate_dispute(store, Manager({
        "decision": "Follow the task meanwhile.", "escalate": True,
        "reason": "a convention for both items"}), {**BASE, "channel_id": 1, "task": "zc",
                                                     "claim": CLAIM})  # fmt: skip
    assert up["escalated"]
    joined = messages.adjudicate_dispute(store, Manager({"decision": "must not be asked"}),
                                         {**BASE, "channel_id": 2, "task": "zs",
                                          "claim": CLAIM + " in zscores"})  # fmt: skip
    assert joined.get("joined")
    store.resolve(up["upward"], "flash (strategic window)", "revised_plan", decided_text)
    return up["upward"]


def test_decided_escalations_name_the_items_the_decision_binds(tmp_path):
    store = StrategyStore(tmp_path / "strategy.db")
    try:
        assert messages.decided_escalations(store, "eng-x") == []
        flash = _decided(store)
        found = messages.decided_escalations(store, "eng-x")
        assert len(found) == 1, found
        assert found[0]["flash"] == flash and found[0]["objective"] == "obj"
        assert found[0]["items"] == ["zc", "zs"]
        assert "Bessel" in found[0]["decision"] and "conflict" in found[0]["claim"]
        assert messages.decided_escalations(store, "eng-y") == []
        assert messages.decided_escalations(store, "eng-x", since=time.time() + 60) == []
    finally:
        store.close()


def _sh(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout.strip()


def _root(tmp_path):
    """A run root whose objective 'obj' is done and verified, with zc (population divisor)
    and zs (Bessel) integrated."""
    root = tmp_path / "eng-x"
    repo = root / "repo.git"
    repo.mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    _sh(repo, "init", "-q", "-b", "main")
    commits = {}
    for key, divisor in (("zc", "len(xs)"), ("zs", "(len(xs) - 1)")):
        (repo / f"{key}.py").write_text("def var(xs):\n    m = sum(xs) / len(xs)\n"
                                        f"    return sum((x - m) ** 2 for x in xs) / {divisor}\n")
        _sh(repo, "add", f"{key}.py")
        _sh(repo, "commit", "-q", "-m", key)
        commits[key] = _sh(repo, "rev-parse", "HEAD")
    obj = Objectives(root / "objectives.db")
    try:
        obj.create("obj", "standardize")
        for key, commit in commits.items():
            obj.add_item("obj", key, key, "feature", {"objective": key, "scope": [f"{key}.py"],
                                                      "checks": ["true"]})  # fmt: skip
            obj._set(key, "integrated", {"candidate": commit, "changed": [f"{key}.py"]})
            obj.db.execute("UPDATE items SET updated=1 WHERE key=?", (key,))
        obj.set_acceptance("obj", "def test_x():\n    pass\n", "base")
        obj.record_verification("obj", commits["zs"], {"verified": True})
        obj.db.execute("UPDATE objectives SET state='done' WHERE key='obj'")
    finally:
        obj.close()
    return root


def _judge(messages_):
    prompt = messages_[1]["content"]
    if "ITEM zc" in prompt:
        return {"follows": False, "reason": "zc divides by len(xs)",
                "evidence": "/ len(xs)", "correction": "divide by len(xs) - 1"}
    return {"follows": True, "reason": "zs divides by len(xs) - 1", "evidence": "- 1)"}


def test_work_not_following_flash_holds_the_objective_open_for_its_replan(tmp_path, since_zero):
    """The E6b shape: zc integrated the population divisor before Flash decided Bessel. The
    check finds it, records it for the replan's brief and holds the verified objective open;
    zs follows and is only recorded. Each pair is checked once."""
    root = _root(tmp_path)
    store = StrategyStore()  # the default path (a private one in tests)
    try:
        flash = _decided(store)
    finally:
        store.close()
    assert driver.compliance_due(root)
    judge = Manager(_judge)
    logged = []
    results = driver.check_decision_compliance(root, client=judge, log=logged.append)
    assert [(r["item"], r["follows"]) for r in results] == [("zc", False), ("zs", True)]
    prompt = judge.prompts[0][1]["content"]
    assert "Bessel" in prompt and "/ len(xs)" in prompt and "AS THEY ARE ON MAIN NOW" in prompt
    assert any("does not follow" in line and "held open" in line for line in logged)
    obj = Objectives(root / "objectives.db")
    try:
        assert obj.objective("obj")["state"] == "active"
        assert obj.held_by_decision("obj") and not obj.close_if_settled("obj")
        assert driver.replan_needed(obj, "obj")
        brief = obj.brief("obj")
        assert "strategic decision not followed: item zc" in brief
        assert f"message {flash}" in brief and "len(xs) - 1" in brief
        assert "decision compliance: item zs" in brief
    finally:
        obj.close()
    assert not driver.compliance_due(root)  # each pair once
    assert driver.has_ready_work(root)  # the replan
    again = Manager(_judge)
    assert driver.check_decision_compliance(root, client=again) == [] and not again.prompts
    obj = Objectives(root / "objectives.db")
    try:  # the replan's items change the objective: the hold ends (as D269's)
        obj.db.execute("UPDATE items SET updated=? WHERE key='zc'", (time.time() + 5,))
        assert not obj.held_by_decision("obj") and obj.close_if_settled("obj")
    finally:
        obj.close()


def test_decisions_before_d274_are_history(tmp_path, monkeypatch):
    """COMPLIANCE_SINCE: E6b's 11-26 decision (A64, recorded) is not re-judged when D274
    deploys; a verified objective is not reopened by its own past."""
    root = _root(tmp_path)
    store = StrategyStore()
    try:
        _decided(store)
    finally:
        store.close()
    monkeypatch.setattr(driver, "COMPLIANCE_SINCE", time.time() + 3600)
    assert not driver.compliance_due(root)
    judge = Manager(_judge)
    assert driver.check_decision_compliance(root, client=judge) == []
    assert not judge.prompts
    assert driver.COMPLIANCE_SINCE > 0


def test_a_check_that_cannot_run_is_recorded_retried_once_and_holds_nothing(tmp_path,
                                                                           since_zero):
    root = _root(tmp_path)
    store = StrategyStore()
    try:
        _decided(store)
    finally:
        store.close()
    broken = Manager(RuntimeError("slot busy"))
    for _ in range(3):
        driver.check_decision_compliance(root, client=broken, log=lambda _: None)
    assert len(broken.prompts) == 2 * driver.COMPLIANCE_TRIES  # two items, two tries each
    obj = Objectives(root / "objectives.db")
    try:
        assert obj.objective("obj")["state"] == "done" and not obj.held_by_decision("obj")
        texts = [r["text"] for r in obj.db.execute("SELECT text FROM decisions")]
        assert sum("could not be checked" in t for t in texts) == 4
    finally:
        obj.close()
    assert not driver.compliance_due(root)


def test_an_answer_without_a_verdict_is_not_a_verdict(tmp_path, since_zero):
    root = _root(tmp_path)
    store = StrategyStore()
    try:
        _decided(store)
    finally:
        store.close()
    results = driver.check_decision_compliance(root, client=Manager({"verdict": "unclear"}),
                                               log=lambda _: None)  # fmt: skip
    assert [r["follows"] for r in results] == [None, None]
    obj = Objectives(root / "objectives.db")
    try:
        assert not obj.held_by_decision("obj") and obj.objective("obj")["state"] == "done"
    finally:
        obj.close()
