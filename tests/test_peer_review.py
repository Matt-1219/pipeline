"""Reciprocal peer review: routing, staged approval, rejection, reassignment, re-review,
escalation and self-approval prevention (scripted adapters; no model inference)."""

import json

import pytest
from test_scheduler import ASSIGN, Fleet, events, setup, spec

from pipeline_agents import scheduler as sched_mod
from pipeline_agents.review_routing import (
    ReviewPolicy,
    final_stage,
    implementer_rank,
    peer_candidates,
    regions,
    stage,
)
from pipeline_agents.scheduler import MANAGERS, WORKERS

# ---- routing rules


def test_stages_per_policy():
    manager, peer = ReviewPolicy("manager"), ReviewPolicy("peer", escalate_after=2)
    staged = ReviewPolicy("peer_then_manager", escalate_after=2)
    assert stage(manager, set(), 0) == "manager" and stage(manager, {"manager"}, 0) is None
    assert stage(peer, set(), 0) == "peer" and stage(peer, {"peer"}, 0) is None
    assert stage(staged, set(), 0) == "peer"
    assert stage(staged, {"peer"}, 0) == "manager"
    assert stage(staged, {"peer", "manager"}, 0) is None
    # repeated peer rejections: a manager settles it
    assert stage(peer, set(), 2) == "manager" and stage(staged, {"peer"}, 2) == "manager"
    assert final_stage(staged, "peer", 0) is False and final_stage(peer, "peer", 0) is True


def test_invalid_policies_are_refused():
    with pytest.raises(ValueError):
        ReviewPolicy("anyone")
    with pytest.raises(ValueError):
        ReviewPolicy("peer", escalate_after=0)
    assert ReviewPolicy("manager").attempts_before_manager == 1
    assert ReviewPolicy("peer").attempts_before_manager == 3
    assert ReviewPolicy("peer", worker_attempts=5).attempts_before_manager == 5


def test_regions_are_configured_or_dealt_round_robin():
    assert regions(["m1", "m2"], ["w1", "w2", "w3"]) == {"w1": "m1", "w2": "m2", "w3": "m1"}
    assert regions(["m1", "m2"], ["w1", "w2", "w3"], {"m2": ["w1"]}) == {
        "w1": "m2", "w2": "m1", "w3": "m2"}


def test_peer_choice_is_cross_model_then_cross_region_then_rotation():
    model_of = {"w1": "a", "w2": "a", "w3": "b", "w4": "b"}
    region_of = {"w1": "m1", "w2": "m2", "w3": "m1", "w4": "m2"}
    policy = ReviewPolicy("peer")
    # w1 (model a, region m1) implemented: another model first, and another region among them
    assert peer_candidates("w1", {"w1"}, list(model_of), model_of, region_of, "m1", {},
                           policy) == ["w4", "w3", "w2"]
    # rotation: the least-loaded among equals
    assert peer_candidates("w1", {"w1"}, ["w3", "w4"], model_of, {}, "m1",
                           {"w4": 3, "w3": 1}, policy) == ["w3", "w4"]
    # no preferences: load, then name
    plain = ReviewPolicy("peer", prefer_cross_model=False, prefer_cross_region=False)
    assert peer_candidates("w1", {"w1"}, list(model_of), model_of, region_of, "m1", {},
                           plain) == ["w2", "w3", "w4"]


def test_authors_never_review_their_own_task():
    model_of = {"w1": "a", "w2": "b", "w3": "b"}
    # w2 wrote an earlier generation; w1 the current one: only w3 may review
    assert peer_candidates("w1", {"w1", "w2"}, list(model_of), model_of, {}, "m1", {},
                           ReviewPolicy("peer")) == ["w3"]
    assert peer_candidates("w1", {"w1", "w2", "w3"}, list(model_of), model_of, {}, "m1", {},
                           ReviewPolicy("peer")) == []


def test_a_rejected_author_is_the_last_choice_for_the_next_attempt():
    policy = ReviewPolicy("peer")
    ranked = sorted(["w1", "w2", "w3"], key=lambda w: implementer_rank(w, {"w1"}, policy))
    assert ranked == ["w2", "w3", "w1"]


# ---- the scheduler (scripted adapters)


def _units(store):
    return [dict(r) for r in store.db.execute(
        "SELECT t.key, a.kind, a.agent, a.generation, a.outcome FROM assignments a "
        "JOIN tasks t ON t.id=a.task_id ORDER BY a.started")]


def test_peer_policy_a_coding_agent_reviews_another_agents_work(tmp_path):
    repo, s = setup(tmp_path, Fleet(), review_policy=ReviewPolicy("peer"))
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=120)
    assert summary["states"] == {"integrated": 1}
    rows = _units(s.store)
    implementer = next(r["agent"] for r in rows if r["kind"] == "implement")
    reviewer = next(r["agent"] for r in rows if r["kind"] == "review")
    assert implementer in WORKERS and reviewer in WORKERS and reviewer != implementer
    assert not any(r["agent"] in MANAGERS for r in rows)  # managers coordinate, not review


def test_peer_then_manager_needs_both_approvals_of_the_same_candidate(tmp_path):
    repo, s = setup(tmp_path, Fleet(), review_policy=ReviewPolicy("peer_then_manager"))
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=120)
    assert summary["states"] == {"integrated": 1}
    reviews = [r for r in _units(s.store) if r["kind"] == "review"]
    assert [r["agent"] in WORKERS for r in reviews] == [True, False]
    assert [r["outcome"] for r in reviews] == ["stage_approved", "approved"]
    staged = events(s.store, "stage_approved")
    accepted = events(s.store, "accepted")
    assert len(staged) == 1 and len(accepted) == 1 and staged[0]["seq"] < accepted[0]["seq"]
    data = json.loads(staged[0]["data"])
    assert data["reviewer"] == reviews[0]["agent"]


def test_rejection_reassignment_re_review_and_escalation(tmp_path):
    """Every coding agent rejects; the task is reassigned to another coding agent after each
    rejection, each re-review sees the earlier findings and the author's account, and after
    ``escalate_after`` peer rejections a manager reviews and decides."""
    seen = []
    fleet = Fleet(reject_by=set(WORKERS),
                  on_review=lambda context: seen.append(json.loads(context.briefing or "{}")))
    policy = ReviewPolicy("peer", escalate_after=2, worker_attempts=3)
    repo, s = setup(tmp_path, fleet, review_policy=policy)
    s.submit(spec("alpha", attempts=5), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=120)
    assert summary["states"] == {"integrated": 1}
    rows = _units(s.store)
    implements = [r for r in rows if r["kind"] == "implement"]
    reviews = [r for r in rows if r["kind"] == "review"]
    # reassignment: the second and third attempts were by other coding agents
    assert len(implements) == 3 and len({r["agent"] for r in implements}) == 3
    assert all(r["agent"] in WORKERS for r in implements)
    # two peer rejections, then the manager referee approved
    assert [r["outcome"] for r in reviews] == ["rejected", "rejected", "approved"]
    assert reviews[-1]["agent"] in MANAGERS
    assert events(s.store, "review_escalated")
    # no reviewer had implemented the task when it reviewed (an earlier reviewer may implement
    # a later revision; then it never reviews again)
    for review in reviews:
        authors = {r["agent"] for r in implements if r["generation"] <= review["generation"]}
        assert review["agent"] not in authors
    # each re-review is given the earlier rejecting reviews (findings and reviewer)
    from types import SimpleNamespace

    from pipeline_agents.coordinator import Coordinator

    task = s.store.task(s.store.task("alpha")["id"])
    earlier = Coordinator.earlier_reviews(SimpleNamespace(store=s.store), task)
    assert [e["reviewer"] for e in earlier] == [r["agent"] for r in reviews[:2]]
    assert earlier[-1]["findings"] == ["bug at x: fixture rejection"]


def test_a_reviewer_is_never_an_author_even_if_routing_says_so(tmp_path, monkeypatch):
    """Defence in depth: the coordinator refuses a review by an author of the task."""
    monkeypatch.setattr(sched_mod, "peer_candidates",
                        lambda implementer, *a, **k: [implementer])
    repo, s = setup(tmp_path, Fleet(), review_policy=ReviewPolicy("peer"))
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=3, drain_seconds=1)
    assert summary["states"] != {"integrated": 1}
    assert events(s.store, "self_review_refused")
    assert not events(s.store, "accepted")


def test_an_approval_of_an_earlier_candidate_does_not_count(tmp_path):
    repo, s = setup(tmp_path, Fleet(), review_policy=ReviewPolicy("peer_then_manager"))
    task_id = s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    with s.store.transaction():
        s.store.db.execute("UPDATE tasks SET generation=2, candidate_commit='c2' WHERE id=?",
                           (task_id,))
        s.store.db.execute("INSERT INTO reviews VALUES('r1', ?, 1, ?, 'c1', ?)",
                           (task_id, WORKERS[1], json.dumps({"approved": True, "findings": []})))
        s.store.db.execute("INSERT INTO reviews VALUES('r2', ?, 2, ?, 'c1', ?)",
                           (task_id, WORKERS[1], json.dumps({"approved": True, "findings": []})))
    task = s.store.task(task_id)
    assert s._approved_stages(task) == set()  # stale: another generation or another commit
    with s.store.transaction():
        s.store.db.execute("INSERT INTO reviews VALUES('r3', ?, 2, ?, 'c2', ?)",
                           (task_id, WORKERS[1], json.dumps({"approved": True, "findings": []})))
    assert s._approved_stages(task) == {"peer"}


def test_the_manager_policy_is_unchanged(tmp_path):
    repo, s = setup(tmp_path, Fleet(), review_policy=ReviewPolicy("manager"))
    s.submit(spec("alpha"), "bounded", "manager-research", ASSIGN)
    s.run(max_seconds=120)
    reviews = [r for r in _units(s.store) if r["kind"] == "review"]
    assert len(reviews) == 1 and reviews[0]["agent"] in MANAGERS
