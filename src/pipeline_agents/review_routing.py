"""Who reviews a submitted candidate: reciprocal peer review among coding agents, manager
review, or both in stages.

Policies (``[review] policy`` in the configuration):

``manager`` (default)
    A regional manager reviews: the task's own manager, or the other one when it is busy; a
    manager's own implementation is reviewed by the other manager. This is the policy the
    live runs used.
``peer``
    Another coding agent reviews, chosen by the rules below. After ``escalate_after`` peer
    rejections of the same task, the disagreement is escalated: a manager reviews instead and
    decides it (its verdict is final for that candidate).
``peer_then_manager``
    A peer reviews first; a peer approval is then reviewed by a manager. Both must approve the
    same candidate (the same generation and commit). Escalation as for ``peer``.

Peer reviewer selection (deterministic):

- never an author: no agent that implemented any generation of the task reviews it (no
  self-approval, not even of a revision of one's own earlier work);
- prefer a different model than the implementer's (cross-model review), then a different
  region (the workers of another regional manager: cross-region review), then the agent with
  the fewest reviews so far (rotation), then the name;
- an agent busy with other work is skipped; when no peer is eligible at all (one coding agent,
  or every one an author) the manager reviews.

Approvals are tied to a candidate: a revision (a new generation or commit) needs new
approvals, so an earlier approval never carries over to changed code. A rejected candidate
goes back to the implementers, and the next attempt prefers a coding agent that has not
already had its work on the task rejected (reassignment).
"""

from __future__ import annotations

from dataclasses import dataclass

POLICIES = ("manager", "peer", "peer_then_manager")
PEER, MANAGER = "peer", "manager"


@dataclass(frozen=True)
class ReviewPolicy:
    policy: str = "manager"
    prefer_cross_model: bool = True
    prefer_cross_region: bool = True
    escalate_after: int = 2
    reassign_after_rejection: bool = True
    # failed or rejected coding-agent attempts before a manager implements the task itself
    # (None: 1 under the manager policy, as the live runs used; 3 under the peer policies, so
    # rejected work is reassigned to other coding agents first)
    worker_attempts: int | None = None

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"review policy must be one of {POLICIES}")
        if self.escalate_after < 1:
            raise ValueError("escalate_after must be at least 1")
        if self.worker_attempts is not None and not 1 <= self.worker_attempts <= 8:
            raise ValueError("worker_attempts must be between 1 and 8")

    @property
    def attempts_before_manager(self) -> int:
        if self.worker_attempts is not None:
            return self.worker_attempts
        return 1 if self.policy == MANAGER else 3

    @classmethod
    def from_config(cls, section: dict | None) -> "ReviewPolicy":
        s = dict(section or {})
        attempts = s.get("worker_attempts")
        return cls(str(s.get("policy", "manager")), bool(s.get("prefer_cross_model", True)),
                   bool(s.get("prefer_cross_region", True)), int(s.get("escalate_after", 2)),
                   bool(s.get("reassign_after_rejection", True)),
                   None if attempts in (None, "") else int(attempts))


def regions(managers, workers, configured: dict | None = None) -> dict:
    """worker -> its regional manager: ``[hierarchy.regions]`` (manager -> [workers]) where
    configured, else the workers dealt round-robin to the managers in order."""
    out = {}
    for manager, members in (configured or {}).items():
        for w in members:
            out[w] = manager
    managers = list(managers)
    for i, w in enumerate(w for w in workers if w not in out):
        if managers:
            out[w] = managers[i % len(managers)]
    return out


def stage(policy: ReviewPolicy, approved_stages: set, peer_rejections: int) -> str | None:
    """The next review stage of a candidate (``peer`` or ``manager``), or None when the
    candidate has every approval it needs."""
    if policy.policy == MANAGER:
        return None if MANAGER in approved_stages else MANAGER
    escalated = peer_rejections >= policy.escalate_after
    if escalated:  # the manager settles a repeated disagreement
        return None if MANAGER in approved_stages else MANAGER
    if PEER not in approved_stages:
        return PEER
    if policy.policy == "peer_then_manager" and MANAGER not in approved_stages:
        return MANAGER
    return None


def final_stage(policy: ReviewPolicy, current: str, peer_rejections: int) -> bool:
    """Whether an approval at ``current`` completes the candidate's review."""
    return stage(policy, {current}, peer_rejections) is None


def peer_candidates(implementer: str, authors, workers, model_of: dict, region_of: dict,
                    route_manager: str, load: dict, policy: ReviewPolicy) -> list[str]:
    """Eligible peer reviewers, best first (busy ones included: the caller skips them)."""
    authors = set(authors) | {implementer}
    home_model = model_of.get(implementer)
    home_region = region_of.get(implementer, route_manager)
    eligible = [w for w in workers if w not in authors]

    def rank(w):
        return (policy.prefer_cross_model and model_of.get(w) == home_model,
                policy.prefer_cross_region and region_of.get(w) == home_region,
                load.get(w, 0), w)

    return sorted(eligible, key=rank)


def implementer_rank(worker: str, rejected: set, policy: ReviewPolicy):
    """Order of preference for the next implementation attempt (lower first): a worker whose
    work on the task a review rejected is chosen only when no other is idle (reassignment).
    (A worker that failed the task is not chosen at all, as before.)"""
    return (policy.reassign_after_rejection and worker in rejected, worker)
