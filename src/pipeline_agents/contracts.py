"""Stable domain contracts. No coding-agent framework types cross this boundary."""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class TaskSpec:
    key: str
    objective: str
    paths: tuple[str, ...]
    capability: str
    checks: str
    dependencies: tuple[str, ...] = ()
    max_attempts: int = 3
    # Paths the task holds exclusively while it is in flight (D77); empty means all of
    # ``paths``. The other paths may be edited too, but do not serialize other tasks: a
    # change to a file another task also changed integrates only through a verified merge.
    claims: tuple[str, ...] = ()


@dataclass(frozen=True)
class Context:
    task_id: str
    objective: str
    paths: tuple[str, ...]
    base_commit: str
    files: dict[str, str]
    capabilities: dict[str, str]
    feedback: tuple[str, ...] = ()
    acceptance_checks: str = ""
    interfaces: tuple[str, ...] = ()
    # Hierarchical context (ADR-025). ``files`` and ``interfaces`` hold the curated package
    # shown to the model; ``briefing`` holds manager-supplied examples, outline and memory;
    # ``access`` ("package" for workers, "manager" or "reviewer" with read-only retrieval
    # tools) selects tools. ``execution`` is never shown to a model: repository, commit and
    # overlay used to materialize the run_checks workspace, plus the duplicate index.
    briefing: str = ""
    access: str = "package"
    execution: dict = field(default_factory=dict)


MODEL_FIELDS = ("task_id", "objective", "paths", "base_commit", "files", "capabilities",
                "feedback", "acceptance_checks", "interfaces", "briefing")  # fmt: skip


class InfrastructureFailure(RuntimeError):
    """The unit could not run because the model server or sandbox was unreachable. It says
    nothing about the task or the model, so it is recorded as an uncharged interruption
    (bounded by MAX_INTERRUPTIONS), never as a failed attempt (section 7)."""


class ChecksAmended(Exception):  # noqa: N818 - an outcome, not an error
    """D94: an implementer disputed one of its planned tests and an independent adjudicator
    amended it (validated by the platform). The attempt found a defective specification: it
    is not charged; the store records the original and the amendment (``Store.amend_checks``)
    and the next attempt continues from the saved draft with the amended test."""

    def __init__(self, checks, record, feedback):
        super().__init__(f"planned test {record.get('test')!r} amended")
        self.checks, self.record, self.feedback = checks, dict(record), str(feedback)


class ContextRequested(Exception):  # noqa: N818 - a worker's request, not an error
    """A package-only worker asks its manager for more context (it cannot expand it)."""

    def __init__(self, paths, reason):
        super().__init__(f"context request for {list(paths)}: {reason}")
        self.paths, self.reason = tuple(paths), str(reason)


@dataclass(frozen=True)
class Candidate:
    files: dict[str, str]
    discovery: str
    summary: str


@dataclass(frozen=True)
class Finding:
    category: str
    location: str
    evidence: str


@dataclass(frozen=True)
class Review:
    approved: bool
    findings: tuple[Finding, ...] = ()
    # D106: what the review established (failurepath.STATUSES); "" for reviews that do not say
    status: str = ""

    def __post_init__(self):
        if self.approved and self.findings:
            raise ValueError("Approval cannot have unresolved findings")
        if not self.approved and not self.findings:
            raise ValueError("Rejection requires concrete evidence")


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    output: str
    elapsed_seconds: float
    metadata: dict = field(default_factory=dict)


class WorkerAdapter(Protocol):
    """Implementations receive compact context, never storage or integration authority."""

    identity: str

    def implement(self, context: Context) -> Candidate: ...

    def review(self, context: Context, candidate: Candidate) -> Review: ...


@dataclass(frozen=True)
class PlannedTask:
    """One task of a strategic plan, before a manager adds acceptance checks."""

    id: str
    title: str
    objective: str
    paths: tuple[str, ...]
    capability: str
    depends_on: tuple[str, ...]
    acceptance_criteria: tuple[str, ...]


@dataclass(frozen=True)
class StrategicPlan:
    objective: str
    tasks: tuple[PlannedTask, ...]
    rationale: str


class PlannerAdapter(Protocol):
    """The Strategic General. Returns raw model text; the platform parses and validates it
    deterministically, so model output never enters the task DAG unchecked."""

    identity: str

    def plan(self, objective: str, context: dict, feedback: tuple[str, ...] = ()) -> str: ...
