"""Engineering runs: a target repository, generated or supplied tasks, the scheduler (ADR-044).

    python -m pipeline_agents.engineering.driver init ROOT SOURCE_REPO [COMMIT] [CONFIG_JSON]
    python -m pipeline_agents.engineering.driver seed ROOT [--count N] [--seed S]
    python -m pipeline_agents.engineering.driver submit ROOT [--tier worker|manager]
    python -m pipeline_agents.engineering.driver run ROOT [--seconds T] [--decode-budget B]
    python -m pipeline_agents.engineering.driver report ROOT
    python -m pipeline_agents.engineering.driver adopt ROOT KEY (a backlog objective)
    python -m pipeline_agents.engineering.driver sync ROOT      (task outcomes -> objective)
    python -m pipeline_agents.engineering.driver brief ROOT     (the objective as context)
    python -m pipeline_agents.engineering.driver goal ROOT GOAL_JSON   (record a goal, D78)
    python -m pipeline_agents.engineering.driver plan ROOT KEY [--rounds R]  (27B plan + review)
    python -m pipeline_agents.engineering.driver verify ROOT KEY  (the goal's tests on main)
    python -m pipeline_agents.engineering.driver map ROOT [FOCUS ...]  (architecture of main)
    python -m pipeline_agents.engineering.driver status ROOT    (objectives, plans, units in flight)
    python -m pipeline_agents.engineering.driver queue ROOT     (goals: queued ... parked, D163)
    python -m pipeline_agents.engineering.driver pin COMMIT [ROOT ...]  (deploy code to runs, D162)
    python -m pipeline_agents.engineering.driver monitor [--seconds S]  (pool/host samples, D165)
    python -m pipeline_agents.engineering.driver summary [--hours H] [ROOT ...]  (operator page)
    python -m pipeline_agents.engineering.driver session --until HH:MM ROOT ...  (unattended, D166)
    python -m pipeline_agents.engineering.driver goalgen propose|evaluate|admit ...
    python -m pipeline_agents.engineering.driver resume ROOT KEY --reason R [--instructions T]
    python -m pipeline_agents.engineering.driver abandon ROOT KEY --reason R  (a parked objective)

``init`` makes ROOT/repo.git, a bare clone whose ``main`` the run's integrator owns; the
source repository is only read. ``seed`` generates validated repair tasks and commits their
defects to that clone's main. The tasks become the items of a durable objective
(ROOT/objectives.db); ``submit`` dispatches its ready items to the run's store and ``run``
drives them with the hierarchical scheduler against the running pool (Ornith workers, 27B
managers and reviewers), syncing outcomes back; both are resumable and idempotent.
``report`` joins the durable records into one table.
"""

import json
import sys
import time
from pathlib import Path

from ..durable import atomic_json
from ..models import PLAN_REVIEWER
from ..repository import git, worktree
from .adapter import (
    MANAGER_LIMITS,
    REVIEW_LIMITS,
    WORKER_LIMITS,
    EngineerAdapter,
    EngineeringGate,
)
from .codegraph import GraphCache
from .objectives import Objectives
from .poollease import PoolDraining
from .taskgen import generate
from .testrun import ENGINEERING_IMAGE, Profile, TestService
from .toolloop import PoolClient
from .workspace import Layout, load_tree

CONFIG = "engineering.json"
DEFAULT_PROFILE = {"style": "pytest", "image": ENGINEERING_IMAGE,
                   "args": ["-m", "not docker and not live"], "memory_mb": 4096,
                   "tmpfs_mb": 512, "pids": 512, "timeout": 900}  # fmt: skip
# D153 (2026-11-16): Ornith engineering workers reason with 1,024 tokens per answer. A/B on 12
# seeded repairs (runs/reasoning-ab-1116, arms interleaved): b1024 accepted 12 of 12 with 64,967
# completion tokens and 5,323 model-s; b2048 10 of 12, 107,437 and 8,827 (its two rejections
# were cells interrupted and resumed; without those two pairs both arms accept 10 of 10 and
# b1024 uses 19% fewer tokens, 29% fewer model-seconds). Measured on single-defect repairs only.
WORKER_REASONING = 1024
MANAGER_REASONING = 2048
CRITIC_REASONING = 1536


def config(root: Path) -> dict:
    return json.loads((root / CONFIG).read_text())


def layout_of(cfg) -> Layout:
    return Layout.from_dict(cfg.get("layout"))


def service(root: Path, cfg=None) -> TestService:
    cfg = cfg or config(root)
    return TestService(root / "repo.git", Profile.from_dict(cfg.get("profile")),
                       root / "tests")  # fmt: skip


# The harness never develops itself: a target repository whose tree contains this platform's
# orchestration code is refused at ``init`` and again before every run. Agents may change the
# repositories they are given, never the hierarchy that supervises them.
HARNESS_MARKERS = ("src/pipeline_agents/scheduler.py", "src/pipeline_agents/engineering/driver.py")


class SelfTargetRefused(PermissionError):
    pass


def refuse_self_target(repo: Path, commit: str = "HEAD"):
    """SelfTargetRefused when ``commit`` of ``repo`` contains the harness's own code."""
    for marker in HARNESS_MARKERS:
        try:
            git(repo, "cat-file", "-e", f"{commit}:{marker}")
        except RuntimeError:
            continue
        raise SelfTargetRefused(
            f"{repo} contains this harness ({marker}): the platform does not modify its own "
            "orchestration code")


def init(root: Path, source: Path, commit: str = "HEAD", overrides=None):
    """Create the run root with a bare clone of ``source`` whose main is ``commit``."""
    if (root / CONFIG).exists():
        raise FileExistsError(f"{root} is already initialized")
    commit = git(source, "rev-parse", commit)
    refuse_self_target(source, commit)
    root.mkdir(parents=True, exist_ok=True)
    repo = root / "repo.git"
    git(root, "clone", "--bare", "--no-hardlinks", str(source), str(repo))
    git(repo, "update-ref", "refs/heads/main", commit)
    git(repo, "symbolic-ref", "HEAD", "refs/heads/main")
    cfg = {"source": str(source), "commit": commit, "layout": {},
           "profile": dict(DEFAULT_PROFILE)}  # fmt: skip
    for key, value in (overrides or {}).items():
        cfg[key] = {**cfg.get(key, {}), **value} if isinstance(value, dict) else value
    atomic_json(root / CONFIG, cfg)
    return cfg


def seed(root: Path, count=8, seed_value=1112, log=print):
    """Generate validated repair tasks on main and commit their defects as one seed commit."""
    cfg = config(root)
    repo = root / "repo.git"
    if (root / "tasks.json").exists():
        raise FileExistsError("tasks.json exists: this run is already seeded")
    base = git(repo, "rev-parse", "refs/heads/main")
    files = load_tree(repo, base, layout_of(cfg))
    cache = GraphCache(root / "codegraph.db")
    graph = cache.graph(files, layout_of(cfg).source_roots)
    log(f"graph: {graph.stats}")
    tests = service(root, cfg)
    baseline = tests.run(base, {}, None)
    if not baseline.reported or not baseline.outcomes:
        from .testrun import compact_output

        raise RuntimeError("the test profile runs no test on the base tree ("
                           f"{baseline.summary()}); fix the run's profile before seeding:\n"
                           + compact_output(baseline.output, 1500))  # fmt: skip
    log(f"baseline: {baseline.summary()}")
    tasks = generate(tests, base, graph, files, seed_value, count, log=log)
    cache.close()
    if not tasks:
        # 2026-11-15: seed 1115 drew 7 candidates (one per source file) and validated none;
        # the seed then failed on an empty commit with an empty git error
        raise RuntimeError(f"seed {seed_value} produced no validated repair task; try another "
                           "seed (taskgen draws at most one mutation per source file)")
    work = root / "seed-worktree"
    worktree(repo, work, base)
    for task in tasks:
        (work / task.mutation["path"]).write_text(task.source)
    git(work, "add", "--", *[t.mutation["path"] for t in tasks])
    git(work, "commit", "-m", f"Seeded defects for {len(tasks)} repair tasks (taskgen seed "
                              f"{seed_value})")  # fmt: skip
    seeded = git(work, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/heads/main", seeded, base)
    record = {"seed": seed_value, "base": base, "seeded": seeded,
              "tasks": [{"key": t.key, "mutation": t.mutation, "fail_to_pass": t.fail_to_pass,
                         "test_files": t.test_files, "scope": t.scope, "rank": t.rank,
                         "file_rank": t.file_rank, "objective": t.objective(),
                         "checks": t.checks(), "record": t.record()} for t in tasks]}  # fmt: skip
    atomic_json(root / "tasks.json", record)
    log(f"seeded {len(tasks)} tasks at {seeded[:12]} (base {base[:12]})")
    return record


def _drain_signal() -> bool:
    """D214: the pool is being drained for a planned stop (a strategic window)."""
    from ..topology import POOL_STATE
    from .poollease import draining

    return draining(POOL_STATE) is not None


def _lease(root: Path, what: str):
    """D204: a pool lease for model work of ``root`` (``poollease``)."""
    from ..topology import POOL_STATE
    from .poollease import lease

    return lease(POOL_STATE, what, root=Path(root).name)


def _pool():
    from ..pool_host import read
    from ..topology import POOL_STATE

    return read(POOL_STATE)


def campaign_dir() -> Path:
    """D207: the campaign controller's state (``runs/campaign``, beside the pool state)."""
    from ..topology import POOL_STATE

    return Path(POOL_STATE).parent / "campaign"


def pool_health():
    """Require a ready pool and apply the host memory governor to managed inference."""
    record = _pool()
    if record is None:
        return False, "pool not ready"
    if record.get("external"):
        # External endpoints manage their own model memory, including for loopback URLs.
        return True, "external pool ready"

    from ..campaign.governor import GIB, WARNING_GIB, published
    from ..scheduler import memory_health

    ok, detail = memory_health(floor=int(WARNING_GIB * GIB))
    if not ok:
        return ok, detail
    state = published(campaign_dir())
    if state is not None and state.get("level") != "normal":
        return False, f"memory governor: {state['level']} ({'; '.join(state['reasons'])[:200]})"
    return True, detail


# Safety machinery of this platform: a change to these paths is reviewed twice (the second pass
# on failure paths) and needs an operator's reading. Defence in depth only: ``init`` and ``run``
# refuse a target that contains the harness (``refuse_self_target``).
PIPELINE_SENSITIVE = (
    "src/pipeline_agents/engineering/testrun.py", "src/pipeline_agents/engineering/adapter.py",
    "src/pipeline_agents/integration.py", "src/pipeline_agents/scheduler.py",
    "src/pipeline_agents/coordinator.py", "src/pipeline_agents/storage.py",
    "src/pipeline_agents/sandbox.py",
)  # fmt: skip


def sensitive_paths(root: Path, cfg=None) -> tuple:
    """The run's sensitive path prefixes: ``sensitive`` in its configuration, or this
    platform's safety machinery when the target is a checkout of the platform."""
    cfg = cfg or config(root)
    if "sensitive" in cfg:
        return tuple(cfg["sensitive"])
    try:
        git(root / "repo.git", "cat-file", "-e", "refs/heads/main:src/pipeline_agents/scheduler.py")
    except RuntimeError:
        return ()
    return PIPELINE_SENSITIVE


def factories(root: Path, cfg=None):
    """(adapter_factory, sandbox_factory) for the scheduler."""
    from ..models import MANAGERS
    from ..pool_host import endpoint, slot_context

    cfg = cfg or config(root)
    layout = layout_of(cfg)

    def adapter_factory(agent, model, role):
        record = _pool()
        if record is None:
            raise RuntimeError("pool host is not ready")
        manager = agent in MANAGERS  # by role: managers and workers may share a model
        budget = (CRITIC_REASONING if role == "critic" else MANAGER_REASONING) if manager else (
            WORKER_REASONING)
        from ..models import worker_server

        server = "manager" if manager else worker_server(model)
        client = PoolClient(endpoint(record, server), record["key"], temperature=0.2,
                            reasoning_budget=budget,
                            ctx_per_slot=slot_context(record, server))  # fmt: skip
        def adjudicator():  # D94: always a 27B, fresh context, critic budget
            return PoolClient(endpoint(record, "manager"), record["key"], temperature=0.2,
                              ctx_per_slot=slot_context(record, "manager"),
                              reasoning_budget=CRITIC_REASONING)  # fmt: skip

        return EngineerAdapter(
            root / "inference", client, f"engineer/{model}/{role}", service(root, cfg), layout,
            limits=MANAGER_LIMITS if manager else WORKER_LIMITS, review_limits=REVIEW_LIMITS,
            graph_db=root / "codegraph.db", sensitive=sensitive_paths(root, cfg),
            adjudicator=adjudicator if cfg.get("disputes", True) else None,
            navigation_ab=cfg.get("navigation_ab") if manager else None,
            agent=agent)  # fmt: skip

    def sandbox_factory():
        return EngineeringGate(service(root, cfg), root / "codegraph.db", layout,
                               probes=cfg.get("probes", True),
                               waivers=cfg.get("failure_waivers", ()),
                               goal_checks=goal_checks_of(root),
                               binding=binding_of(root))  # fmt: skip

    return adapter_factory, sandbox_factory


def scheduler(root: Path, worker_slots=4, decode_budget=6, health=pool_health, drain=False,
              **kwargs):  # fmt: skip
    from ..scheduler import Scheduler

    adapter_factory, sandbox_factory = factories(root)
    kwargs.setdefault("attempt_check", planned_attempt_check(root))
    kwargs.setdefault("satisfied_check", satisfied_on_main(root))
    kwargs.setdefault("prerequisite_check", prerequisite_check(root))
    kwargs.setdefault("prerequisite_added", prerequisite_recorder(root))
    kwargs.setdefault("drain_signal", _drain_signal)  # D214
    return Scheduler(root / "runtime", root / "repo.git", adapter_factory, sandbox_factory,
                     manager_slots=2, worker_slots=worker_slots, health=health,
                     decode_budget=decode_budget, decode_cost={"manager": 4, "worker": 1},
                     drain=drain, gate_units=True, **kwargs)  # fmt: skip


def _task_objective(root: Path, task_id: str):
    """(task key, objective key or None) of a scheduler task of this run root."""
    from ..storage import Store

    store = Store(root / "runtime" / "state.db")
    try:
        row = store.db.execute("SELECT key FROM tasks WHERE id=?", (task_id,)).fetchone()
    finally:
        store.close()
    if row is None:
        return None, None
    if not (root / "objectives.db").exists():
        return row["key"], None
    obj = objectives(root)
    try:
        item = obj.item(row["key"], missing_ok=True)
        return row["key"], (item["objective"] if item is not None else None)
    finally:
        obj.close()


def binding_of(root: Path):
    """checks_dir, changed paths -> (the binding decisions in the task's scope, a recorder of
    their compliance) for the engineering gate (``binding.gate_violations``)."""
    def resolve(checks_dir: Path, changed):
        from .binding import Decisions

        if not (root / "decisions.db").exists():
            return [], None
        task, objective = _task_objective(root, Path(checks_dir).name)
        reg = Decisions.of(root)
        try:
            active = reg.active(objective, list(changed))
        finally:
            reg.close()

        def record(decisions, violations, commit):
            reg = Decisions.of(root)
            try:
                bad = {v["decision"]: v for v in violations}
                for d in decisions:
                    v = bad.get(d["id"])
                    reg.record_compliance(d["id"], f"gate:{task}", commit,
                                          "violated" if v else "complied",
                                          json.dumps(v) if v else "")
            finally:
                reg.close()

        return active, record

    return resolve


def goal_checks_of(root: Path):
    """D136: checks_dir (runtime/checks/<task id>) -> the operator's acceptance tests of the
    objective the task's item belongs to, or None (generated repairs, no objective tests)."""
    def resolve(checks_dir: Path):
        from ..storage import Store

        if not (root / "objectives.db").exists():
            return None
        store = Store(root / "runtime" / "state.db")
        try:
            row = store.db.execute("SELECT key FROM tasks WHERE id=?",
                                   (Path(checks_dir).name,)).fetchone()  # fmt: skip
        finally:
            store.close()
        if row is None:
            return None
        obj = objectives(root)
        try:
            item = obj.item(row["key"], missing_ok=True)
            accepted = obj.acceptance(item["objective"]) if item is not None else None
        finally:
            obj.close()
        return (accepted["checks"] or None) if accepted is not None else None

    return resolve


def satisfied_on_main(root: Path):
    """D126: {"head", "evidence"} when a task's acceptance tests all pass on the current main
    (run in the sandbox; the checks must report and contain tests), else None."""
    def check(task):
        spec = json.loads(task["spec"])
        if not spec.get("checks"):
            return None
        head = git(root / "repo.git", "rev-parse", "refs/heads/main")
        ok, summary = checks_pass_on(service(root), head, spec["checks"])
        return {"head": head, "evidence": f"on main {head[:12]}: {summary}"} if ok else None

    return check


def checks_pass_on(tests, commit, checks) -> tuple:
    """(True, summary) when an acceptance file passes on ``commit``: its own tests, and the
    repository tests it declares with ``# pipeline-require-pass`` (a generated repair's file is
    only that declaration plus a test that always passes: running the file alone said
    "satisfied" for a defect still on main, found while testing D126)."""
    from .testrun import required_tests

    required = required_tests(checks)
    files = sorted({t.split("::", 1)[0] for t in required})
    report = tests.run(commit, None, files, {"test_acceptance.py": checks})
    own = {t: o for t, o in report.outcomes.items() if t.startswith("checks/")}
    ok = (report.reported and bool(own) and all(o == "pass" for o in own.values())
          and all(report.outcomes.get(t) == "pass" for t in required))  # fmt: skip
    return ok, report.summary()


def planned_attempt_check(root: Path):
    """D112 before every attempt of a planned item's task: its tests rely on a symbol only a
    later, dependent item provides (live 2026-11-14: two 40-minute 27B attempts were spent on
    such an item before it blocked)."""
    def check(task):
        if not (root / "objectives.db").exists():
            return []
        obj = objectives(root)
        try:
            item = obj.item(task["key"], missing_ok=True)
        finally:
            obj.close()
        return tests_rely_on_later_items(root, item) if item is not None else []

    return check


def prerequisite_check(root: Path, cfg=None):
    """D155 before an attempt of a planned item: open siblings of its objective that its
    tests need on the current main (imports, then a plain run in the sandbox)."""
    from .objectives import OPEN
    from .prerequisites import find_prerequisites

    def as_item(row):
        spec = json.loads(row["spec"])
        return {"key": row["key"], "scope": spec.get("scope", []),
                "objective": spec.get("objective", ""), "tests": spec.get("checks", ""),
                "provides": (spec.get("record") or {}).get("contract") or []}  # fmt: skip

    def check(task):
        if not (root / "objectives.db").exists():
            return []
        obj = objectives(root)
        try:
            row = obj.item(task["key"], missing_ok=True)
            if row is None:
                return []
            siblings = {r["key"]: as_item(r) for r in obj.items(row["objective"], OPEN)
                        if r["key"] != row["key"]}  # fmt: skip
        finally:
            obj.close()
        if not siblings:
            return []
        conf = cfg or config(root)
        head = git(root / "repo.git", "rev-parse", "refs/heads/main")
        files = load_tree(root / "repo.git", head, layout_of(conf))
        tests = service(root, conf)
        return find_prerequisites(as_item(row), siblings, files,
                                  run=lambda src: tests.run(head, {}, [],
                                                            {"test_plan_item.py": src}))

    return check


def prerequisite_recorder(root: Path):
    """D155: mirror a dispatch-time edge into the objective (item_deps and a decision)."""
    def record(task, added):
        obj = objectives(root)
        try:
            if obj.item(task["key"], missing_ok=True) is None:
                return
            for key, evidence in added:
                obj.add_dependency(task["key"], key, evidence)
        finally:
            obj.close()

    return record


def objectives(root: Path) -> Objectives:
    return Objectives(root / "objectives.db")


WORKER_MAX_RANK = 3  # D128: measured A/B of 2026-11-15 (was 1)


def repair_tier(task, tier="worker", max_rank=WORKER_MAX_RANK):
    """Capability-aware first tier of a generated repair (2026-11-13): Ornith only when
    localization ranks the defective symbol first. In run A and the 2026-11-13 baseline Ornith
    fixed every rank-1 task it attempted (4 of 4) and failed every other one (3 of 3), each
    failure a 25-minute session before the escalation. D128 (``max_rank``, run config
    ``worker_max_rank``, default 3): after D116 put the files of the three best-ranked
    symbols in every scope, Ornith fixed 3 of 3 rank-3 tasks; on the same six seeded tasks
    (seed 1115) rank <= 3 used 130 27B unit-minutes against 278 with rank 1, 6/6 both."""
    if tier != "worker":
        return tier
    rank = task.get("rank")
    return "worker" if rank is not None and rank <= max_rank else "manager"


def plan(root: Path, tier="worker", managers=None):
    """Record tasks.json as the items of a durable objective (idempotent). Returns its key."""
    if managers is None:
        from ..models import PLAN_REVIEWER, PLANNER

        managers = (PLANNER, PLAN_REVIEWER)
    record = json.loads((root / "tasks.json").read_text())
    key = f"repair-seed-{record['seed']}"
    max_rank = int(config(root).get("worker_max_rank", WORKER_MAX_RANK))
    obj = objectives(root)
    try:
        obj.create(key, f"Restore the test suite: {len(record['tasks'])} seeded defects",
                   "Each item is one group of failing tests with a defect in the production "
                   "code. An item is done when its tests pass again and nothing else broke.")
        for i, task in enumerate(record["tasks"]):
            obj.add_item(key, task["key"], f"Make {len(task['fail_to_pass'])} failing tests "
                         f"in {', '.join(task['test_files'])} pass", "repair",
                         {"objective": task["objective"], "scope": task["scope"],
                          "checks": task["checks"], "record": task["record"],
                          "tier": repair_tier(task, tier, max_rank),
                          "manager": managers[i % len(managers)], "max_attempts": 3})
    finally:
        obj.close()
    return key


def submit(root: Path, tier="worker", sched=None):
    """Dispatch every ready item of the run's objective to the scheduler (idempotent)."""
    key = plan(root, tier)
    own = sched is None
    sched = sched or scheduler(root)
    obj = objectives(root)
    try:
        return obj.dispatch(key, sched)
    finally:
        obj.close()
        if own:
            sched.close()


def sync(root: Path, key=None):
    """Copy task outcomes of the run's store into the objective. Returns its status."""
    from ..storage import Store

    record = json.loads((root / "tasks.json").read_text())
    key = key or f"repair-seed-{record['seed']}"
    obj, store = objectives(root), Store(root / "runtime" / "state.db")
    try:
        obj.sync(key, store, root / "repo.git")
        return obj.status(key)
    finally:
        obj.close()
        store.close()


def graph_of(root: Path, cfg=None):
    """commit -> code graph of that commit of the run's repository (cached by blob)."""
    cfg = cfg or config(root)
    layout = layout_of(cfg)

    def build(commit):
        cache = GraphCache(root / "codegraph.db")
        try:
            return cache.graph(load_tree(root / "repo.git", commit, layout), layout.source_roots)
        finally:
            cache.close()

    return build


def contract_precheck(root: Path, cfg=None):
    """A dispatch precheck (D78): the symbols a planned item relies on must exist on main as
    its plan states. A prerequisite that integrated without delivering them is caught here,
    before an implementer works against a broken premise."""
    from .architecture import check_contract

    build, graphs = graph_of(root, cfg), {}

    def precheck(item, spec):
        problems = tests_rely_on_later_items(root, item, cfg)  # D112, for adopted plans
        uses = (spec.get("record") or {}).get("uses") or []
        if not uses:
            return problems
        head = git(root / "repo.git", "rev-parse", "refs/heads/main")
        if head not in graphs:
            graphs[head] = build(head)
        return problems + check_contract(graphs[head], uses)

    return precheck


def tests_rely_on_later_items(root: Path, item, cfg=None) -> list[str]:
    """D112 at dispatch: problems of an adopted item whose tests rely on a symbol that only a
    later, dependent item of its objective provides (it cannot pass them in its scope)."""
    from .planner import test_dependency_problems

    cfg = cfg or config(root)
    obj = objectives(root)
    try:
        rows = obj.items(item["objective"])
        plan = {}
        for row in rows:
            if row["state"] == "abandoned":
                continue
            spec = json.loads(row["spec"])
            plan[row["key"]] = {"key": row["key"], "scope": spec.get("scope", []),
                                "provides": (spec.get("record") or {}).get("contract") or [],
                                "tests": spec.get("checks", ""), "holdout": "",
                                "depends_on": obj.deps(row["key"])}  # fmt: skip
    finally:
        obj.close()
    head = git(root / "repo.git", "rev-parse", "refs/heads/main")
    files = load_tree(root / "repo.git", head, layout_of(cfg))
    return [p for p in test_dependency_problems(plan, files)
            if p.startswith(f"{item['key']}: its planned tests use")]


def plan_freshness(root: Path, cfg=None):
    """A dispatch hook (D85): compare a planned item's premises with the current main.

    An item records the commit it was planned against. When main has since changed a file
    in the item's scope (another objective, an operator commit, a sibling item merged on the
    same file), the item gets a note of what changed there (files and symbols) for its
    implementer, and its own frozen tests are run on main first: if they already pass, the
    work is done (by whatever changed main) and the item is settled without a model. Items
    whose scope did not change cost nothing."""
    from .impact import delta

    cfg = cfg or config(root)
    repo, build, graphs = root / "repo.git", graph_of(root, cfg), {}
    tests = service(root, cfg)

    def graph(commit):
        if commit not in graphs:
            graphs[commit] = build(commit)
        return graphs[commit]

    def check(item, spec, base):
        record = spec.get("record") or {}
        planned = record.get("planned_at") or base
        head = git(repo, "rev-parse", "refs/heads/main")
        if not planned or planned == head:
            return None
        scope = set(spec.get("scope") or ())
        changed = [p for p in git(repo, "diff", "--name-only", planned, head).splitlines()
                   if p in scope]  # fmt: skip
        if not changed:
            return None
        symbols = [i for i in delta(graph(planned), graph(head)).changed
                   if i.split("::", 1)[0] in scope]  # fmt: skip
        log = git(repo, "log", "--format=%h %s", f"{planned}..{head}", "--", *changed)
        drift = (f"MAIN CHANGED IN YOUR SCOPE SINCE THIS ITEM WAS PLANNED (at {planned[:10]}; "
                 f"main is now {head[:10]}). Read the current code before relying on the plan "
                 f"text.\n  files: {', '.join(changed)}\n"
                 + (f"  symbols changed: {', '.join(symbols[:12])}\n" if symbols else "")
                 + "  commits:\n" + "\n".join("    " + c for c in log.splitlines()[:8]))
        satisfied = False
        if spec.get("checks"):
            satisfied = checks_pass_on(tests, head, spec["checks"])[0]
        return {"head": head, "drift": drift, "satisfied": satisfied, "changed": changed}

    return check


def save_goal(root: Path, path: Path):
    from .planner import Goal

    data = json.loads(Path(path).read_text())
    goal = Goal.from_dict(data)
    (root / "goals").mkdir(exist_ok=True)
    target = root / "goals" / f"{goal.key}.json"
    if target.exists() and json.loads(target.read_text()) != data:
        raise FileExistsError(f"goal {goal.key} is already recorded with other content")
    atomic_json(target, data)
    return goal


def goal_review(root: Path, key, complete=None) -> dict:
    """D179: the D167 goal review of a recorded goal (an operator's included), advisory: written
    to ``plans/<key>/goal-review.json`` and shown in the queue; it changes nothing. Live
    2026-11-18: the operator goals ``cachetools-async``/``-methods`` never had this review; replayed
    against the code they were written for, it flagged the requirement-5 wording that later
    parked both objectives. Only the goal's description is reviewed (never its tests)."""
    from . import goalgen

    if complete is None:
        from ..pool_host import endpoint, slot_context

        record = _pool()
        if record is None:
            raise RuntimeError("pool host is not ready")
        critic = PoolClient(endpoint(record, "manager"), record["key"], temperature=0.2,
                            reasoning_budget=CRITIC_REASONING,
                            ctx_per_slot=slot_context(record, "manager"))

        def complete(messages):
            return critic.chat(messages, None, 4096, 900)["content"]

    goal = load_goal(root, key)
    proposal = {"key": key, "root": root.name, "title": goal.title,
                "description": goal.description}
    # the code the goal was written against: main when its objective was created (today's main
    # holds the objective's own work: live 2026-11-18, "already exists" for cachetools-async)
    base = None
    if (root / "objectives.db").exists():
        obj = objectives(root)
        try:
            row = obj.objective(key, missing_ok=True)
        finally:
            obj.close()
        if row is not None:
            base = git(root / "repo.git", "rev-list", "-n1", f"--before={int(row['created'])}",
                       "refs/heads/main") or None
    verdict = goalgen.review(complete, proposal, goalgen.public_api(root, commit=base),
                             goalgen.named_source(root, proposal, commit=base))
    result = {**verdict, "advisory": True, "time": time.time(), "base": base,
              "note": "an operator decides; nothing was changed"}
    atomic_json(root / "plans" / key / "goal-review.json", result)
    return result


def load_goal(root: Path, key):
    from .planner import Goal

    return Goal.from_dict(json.loads((root / "goals" / f"{key}.json").read_text()))


class PlanningBusy(RuntimeError):
    """D157: another process is planning this goal."""


def _planning_lock(root: Path, key):
    """An exclusive, non-blocking lock on ``plans/<key>/planning.lock`` (held while a goal is
    planned, by ``driver plan`` or by the run's queue); raises PlanningBusy when held."""
    import fcntl

    (root / "plans" / key).mkdir(parents=True, exist_ok=True)
    handle = open(root / "plans" / key / "planning.lock", "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise PlanningBusy(f"goal {key} is being planned by another process") from None
    return handle


def plan_objective(root: Path, key, rounds=2, log=print):
    """Plan a recorded goal with the 27B managers (planner, then the other as reviewer),
    and adopt the plan as a durable objective if it is approved. Resumable. One planner per
    goal at a time (D157)."""
    lock = _planning_lock(root, key)
    try:
        return _plan_objective(root, key, rounds, log)
    finally:
        lock.close()


def _plan_objective(root: Path, key, rounds=2, log=print):
    from ..pool_host import endpoint, slot_context
    from .planner import adopt_plan, plan_goal
    from .workspace import Workspace

    cfg = config(root)
    layout = layout_of(cfg)
    goal = load_goal(root, key)
    repo = root / "repo.git"
    base_file = root / "goals" / f"{key}.base"
    if not base_file.exists():
        base_file.write_text(git(repo, "rev-parse", "refs/heads/main"))
    base = base_file.read_text().strip()
    # D191: a validated one-item generated goal may take the direct plan (root option, A/B)
    from .fastpath import arm, direct_plan, record_choice

    raw = json.loads((root / "goals" / f"{key}.json").read_text())
    choice, why = arm(cfg, raw)
    if cfg.get("direct_plans") in ("on", "ab"):
        log(f"fast path for {key}: {record_choice(root, key, choice, why, raw)}")
    if choice == "direct":
        try:
            outcome = direct_plan(root, goal, base, why)
        except ValueError as exc:
            log(f"direct plan of {key} not possible ({exc}); planning normally")
            record_choice(root, key, "planned", f"direct plan not possible: {exc}", raw)
        else:
            obj = objectives(root)
            try:
                outcome["adopted"] = adopt_plan(obj, goal, outcome, base, layout.source_roots,
                                                planner="platform (direct plan, D191)",
                                                reviewer=PLAN_REVIEWER)  # fmt: skip
                log(obj.brief(key))
            finally:
                obj.close()
            return outcome
    record = _pool()
    if record is None:
        raise RuntimeError("pool host is not ready")

    def client(budget):
        return PoolClient(endpoint(record, "manager"), record["key"], temperature=0.2,
                          ctx_per_slot=slot_context(record, "manager"),
                          reasoning_budget=budget)  # fmt: skip

    def workspace():
        cache = GraphCache(root / "codegraph.db")
        return Workspace.from_repo(repo, base, scope=(), layout=layout, cache=cache)

    lineage = successor_inputs(root, goal, base, cfg)
    outcome = plan_goal(goal, workspace, client(MANAGER_REASONING), client(CRITIC_REASONING),
                        root / "plans" / key, service(root, cfg), commit=base, rounds=rounds,
                        log_fn=log, item_history=recorded_history(root),
                        brief=lineage["brief"], reserved=lineage["reserved"],
                        oracle=lineage["oracle"], inherited=lineage["inherited"],
                        specifications=lineage["specifications"],
                        inherited_files=lineage["files"])  # fmt: skip
    if outcome.get("approved"):
        obj = objectives(root)
        try:
            outcome["adopted"] = adopt_plan(obj, goal, outcome, base, layout.source_roots,
                                            predecessors=lineage["predecessors"])  # fmt: skip
            if goal.continues:
                obj.supersede(goal.continues, key, f"plan of {key} approved; it inherits "
                              + "; ".join(f"{p['item']} ({p.get('goal_tests', 'unranked')})"
                                          for p in lineage["predecessors"][:3]))  # fmt: skip
            log(obj.brief(key))
        finally:
            obj.close()
    return outcome


def successor_inputs(root: Path, goal, base: str, cfg=None) -> dict:
    """D118: a goal that ``continues`` a blocked objective plans with that objective's work.
    Its first plan gets the predecessors of the continued objective ranked by the new goal's
    tests (D113/D117), their best work as the D109 oracle, the continued objective's brief
    (decisions and blocked items) and the item keys in use; the adopted items inherit that
    work (D97). Without ``continues``: nothing (an ordinary first plan)."""
    empty = {"brief": "", "reserved": (), "oracle": None, "predecessors": (), "inherited": "",
             "specifications": (), "files": {}}
    if not goal.continues:
        return empty
    obj = objectives(root)
    try:
        prior = obj.objective(goal.continues)
        if prior["state"] == "done":
            raise ValueError(f"objective {goal.continues} is done; there is nothing to continue")
        preds = predecessors(root, obj, goal.continues)
        reserved = [r["key"] for r in obj.db.execute("SELECT key FROM items")]
        # D135: the continued objective's operator specifications and the goal's own
        specifications = obj.specifications(goal.continues) + (
            obj.specifications(goal.key) if obj.objective(goal.key, missing_ok=True) else [])
        brief = (f"THIS OBJECTIVE CONTINUES {goal.continues}, which ended blocked. The work of "
                 "its blocked items is inherited by the items whose scope it touches (the "
                 "best-ranked work first); plan what remains, not what that work already "
                 f"does.\n{obj.brief(goal.continues)}")  # fmt: skip
    finally:
        obj.close()
    ranked = rank_predecessors(root, preds, base, goal, cfg)
    return {"brief": brief, "reserved": reserved, "predecessors": ranked,
            "oracle": inherited_oracle(root, ranked, base, goal),
            "inherited": inherited_view(root, ranked, base, goal, cfg),
            "specifications": specifications,
            "files": _pred_files(root, ranked[0], base) if ranked else {}}  # fmt: skip


def inherited_view(root: Path, preds: list, head: str, goal, cfg=None, limit=12000) -> str:
    """D119: the best-ranked predecessor's work as the planner and plan review see it: where
    it comes from, its score, the visible operator tests it fails and its diff on ``head``
    (bounded). Empty without predecessors or work."""
    import difflib

    if not preds:
        return ""
    best = preds[0]
    files = _pred_files(root, best, head)
    if not files:
        return ""
    lines = [f"From item {best['item']} ({best.get('goal_tests') or 'not ranked'}); it was "
             f"blocked: {' '.join(str(best.get('reason', '')).split())[:500]}"]  # fmt: skip
    if goal.visible.strip():
        try:
            report = service(root, cfg).run(head, files, [], {"test_goal.py": goal.visible})
        except (RuntimeError, OSError, ValueError):
            report = None
        if report is not None and report.reported:
            failing = sorted(t.split("::")[-1] for t, o in report.outcomes.items()
                             if o != "pass")  # fmt: skip
            lines.append(f"Visible operator tests it passes: {report.counts['pass']} of "
                         f"{len(report.outcomes)}"
                         + (f"; it fails: {', '.join(failing)}" if failing else ""))
    repo = root / "repo.git"
    diff = []
    for path in sorted(files):
        try:
            old = git(repo, "show", f"{head}:{path}") + "\n"
        except RuntimeError:
            old = ""
        diff += difflib.unified_diff(old.splitlines(True), (files[path] or "").splitlines(True),
                                     f"a/{path}", f"b/{path}")  # fmt: skip
    text = "".join(diff)
    if len(text) > limit:
        text = text[:limit] + "\n...[diff truncated]..."
    lines.append(text)
    return "\n".join(lines)


MAX_REPLANS = 1


def replan_needed(obj, key):
    """True when a planned objective cannot progress: nothing proposed or submitted, some
    item blocked, and the operator's acceptance tests exist. D152: also when every item is
    settled (integrated or abandoned) and the latest verification failed (the objective was
    returned to active by ``verify_finished``). D274: also when integrated work was found
    contradicting a strategic decision of the objective's dispute (``held_by_decision``)."""
    if obj.acceptance(key) is None or obj.objective(key)["state"] != "active":
        return False
    states = [i["state"] for i in obj.items(key)]
    if any(s in ("proposed", "submitted") for s in states):
        return False
    if "blocked" in states:
        return True
    last = obj.verification(key)
    return bool(states) and ((last is not None and not last["verified"])
                             or obj.held_by_decision(key))


def verification_reasons(report: dict) -> list[str]:
    """D152: why a verification failed, in words a planner may see: no test names (a failing
    goal test may be a holdout test; D140 names the visible ones) and no probe finding's test
    id; contracts, diagnostics, cycles and the probed lines as they are."""
    import re

    reasons = []
    if not report.get("tests_passed", True):
        reasons.append("the goal's acceptance tests or the repository tests fail on main")
    reasons += [f"contract: {c}" for c in report.get("contracts") or ()]
    reasons += [f"diagnostic: {d}" for d in report.get("diagnostics") or ()]
    reasons += [f"new import cycle: {c}" for c in report.get("new_cycles") or ()]
    for finding in report.get("unreviewed_probe_findings") or ():
        head = re.split(r", test \S+", str(finding).split("\n", 1)[0], maxsplit=1)[0]
        reasons.append("unaccepted failure-path finding: " + head[:300])
    if not report.get("all_integrated", True):
        reasons.append("not every item is integrated")
    return reasons


def pending_verification(obj, head: str) -> list[str]:
    """Done objectives with acceptance tests that need a verification at ``head``: never
    verified, or changed since (an item settled after its last verification, at a new main;
    an objective finished long ago is not re-judged against later objectives' work), or
    (D256) resumed from parking after its last verification."""
    done = [r["key"] for r in obj.db.execute(
        "SELECT o.key FROM objectives o JOIN acceptance a ON a.objective=o.key "
        "WHERE o.state='done'")]  # fmt: skip
    pending = []
    for k in done:
        last = obj.verification(k)
        if last is None:
            pending.append(k)
            continue
        changed = obj.db.execute("SELECT max(updated) AS t FROM items WHERE objective=?",
                                 (k,)).fetchone()["t"] or 0  # fmt: skip
        resumed = obj.db.execute("SELECT max(resumed) AS t FROM parkings WHERE objective=?",
                                 (k,)).fetchone()["t"] or 0  # fmt: skip
        if (last["commit_id"] != head and changed > last["created"]) or resumed > last["created"]:
            pending.append(k)
    return pending


def verify_finished(root: Path) -> dict:
    """Verify every planned objective that is done and not yet verified at the current main
    (deterministic, no model). D152 (2026-11-16): a failed verification left the objective
    ``done`` and nothing acted on it; it now returns to ``active`` with the reasons recorded,
    so that ``replan_needed`` plans the rest (bounded by MAX_REPLANS and the grants).
    Returns {objective: verified}."""
    head = git(root / "repo.git", "rev-parse", "refs/heads/main")
    obj = objectives(root)
    try:
        pending = pending_verification(obj, head)
    finally:
        obj.close()
    out = {}
    for key in pending:
        report = verify(root, key)
        out[key] = bool(report["verified"])
        if out[key]:
            continue
        obj = objectives(root)
        try:
            obj.db.execute("UPDATE objectives SET state='active', updated=? WHERE key=?",
                           (time.time(), key))  # fmt: skip
            obj.decide(key, f"verification at {head[:12]} failed; the objective is active "
                       "again (D152)", "; ".join(verification_reasons(report))[:2000]
                       or "see the verification record")  # fmt: skip
        finally:
            obj.close()
    return out


GRANT_PREFIX = "operator grants one more replan"
MAX_REPLAN_GRANTS = 2


def replan_grants(obj, key) -> int:
    return obj.db.execute("SELECT count(*) AS n FROM decisions WHERE objective=? AND text LIKE ?",
                          (key, GRANT_PREFIX + "%")).fetchone()["n"]  # fmt: skip


def holdout_count_problem(root: Path, text: str) -> str:
    """D145: an operator reason (a grant, a reopen) is recorded as an objective decision and
    reaches planners' briefs; it must not cite a count over an objective's whole operator
    suite when part of it is hidden (2026-11-16: "main 21/30 operator tests" in a grant
    reason). "" when the text is clean."""
    import re

    from ..context_pack import visible_checks

    if not (root / "objectives.db").exists():
        return ""
    obj = objectives(root)
    try:
        rows = obj.db.execute("SELECT checks FROM acceptance").fetchall()
    finally:
        obj.close()
    for row in rows:
        checks = row["checks"] or ""
        total = len(re.findall(r"^def test\w*\(", checks, re.M))
        visible = len(re.findall(r"^def test\w*\(", visible_checks(checks), re.M))
        if total > visible and re.search(
                rf"\b\d+\s*(?:/|of|out of)\s*{total}\b", str(text)):  # fmt: skip
            return (f"the reason cites a count out of {total} operator tests, which includes "
                    f"hidden ones; cite only the {visible} visible tests (D145)")
    return ""


def grant_replan(root: Path, key, reason):
    """D103: an operator grants one more (bounded) replan of an objective whose replans
    were lost to platform defects, recorded as a decision with the reason. Nothing else
    changes: earlier replans, items and counters stay."""
    if len(str(reason).strip()) < 40:
        raise ValueError("a grant needs a reason (at least a sentence)")
    problem = holdout_count_problem(root, reason)
    if problem:
        raise ValueError(problem)
    obj = objectives(root)
    try:
        if replan_grants(obj, key) >= MAX_REPLAN_GRANTS:
            raise PermissionError(f"objective {key} already has {MAX_REPLAN_GRANTS} grants")
        if obj.objective(key)["state"] == "parked":
            raise PermissionError(f"objective {key} is parked: use driver resume (D163)")
        if obj.objective(key)["state"] != "active":
            raise PermissionError(f"objective {key} is not active")
        obj.decide(key, f"{GRANT_PREFIX} (grant {replan_grants(obj, key) + 1})",
                   str(reason)[:2000])  # fmt: skip
        return {"objective": key, "grants": replan_grants(obj, key)}
    finally:
        obj.close()


def _inputs(head, brief, reserved, previous) -> dict:
    import hashlib

    digest = hashlib.sha256(json.dumps([brief, previous], sort_keys=True).encode()).hexdigest()
    return {"head": head, "reserved": sorted(reserved), "brief_sha256": digest}


def stale_replan(folder: Path, head, brief, reserved, previous) -> str:
    """D108: record what a replan starts from (``inputs.json``). An interrupted replan
    (no outcome) whose recorded inputs differ from the current ones is moved aside and the
    reason returned; it would otherwise resume a planner session briefed on an outdated
    state (2026-11-13: manual intervention 2). Returns "" when nothing was set aside."""
    inputs = _inputs(head, brief, reserved, previous)
    path = folder / "inputs.json"
    reason = ""
    if folder.exists() and not (folder / "outcome.json").exists() and path.exists():
        try:
            recorded = json.loads(path.read_text())
        except ValueError:
            recorded = None
        if recorded != inputs:
            changed = [k for k in inputs if (recorded or {}).get(k) != inputs[k]]
            aside = folder.with_name(f"stale-{folder.name}-{time.strftime('%Y%m%dT%H%M%S')}")
            folder.rename(aside)
            reason = (f"the interrupted {folder.name} was briefed on an outdated state "
                      f"({', '.join(changed) or 'unreadable inputs'} changed); moved to "
                      f"{aside.name}")  # fmt: skip
    if not path.exists():
        atomic_json(path, inputs)
    return reason


def objective_dispute_decisions(root: Path, key, log=print, store=None) -> list:
    """D271: the decided disputes of objective ``key`` of this run root, for its replan and the
    replan's review (strategy.messages.dispute_decisions). A store that cannot be read gives
    none, logged: the replan still runs, as before D271."""
    from ..strategy import messages
    from ..strategy.store import StrategyStore

    own = store is None
    try:
        store = store or StrategyStore()
        try:
            found = messages.dispute_decisions(store, Path(root).name, key)
        finally:
            if own:
                store.close()
    except Exception as exc:  # noqa: BLE001 - advisory context; the replan proceeds
        log(f"D271: dispute decisions of {key} not read: {exc}")
        return []
    if found:
        log(f"D271: {len(found)} dispute decision(s) of {key} reach the replan")
    return found


# D274 (A63, second half; live 11-26, E6b): zcheck integrated the population divisor at 16:00
# while its dispute (81 -> 83) waited for Flash; Flash decided Bessel for both items at 17:08 and
# nothing compared the decision with the work already integrated. Holding integration until
# Flash decides was measured (11-27: median 67 min, max 302 min over 18 escalations; the daily
# window cap binds) and rejected. Instead: once Flash has decided, each integrated item of the
# dispute (and of disputes that joined it, D272) is compared with the decision by a fresh 27B,
# once; work that does not follow it holds the objective open (Objectives.held_by_decision) for
# a replan that gets the decision as binding (D271) and the item to correct. When the operator's
# tests see the conflict, D269 + D271 already correct it; this adds the case they cannot see.
COMPLIANCE_SINCE = 1795798800.0  # 2026-11-27 12:00 EST: earlier decisions are history (A64)
COMPLIANCE_TRIES = 2  # a check that cannot run is recorded and retried once, then left
COMPLIANCE_MIN_SECONDS = 900  # dispatch time a check needs (a few one-call checks)
COMPLIANCE_MARK = "decision compliance:"
COMPLIANCE_SYSTEM = """You check one integrated code change against a binding decision of the
strategic level about a dispute raised while the change was being implemented. Judge only
whether the code now on main (the files the change touched, shown as they are now) follows the
DECISION; style, tests and other requirements are not your concern. Answer with one JSON object
and nothing else:
{"follows": true or false, "reason": "<one or two sentences>", "evidence": "<the line(s) of the
code on main that show it>", "correction": "<if it does not follow: what must change, in one
sentence; else empty>"}"""


def _compliance_tag(item_key, flash_id) -> str:
    return f"(item {item_key}, message {flash_id})"


def compliance_pending(root: Path, obj, store, since=None) -> list[dict]:
    """D274: the (decision, integrated item) pairs of this run root not checked yet: one per
    item of a Flash-decided escalated dispute (messages.decided_escalations) that is
    integrated with a candidate commit, has no recorded result for that decision, and has had
    fewer than COMPLIANCE_TRIES checks that could not run."""
    from ..strategy import messages

    out = []
    since = COMPLIANCE_SINCE if since is None else since
    for esc in messages.decided_escalations(store, Path(root).name, since):
        if obj.objective(esc["objective"], missing_ok=True) is None:
            continue
        for task in esc["items"]:
            item = obj.db.execute("SELECT * FROM items WHERE objective=? AND (task_key=? OR "
                                  "key=?) ORDER BY key=? DESC LIMIT 1",
                                  (esc["objective"], task, task, task)).fetchone()  # fmt: skip
            if item is None or item["state"] != "integrated":
                continue
            commit = (json.loads(item["result"] or "{}") or {}).get("candidate")
            if not commit:
                continue
            tag = _compliance_tag(item["key"], esc["flash"])
            rows = [r["text"] for r in obj.db.execute(
                "SELECT text FROM decisions WHERE objective=? AND instr(text, ?) > 0",
                (esc["objective"], tag))]  # fmt: skip
            failed = [t for t in rows if "could not be checked" in t]
            if len(rows) > len(failed) or len(failed) >= COMPLIANCE_TRIES:
                continue
            out.append({**esc, "item": item["key"], "commit": commit, "tag": tag,
                        "changed": (json.loads(item["result"] or "{}") or {}).get("changed")
                        or []})  # fmt: skip
    return out


def compliance_due(root: Path) -> bool:
    """D274: a compliance check is pending for this run root (an idle driver runs a pass
    for it). Unreadable stores give False: before D274 nothing was checked either."""
    from ..strategy.store import StrategyStore

    try:
        store = StrategyStore()
        try:
            obj = objectives(root)
            try:
                return bool(compliance_pending(root, obj, store))
            finally:
                obj.close()
        finally:
            store.close()
    except Exception:  # noqa: BLE001 - advisory: no pass is started for it
        return False


def _compliance_prompt(repo: Path, head: str, check: dict, limit=9000) -> str:
    try:
        diff = git(repo, "show", "--format=%H %s", check["commit"])
    except RuntimeError as exc:
        diff = f"(the commit could not be shown: {exc})"
    if len(diff) > limit:
        diff = diff[:limit] + "\n...[diff truncated]..."
    files = []
    for path in list(check["changed"])[:4]:
        try:
            text = git(repo, "show", f"{head}:{path}")
        except RuntimeError:
            files.append(f"--- {path}: not on main now")
            continue
        if len(text) > limit // 2:
            text = text[:limit // 2] + "\n...[file truncated]..."
        files.append(f"--- {path} (main {head[:12]})\n{text}")
    return (f"DISPUTE (raised by the implementer of item {check['item']}):\n"
            f"{' '.join(str(check['claim']).split())[:2000]}\n\n"
            f"DECISION (Flash, message {check['flash']}; binding):\n{check['decision'][:4000]}"
            f"\n\nTHE INTEGRATED CHANGE OF ITEM {check['item']} ({check['commit'][:12]}):\n{diff}"
            "\n\nTHE FILES IT CHANGED, AS THEY ARE ON MAIN NOW:\n" + "\n\n".join(files))


def check_decision_compliance(root: Path, client=None, log=print, since=None) -> list[dict]:
    """D274: compare each pending (decision, integrated item) pair with one fresh 27B call and
    record the result as a decision of the objective. Work that does not follow the decision
    is recorded with ``Objectives.NOT_FOLLOWED`` (the objective is held open for its replan,
    ``held_by_decision``; a done objective is active again, as D152 does after a failed
    verification; a parked or abandoned one is only recorded). A check that cannot run (no
    pool, a failed call, no verdict) is recorded as such and holds nothing. Returns the
    results."""
    from ..strategy import messages
    from ..strategy.store import StrategyStore

    root = Path(root)
    store = StrategyStore()
    try:
        obj = objectives(root)
        try:
            pending = compliance_pending(root, obj, store, since)
        finally:
            obj.close()
    finally:
        store.close()
    if not pending:
        return []
    repo = root / "repo.git"
    head = git(repo, "rev-parse", "refs/heads/main")
    if client is None:
        from ..pool_host import endpoint, slot_context

        record = _pool()
        if record is not None:
            client = PoolClient(endpoint(record, "manager"), record["key"], temperature=0.2,
                                ctx_per_slot=slot_context(record, "manager"),
                                reasoning_budget=CRITIC_REASONING)  # fmt: skip
    results = []
    for check in pending:
        verdict, error = None, None
        try:
            if client is None:
                raise RuntimeError("pool host is not ready")
            answer = client.chat([{"role": "system", "content": COMPLIANCE_SYSTEM},
                                  {"role": "user", "content": _compliance_prompt(repo, head,
                                                                                 check)}],
                                 None, 3072, 900)  # fmt: skip
            verdict = messages._json_object(answer.get("content", "")) or {}
            if not isinstance(verdict.get("follows"), bool):
                raise ValueError("the answer has no true/false 'follows'")
        except Exception as exc:  # noqa: BLE001 - recorded; the work stays as it is
            error = f"{type(exc).__name__}: {exc}"[:500]
        obj = objectives(root)
        try:
            key, tag = check["objective"], check["tag"]
            if error is not None:
                obj.decide(key, f"{COMPLIANCE_MARK} item {check['item']} could not be checked "
                           f"against Flash's decision {tag}", error, item=check["item"])
                log(f"D274: compliance of {check['item']} with message {check['flash']} not "
                    f"checked: {error}")
                results.append({**check, "follows": None, "error": error})
                continue
            why = (f"{str(verdict.get('reason') or '')[:800]} EVIDENCE: "
                   f"{str(verdict.get('evidence') or '')[:600]}")
            if verdict["follows"]:
                obj.decide(key, f"{COMPLIANCE_MARK} item {check['item']} ({check['commit'][:12]})"
                           f" follows Flash's decision {tag}", why, item=check["item"])
            else:
                correction = str(verdict.get("correction") or "").strip()[:600]
                obj.decide(key, f"{obj.NOT_FOLLOWED} item {check['item']} "
                           f"({check['commit'][:12]}) does not follow Flash's binding decision "
                           f"{tag}; the replan must correct it"
                           + (f": {correction}" if correction else ""), why,
                           item=check["item"])  # fmt: skip
                state = obj.objective(key)["state"]
                if state == "done":
                    obj.db.execute("UPDATE objectives SET state='active', updated=? WHERE key=?",
                                   (time.time(), key))  # fmt: skip
                log(f"D274: item {check['item']} does not follow Flash's decision (message "
                    f"{check['flash']}); objective {key} ({state}) "
                    + ("held open for its replan" if state in ("done", "active")
                       else "recorded only"))
            results.append({**check, "follows": verdict["follows"], "verdict": verdict})
        finally:
            obj.close()
    return results


def replan(root: Path, key, log=print):
    """Plan the remaining work of a stalled objective (D78): the planner sees the objective's
    brief (what integrated, what blocked and why) and the contracts integrated items
    provide; the new items get new keys; the blocked items are abandoned with the reason.
    Bounded by MAX_REPLANS per objective; resumable like ``plan_objective``."""
    from ..pool_host import endpoint, slot_context
    from .planner import adopt_plan, plan_goal
    from .workspace import Workspace

    cfg = config(root)
    layout = layout_of(cfg)
    goal = load_goal(root, key)
    repo = root / "repo.git"
    obj = objectives(root)
    try:
        done = sorted((root / "plans" / key).glob("replan-*"))
        finished = [d for d in done if (d / "outcome.json").exists()]
        outcomes = [json.loads((d / "outcome.json").read_text()) for d in finished]
        # D102: a replan counts once it produced a plan that was reviewed; one that ended
        # without a reviewable plan (context or step limits) is retried once, from its draft.
        # D108: "reviewed" means its final plan got a verdict; a final plan that was submitted
        # but never judged (the review session ended without a verdict) does not count either
        files_now = load_tree(repo, git(repo, "rev-parse", "refs/heads/main"), layout)
        invalid = {id(o): invalid_approval(o, files_now) for o in outcomes}
        # D112: an approved plan that fails the platform's own validation (a gap since fixed)
        # was approved by a platform defect: like an unjudged plan, it does not count
        reviewed = [o for o in outcomes if judged(o) and not invalid[id(o)]]
        unplanned = [o for o in outcomes if o not in reviewed]
        granted = replan_grants(obj, key)
        if len(reviewed) >= MAX_REPLANS + granted or len(unplanned) > MAX_REPLANS + granted:
            return {"replanned": False, "limit": True,
                    "reason": f"replan limit {MAX_REPLANS + granted} reached"}  # fmt: skip
        previous = (unplanned[-1].get("draft") or None) if (
            unplanned and outcomes[-1] is unplanned[-1]) else None
        previous, findings = resume_reviewed_draft(outcomes, previous)
        if outcomes and invalid[id(outcomes[-1])]:
            # resume the approved-but-invalid plan with its validation problems to address
            previous = outcomes[-1].get("items") or previous
            findings = tuple(f"REQUIRED (plan, found by validation) {p}"
                             for p in invalid[id(outcomes[-1])])
        n = len(finished) + 1
        head = git(repo, "rev-parse", "refs/heads/main")
        items = obj.items(key)
        existing = {i["key"]: (json.loads(i["spec"]).get("record") or {}).get("contract", [])
                    for i in items if i["state"] == "integrated"}  # fmt: skip
        reserved = [i["key"] for i in items]
        brief = obj.brief(key)
        progress = operator_progress(root, head, goal, cfg)  # D140
        if progress:
            brief = brief + "\n" + progress
        ranked = rank_predecessors(root, predecessors(root, obj, key), head, goal, cfg)
        oracle = inherited_oracle(root, ranked, head, goal)
        inherited = inherited_view(root, ranked, head, goal, cfg)
        specifications = obj.specifications(key)  # D135
        decisions = objective_dispute_decisions(root, key, log)  # D271
        folder = root / "plans" / key / f"replan-{n}"
        stale = stale_replan(folder, head, brief, reserved, previous)
        if stale:  # D108: an interrupted replan with outdated inputs is set aside, recorded
            obj.decide(key, f"replan {n} restarted from the current state", stale)
    finally:
        obj.close()
    record = _pool()
    if record is None:
        raise RuntimeError("pool host is not ready")

    def client(budget):
        return PoolClient(endpoint(record, "manager"), record["key"], temperature=0.2,
                          ctx_per_slot=slot_context(record, "manager"),
                          reasoning_budget=budget)  # fmt: skip

    def workspace():
        cache = GraphCache(root / "codegraph.db")
        return Workspace.from_repo(repo, head, scope=(), layout=layout, cache=cache)

    outcome = plan_goal(goal, workspace, client(MANAGER_REASONING), client(CRITIC_REASONING),
                        root / "plans" / key / f"replan-{n}", service(root, cfg), commit=head,
                        existing=existing, brief=brief, reserved=reserved,
                        log_fn=log, previous=previous, oracle=oracle, feedback=findings,
                        item_history=recorded_history(root), inherited=inherited,
                        specifications=specifications, decisions=decisions,
                        inherited_files=_pred_files(root, ranked[0], head) if ranked else {}
                        )  # fmt: skip
    if outcome.get("deferred"):  # the run's deadline: resumed by the next run, not counted
        return {"replanned": False, "deferred": True, "reason": outcome["reason"]}
    outcome["label"] = f"replan {n}"
    if not outcome.get("approved"):
        return {"replanned": False, "reason": outcome.get("reason", "not approved")}
    obj = objectives(root)
    try:
        base = obj.acceptance(key)["base"]
        keys = adopt_plan(obj, goal, outcome, base, layout.source_roots, planned_at=head,
                          predecessors=ranked)  # fmt: skip
        for item in obj.items(key):
            if item["state"] == "blocked":
                obj.abandon(item["key"], f"replaced by replan {n}: {', '.join(keys)}")
        log(obj.brief(key))
    finally:
        obj.close()
    return {"replanned": True, "items": keys}


def operator_progress(root: Path, head: str, goal, cfg=None) -> str:
    """D140: where main stands on the operator's goal tests, for a replan's brief: how many
    of the visible tests pass and the failing ones by name ("" without visible tests or a
    run that does not report). D145: the holdout tests are not run for it, not even counted
    (their results guided the planner: "6 hidden test(s) fail")."""
    visible = goal.visible if getattr(goal, "acceptance", "").strip() else ""
    if not visible.strip():
        return ""
    try:
        report = service(root, cfg).run(head, None, [], {"test_goal.py": visible})
    except (RuntimeError, OSError, ValueError):
        return ""
    if not report.reported or not report.outcomes:
        return ""
    failing = sorted(t.split("::")[-1] for t, o in report.outcomes.items() if o != "pass")
    return (f"VISIBLE OPERATOR TESTS ON MAIN ({head[:12]}): {report.counts['pass']} of "
            f"{len(report.outcomes)} pass" + (f"; failing: {', '.join(failing)}"
                                              if failing else ""))


def invalid_approval(outcome: dict, files) -> list:
    """D112: validation problems of an approved plan's items under today's checks (an empty
    list for plans that were not approved or still validate)."""
    from .planner import test_dependency_problems

    if not outcome.get("approved") or not outcome.get("items"):
        return []
    items = {i["key"]: {**i, "depends_on": list(i.get("depends_on") or ()),
                        "holdout": i.get("holdout", "")} for i in outcome["items"]}
    return test_dependency_problems(items, files)


def judged(outcome: dict) -> bool:
    """True when a replan's final plan got a verdict (approved, or rejected by a review that
    submitted one), or when its planner failed after a judged round (the plan was judged and
    the revision is the planner's to make)."""
    if outcome.get("approved"):
        return True
    rounds = outcome.get("rounds") or []
    if not rounds:
        return False
    last = rounds[-1]
    if last.get("plan_status") == "submitted":
        return last.get("review_status") == "submitted"
    # the planner ended without a plan: judged if an earlier round of this replan was
    return any(r.get("review_status") == "submitted" for r in rounds[:-1])


def resume_reviewed_draft(outcomes: list, previous):
    """D108: when the last replan's plan was reviewed and rejected and its revision was then
    lost to a session limit, the next replan starts from that reviewed plan with the review's
    findings, instead of planning everything again (2026-11-14: replan 3's round 2 timed out
    after a review that asked for one missing failure-path rule). Returns (previous,
    findings)."""
    from .planner import _finding_text

    if previous is not None or not outcomes or outcomes[-1].get("approved"):
        return previous, ()
    last = outcomes[-1]
    rounds = last.get("rounds") or []
    if rounds and rounds[-1].get("plan_status") == "submitted" and (
            rounds[-1].get("review_status") != "submitted") and last.get("items"):
        # its final plan was never judged: review that plan (D103 sends a restored plan that
        # validates to the plan review without another planning session)
        return last["items"], ()
    rejected = [r for r in rounds if r.get("review_status") == "submitted"
                and r.get("approved") is False and r.get("findings")]  # fmt: skip
    if not rounds or rounds[-1].get("plan_status") == "submitted" or not rejected or (
            not last.get("items")):  # fmt: skip
        return previous, ()
    return last["items"], tuple(_finding_text(f) for f in rejected[-1]["findings"])


def recorded_history(root: Path) -> list:
    """D109: outcomes of planned items in this run root and its sibling run roots."""
    from .history import collect

    return collect(sorted(p.parent for p in Path(root).parent.glob("*/objectives.db")))


def _pred_files(root: Path, pred: dict, head: str) -> dict:
    """A predecessor's work as an overlay on ``head``: its files main has not changed since
    its base."""
    repo = root / "repo.git"
    base = pred.get("base")
    if not base:
        return {}
    moved = set(git(repo, "diff", "--name-only", base, head).splitlines()) if (
        base != head) else set()
    files = {}
    if pred.get("candidate"):
        for path in pred.get("paths", ()):
            if path in moved:
                continue
            try:
                files[path] = git(repo, "show", f"{pred['candidate']}:{path}") + "\n"
            except RuntimeError:
                files[path] = None
    elif pred.get("draft"):
        try:
            data = json.loads((root / "inference" / pred["draft"]).read_text())
        except (OSError, ValueError):
            return {}
        files = {p: t for p, t in data["files"].items() if p not in moved}
    return files


def rank_predecessors(root: Path, preds: list, head: str, goal, cfg=None) -> list:
    """D113: predecessors ordered by how many of the operator's goal tests their work passes,
    best first; each entry records its score (``goal_tests``). D97 applies the first
    predecessor's version of a file, so the best work of the lineage is the one inherited.

    D145 (2026-11-16): the *visible* operator tests only. The holdout tests are evaluation
    evidence (D136's gate, ``driver verify``); selecting the work a replan inherits by them,
    and printing that score into the planner's brief ("30/30 operator tests" appeared in the
    replan 2 summary), made them a selection signal for the same work they later judge. On
    the TinyDB lineage the visible ranking chooses the same work (7 of 7 vs 2 of 7)."""
    visible = goal.visible if getattr(goal, "acceptance", "").strip() else ""
    if len(preds) < 2 or not visible.strip():
        return preds
    tests = service(root, cfg)
    scored = []
    for pred in preds:
        files = _pred_files(root, pred, head)
        if not files:
            scored.append((-1, pred))
            continue
        report = tests.run(head, files, [], {"test_goal.py": visible})
        passed = report.counts["pass"] if report.reported else -1
        scored.append((passed, {**pred, "goal_tests": f"{max(passed, 0)} of "
                                f"{len(report.outcomes)} visible operator tests pass"}))
    scored.sort(key=lambda x: -x[0])  # stable: equal scores keep their order
    best = scored[0][0]
    tied = [p for s, p in scored if s == best]
    if best >= 0 and len(tied) > 1 and any(p.get("review_rejected") for p in tied):
        # D117: equal goal tests do not make equal work (2026-11-15: the reviewed candidate
        # 1ad5243 and the atomic-transactions draft each passed 11 of 11; the candidate, listed
        # first, had been rejected by an independent review for a reproduced defect, and it
        # also reused document ids and served stale query results after a commit; the draft
        # had none of these). Among the tied best, work a review rejected comes after work no
        # review rejected. Fault-probe defect counts were measured as a tie-break and rejected:
        # they ranked the same pair the wrong way (2 vs 3; one of the draft's was a call-site
        # over-approximation, one a duplicate root).
        tied.sort(key=lambda p: bool(p.get("review_rejected")))  # stable
        return [{**p, "goal_tests": p["goal_tests"] + "; rejected by an independent review"}
                if p.get("review_rejected") else p for p in tied] + [
                    p for s, p in scored if s != best]  # fmt: skip
    return [p for _, p in scored]


def inherited_oracle(root: Path, preds: list, head: str, goal) -> dict | None:
    """D109: the blocked items' work as one overlay on ``head`` (files main has not changed
    since their base), with the operator's goal tests, for ``premises.oracle_premises``.
    D113: with ranked predecessors, the best one alone (overlays of different lineages do not
    combine into one implementation)."""
    if preds and preds[0].get("goal_tests"):
        preds = preds[:1]
    files = {}
    repo = root / "repo.git"
    for pred in preds:
        base = pred.get("base")
        if not base:
            continue
        moved = set(git(repo, "diff", "--name-only", base, head).splitlines()) if (
            base != head) else set()
        if pred.get("candidate"):
            for path in pred.get("paths", ()):
                if path in moved:
                    continue
                try:
                    files[path] = git(repo, "show", f"{pred['candidate']}:{path}") + "\n"
                except RuntimeError:
                    files[path] = None  # deleted by the candidate
        elif pred.get("draft"):
            try:
                data = json.loads((root / "inference" / pred["draft"]).read_text())
            except (OSError, ValueError):
                continue
            files.update({p: t for p, t in data["files"].items() if p not in moved})
    visible = goal.visible if getattr(goal, "acceptance", "").strip() else ""
    if not files or not visible.strip():
        return None
    # D145: the visible operator tests decide whether the work is an oracle (not the holdout)
    return {"files": files, "checks": visible}


def predecessors(root: Path, obj, key) -> list[dict]:
    """D97: what each blocked item of an objective left behind, for the items of its replan:
    its last candidate commit (durable in the run's repository) or else its saved draft, the
    base it was made on, the paths it changed and why it was blocked."""
    from ..storage import Store

    store = Store(root / "runtime" / "state.db")
    out = []
    try:
        # D113: an item a replan replaced (abandoned) left work too; it may be the best work
        # of the lineage (2026-11-14: the draft passing all 11 operator tests was lost after
        # two replans because only currently blocked items were inherited)
        for item in obj.items(key, ("blocked", "abandoned")):
            if item["state"] == "abandoned" and not str(
                    json.loads(item["result"] or "{}").get("reason", "")).startswith(
                    "replaced by replan"):  # fmt: skip
                continue
            try:
                row = store.task(item["task_key"] or item["key"])
            except KeyError:
                continue
            feedback = json.loads(row["feedback"] or "[]")
            # every finding of the last rejection (a review rejects with several), not only
            # its last entry (found live 2026-11-14: the reason kept a probe note and lost the
            # reviewer's reproduction)
            last = store.db.execute("SELECT data FROM events WHERE task_id=? AND kind='rejected' "
                                    "ORDER BY seq DESC LIMIT 1", (row["id"],)).fetchone()
            reasons = (json.loads(last["data"]).get("feedback") if last else None) or feedback[-1:]
            entry = {"item": item["key"], "task": row["key"],
                     "reason": "\n".join(str(r)[:1200] for r in reasons)[:3000]}  # fmt: skip
            if row["candidate_commit"] and row["base_commit"]:
                paths = [p for p in git(root / "repo.git", "diff", "--name-only",
                                        row["base_commit"], row["candidate_commit"]
                                        ).splitlines() if p]  # fmt: skip
                entry.update(candidate=row["candidate_commit"], base=row["base_commit"],
                             paths=paths)  # fmt: skip
                # D117: was this candidate itself rejected by an independent review?
                entry["review_rejected"] = review_rejected(store, row)
            else:
                draft, data = best_draft(root / "inference", row["id"])
                if draft is None:
                    continue
                entry.update(draft=draft.name, base=data.get("base"), paths=sorted(data["files"]))
                if draft.name.startswith("best-"):
                    entry["draft_note"] = (
                        f"the task's best draft ({data['score']['passed']} of "
                        f"{data['score']['of']} of its tests), not its latest")  # fmt: skip
            out.append(entry)
    finally:
        store.close()
    return out


def review_rejected(store, row) -> bool:
    """D117: True when the last review of a task judged its current candidate commit and did
    not approve it."""
    sub = store.db.execute("SELECT seq, data FROM events WHERE task_id=? AND kind='submitted' "
                           "ORDER BY seq DESC LIMIT 1", (row["id"],)).fetchone()  # fmt: skip
    rev = store.db.execute("SELECT seq, data FROM events WHERE task_id=? AND kind='reviewed' "
                           "ORDER BY seq DESC LIMIT 1", (row["id"],)).fetchone()  # fmt: skip
    if sub is None or rev is None or rev["seq"] < sub["seq"]:
        return False
    try:
        submitted, reviewed = json.loads(sub["data"]), json.loads(rev["data"])
    except ValueError:
        return False
    return (submitted.get("candidate") == row["candidate_commit"]
            and reviewed.get("approved") is False)


def best_draft(folder: Path, task_id: str):
    """D117 (D115 across replans): the draft a replan inherits from a blocked task: its best
    draft when that scored more of the task's tests than the latest on the same base (the
    latest of ``transaction-core-r1`` no longer ran at all while an earlier one passed 12 of
    14), else the latest. Returns (path, data) or (None, None)."""

    def load(path):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("files") else None

    latest_path = folder / f"draft-{task_id}.json"
    best_path = folder / f"best-draft-{task_id}.json"
    latest, best = load(latest_path), load(best_path)
    latest_score = ((latest or {}).get("score") or {}).get("passed")
    if best is not None and (latest is None or (
            best.get("base") == latest.get("base") and latest_score is not None
            and (best.get("score") or {}).get("passed", -1) > latest_score)):  # fmt: skip
        return best_path, best
    return (latest_path, latest) if latest is not None else (None, None)


def binding_in_scope(root: Path, objective) -> list:
    """The active binding decisions of an objective (root-wide ones included)."""
    from .binding import Decisions

    if not (root / "decisions.db").exists():
        return []
    reg = Decisions.of(root)
    try:
        return reg.active(objective)
    finally:
        reg.close()


def verify(root: Path, key):
    from .planner import verify_objective

    cfg = config(root)
    obj = objectives(root)
    try:
        return verify_objective(obj, key, service(root, cfg), root / "repo.git",
                                graph_of(root, cfg), layout_of(cfg).source_roots,
                                lambda c: load_tree(root / "repo.git", c, layout_of(cfg)),
                                sessions=root / "inference",
                                waivers=cfg.get("failure_waivers", ()),
                                decisions=binding_in_scope(root, key))  # fmt: skip
    finally:
        obj.close()


def _session_progress(folder: Path, now: float) -> str:
    """Tool calls so far and the age of the last event of a model session folder."""
    events = folder / "events.jsonl"
    if not events.exists():
        return "not started"
    calls = 0
    try:
        with events.open() as fh:
            for line in fh:
                calls += '"type": "tool"' in line
        age = now - events.stat().st_mtime
    except OSError:
        return "unreadable"
    return f"{calls} tool calls, last activity {round(age)} s ago"


def activity(root: Path, now: float | None = None) -> list[str]:
    """What is running now (2026-11-16: ``status`` showed objectives and tasks but not that
    a replan had been planning for 40 minutes, nor whether a supervisor was alive): the
    supervision (its driver process, its code, when it ends by itself) and plans or replans
    in progress (stage, tool calls, last activity). Read-only; [] when nothing is known."""
    import os

    from .supervise import records

    now = time.time() if now is None else now
    lines = []
    starts = [r for r in records(root) if r.get("event") == "start"]
    if starts:
        last = starts[-1]
        try:
            os.kill(int(last.get("pid", 0)), 0)
            alive = int(last.get("pid", 0)) > 0
        except (OSError, ValueError):
            alive = False
        ends = last.get("time", 0) + last.get("seconds", 0)
        args = next((r.get("run_args") or [] for r in reversed(records(root))
                     if r.get("event") == "supervise"), [])  # fmt: skip
        finish = FINISH_SECONDS
        if "--finish-seconds" in args[:-1]:
            finish = int(args[args.index("--finish-seconds") + 1])
        # D162: the pool's own end bounds the window too (live 2026-11-18: the first pool of the
        # session ended at 19:00 while the line said "stops dispatching at about 22:19")
        dispatch, finishing = time_window(ends - now, finish, _pool(), now)
        when = time.strftime("%H:%M", time.localtime(now + dispatch))
        latest = time.strftime("%H:%M", time.localtime(now + dispatch + finishing))
        code = Path(str(last.get("code", "?"))).name
        lines.append(f"supervision: driver pid {last.get('pid')} "
                     + ("running" if alive else "not running")
                     + f" (start {last.get('attempt')}, code {code}"
                     + (f", stops dispatching at about {when}, work in flight may finish until "
                        f"{latest} (D162))" if alive else ")"))  # fmt: skip
    plans = root / "plans"
    # a folder set aside (D108 ``stopped-...``) is history, not work in progress
    folders = [f for f in plans.glob("*") if f.is_dir()
               and not f.name.startswith("stopped-")] if plans.exists() else []
    folders += [f for d in folders for f in d.glob("replan-*") if f.is_dir()]
    for folder in sorted(folders):
        rounds = [r for r in folder.glob("round-*") if r.is_dir()]
        if (folder / "outcome.json").exists() or not rounds:
            continue
        latest = max(rounds, key=lambda r: r.stat().st_mtime)
        if latest.name.endswith("-premises"):
            sessions = [d for d in latest.iterdir() if d.is_dir()]
            detail = f"{len(sessions)} premise adjudication(s)"
            if sessions:
                newest = max(sessions, key=lambda d: d.stat().st_mtime)
                detail += f"; latest: {_session_progress(newest, now)}"
        else:
            detail = _session_progress(latest, now)
        name = folder.name if folder.parent == plans else f"{folder.parent.name}/{folder.name}"
        lines.append(f"planning in progress: {name} {latest.name}: {detail}")
    return lines


def fleet(roots) -> str:
    """D157: one block per run root (the operator's view of several roots at once): the
    supervision, plans in progress, queued goals, open objectives (done and abandoned ones
    counted) and work in flight. Read-only. ``roots``: run roots; none given: every root
    under ``runs/`` with a live driver."""
    out = []
    for root in roots:
        lines = status(root).splitlines()
        keep, settled, skip = [lines[0]], 0, False
        for x in lines[1:]:
            if x.startswith("objective "):
                skip = "[done]" in x or "[abandoned]" in x
                settled += skip
                if not skip:
                    keep.append(x)
            elif x.startswith("  verification at"):
                if not skip:
                    keep.append(x)
            elif x.startswith(("supervision:", "planning in progress", "replan in progress",
                               "QUEUE ", "queued goals", "  in flight:")):  # fmt: skip
                keep.append(x)
        if settled:
            keep.append(f"({settled} objective(s) done or abandoned)")
        out.append("\n".join(keep))
    return "\n\n".join(out)


def goalgen_command(args):
    """D167: ``goalgen propose ROOT... [--n N]`` (Flash, operator-initiated; the pool must be
    stopped), ``goalgen evaluate RUN ROOT... [--only K,K]`` (27B review, isolated author,
    validation; needs the pool), ``goalgen admit RUN KEY ROOT`` (an operator queues a goal),
    ``goalgen stock RUN KEY ROOT [--provenance P]`` (D173: a validated goal into the reserve),
    ``goalgen reserve [ROOT...]`` (the reserve and admissions), ``goalgen replenish ROOT...
    [--low N]`` (one admission round, as a session with --supply-low does), ``goalgen auto
    ROOT... [--target ROOT]`` (D177: one automatic generation round on the pool's 27B)."""
    from . import goalgen

    if not args or args[0] not in ("propose", "evaluate", "admit", "stock", "reserve",
                                   "replenish", "auto"):
        raise SystemExit(f"usage: {goalgen_command.__doc__.split(':', 1)[1].strip()}")
    stage, rest, opts = args[0], [], {}
    it = iter(args[1:])
    for a in it:
        if a.startswith("--"):
            opts[a[2:]] = next(it)
        else:
            rest.append(a)
    main = Path.cwd()
    if stage == "propose":
        if _pool() is not None:
            raise RuntimeError("the pool is running: Flash needs the memory (stop the pool)")
        folder = goalgen.run_dir(main)
        chat = goalgen.flash_chat("operator")
        try:
            proposals = goalgen.stage_propose(folder, [Path(r).resolve() for r in rest], chat,
                                              int(opts.get("n", 3)))  # fmt: skip
        finally:
            chat.runtime.stop()
        return {"run": folder.name, "proposals": [
            {"key": p.get("key"), "root": p.get("root"), "screen": p["screen"]}
            for p in proposals]}
    if stage == "auto":  # D177: propose (27B), evaluate, reserve; no operator act per goal
        from ..library_catalog import Library
        from ..math_store import MathStore
        from ..pool_host import endpoint, slot_context
        from ..semantic import LIBRARY_DB, SemanticIndex
        from . import autogen, proposer

        record = _pool()
        if record is None:
            raise RuntimeError("pool host is not ready")

        def client(budget):
            return PoolClient(endpoint(record, "manager"), record["key"], temperature=0.2,
                              reasoning_budget=budget,
                              ctx_per_slot=slot_context(record, "manager"))

        critic = client(CRITIC_REASONING)

        def complete(messages):
            return critic.chat(messages, None, 4096, 900)["content"]

        index, store, library = SemanticIndex(), MathStore(), Library(LIBRARY_DB)
        embedder = None
        roots = [Path(r).resolve() for r in rest]
        if "run" not in opts and any(autogen.research_root(r) for r in roots
                                     if "target" not in opts or str(r) == str(
                                         Path(opts["target"]).resolve())):
            # D172: query embeddings on the CPU (a GPU embedder halves the pool's decoding)
            import os

            from ..semantic import EmbeddingServer, free_port

            try:
                embedder = EmbeddingServer(port=free_port(), parallel=1, ctx=2048,
                                           gpu_layers=0, log=main / "runs" / "goalgen" /
                                           f"embedder-{os.getpid()}.log").start()
            except Exception as exc:  # noqa: BLE001 - lexical search still works
                print(f"embedder unavailable ({type(exc).__name__}): lexical search")
                embedder = None

        def desk_factory(session):
            return proposer.ResearchDesk(index, embedder, store, library, session=session)

        if "run" in opts:  # a flagged proposal run (an operator's Flash window) first
            return autogen.evaluate_pending(main, roots, client(MANAGER_REASONING), complete,
                                            main / "runs" / "goalgen" / opts["run"])
        try:
            if opts.get("provenance") not in (None, "human", "claude", "flash-operator"):
                raise ValueError("--provenance lowers the class: human, claude or flash-operator")
            return autogen.round_(main, roots, client(MANAGER_REASONING), complete,
                                  desk_factory,
                                  Path(opts["target"]).resolve() if "target" in opts else None,
                                  provenance=opts.get("provenance"))
        finally:
            if embedder is not None:
                embedder.stop()
    if stage == "evaluate":
        from ..pool_host import endpoint, slot_context

        record = _pool()
        if record is None:
            raise RuntimeError("pool host is not ready")
        folder = main / "runs" / "goalgen" / rest[0]

        def client(budget):
            return PoolClient(endpoint(record, "manager"), record["key"], temperature=0.2,
                              reasoning_budget=budget,
                              ctx_per_slot=slot_context(record, "manager"))

        critic = client(CRITIC_REASONING)

        def complete(messages):
            return critic.chat(messages, None, 4096, 900)["content"]

        only = set(opts["only"].split(",")) if "only" in opts else None
        return goalgen.stage_evaluate(folder, [Path(r).resolve() for r in rest[1:]], complete,
                                      client(MANAGER_REASONING), only)  # fmt: skip
    if stage == "admit":
        folder = main / "runs" / "goalgen" / rest[0]
        return {"queued": str(goalgen.admit(folder, rest[1], Path(rest[2]).resolve()))}
    from . import supply

    if stage == "stock":
        folder = main / "runs" / "goalgen" / rest[0]
        goal = json.loads((folder / "admitted" / f"{rest[1]}.json").read_text())
        roots = sorted(p.parent for p in (main / "runs").glob("*/engineering.json"))
        return {"reserved": str(supply.stock(main, goal, Path(rest[2]).resolve(), roots,
                                             opts.get("provenance")))}  # fmt: skip
    if stage == "reserve":
        return supply.report(main, [Path(r).resolve() for r in rest])
    if stage == "replenish":
        return {"admitted": supply.replenish(main, [Path(r).resolve() for r in rest],
                                             low=int(opts.get("low", supply.LOW_WATERMARK)))}
    raise ValueError(f"unknown goalgen stage {stage!r}")


def summary_roots(runs: Path, since: float) -> list[Path]:
    """D165: run roots under ``runs`` with supervision or store activity since ``since``."""
    found = []
    for root in sorted(p for p in runs.iterdir() if (p / "engineering.json").exists()):
        marks = [root / "runtime" / "recovery.jsonl", root / "runtime" / "state.db-wal",
                 root / "runtime" / "state.db", root / "objectives.db"]
        if any(m.exists() and m.stat().st_mtime >= since for m in marks):
            found.append(root)
    return found


def fleet_roots(runs: Path) -> list[Path]:
    """Run roots under ``runs`` whose driver is alive."""
    import os

    from .supervise import records

    found = []
    for root in sorted(p for p in runs.iterdir() if (p / "engineering.json").exists()):
        starts = [r for r in records(root) if r.get("event") == "start"]
        if not starts:
            continue
        try:
            os.kill(int(starts[-1].get("pid", 0)), 0)
        except (OSError, ValueError):
            continue
        if int(starts[-1].get("pid", 0)) > 0:
            found.append(root)
    return found


def status(root: Path) -> str:
    """One screen for the operator: objectives and their items, plans, units in flight,
    task states, the last verification. Read-only."""
    from ..storage import Store

    lines = [f"RUN {root.name}"] + activity(root)
    plans = sorted((root / "plans").glob("*/outcome.json")) if (root / "plans").exists() else []
    for plan in plans:
        o = json.loads(plan.read_text())
        lines.append(f"plan {plan.parent.name}: approved={o.get('approved')} "
                     f"round={o.get('round')} items={len(o.get('items') or [])}"
                     + (f" ({o['reason']})" if o.get("reason") else ""))  # fmt: skip
    queued = queued_goals(root) if (root / "engineering.json").exists() else []
    if queued:  # D157
        lines.append(f"queued goals (planned when the run is idle): {', '.join(queued)}")
    if (root / "engineering.json").exists():  # D163
        from .parking import render_queue

        lines.append(render_queue(root).splitlines()[0])
    if (root / "objectives.db").exists():
        obj = objectives(root)
        try:
            for row in obj.db.execute("SELECT key, state FROM objectives ORDER BY created"):
                st = obj.status(row["key"])
                lines.append(f"objective {row['key']} [{row['state']}]: "
                             + ", ".join(f"{n} {k}" for k, n in sorted(st["counts"].items())))
                for item in st["items"]:
                    lines.append(f"  - {item['key']} [{item['state']}]"
                                 + (f" after {', '.join(item['deps'])}" if item["deps"] else ""))
                v = obj.verification(row["key"])
                if v:
                    lines.append(f"  verification at {v['commit_id'][:12]}: verified="
                                 f"{bool(v['verified'])}")  # fmt: skip
        finally:
            obj.close()
    db = root / "runtime" / "state.db"
    if db.exists():
        store = Store(db)
        try:
            counts = {}
            for t in store.tasks():
                counts[t["state"]] = counts.get(t["state"], 0) + 1
            lines.append("tasks: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
            now = time.time()
            running = ("SELECT t.id, t.key, a.kind, a.agent, a.started FROM assignments a "
                       "JOIN tasks t ON t.id=a.task_id WHERE a.ended IS NULL "
                       "AND a.agent!='scheduler'")  # fmt: skip
            for u in store.db.execute(running):
                # the model session of the unit (its newest folder), when there is one
                sessions = sorted((root / "inference").glob(f"{u['kind']}-{u['id'][:8]}-*"),
                                  key=lambda f: f.stat().st_mtime) if (
                    root / "inference").exists() else []  # fmt: skip
                sessions = [f for f in sessions if f.is_dir()]
                progress = (f"; session {sessions[-1].name}: "
                            f"{_session_progress(sessions[-1], now)}") if sessions else ""
                lines.append(f"  in flight: {u['key']} {u['kind']} by {u['agent']} for "
                             f"{round(now - u['started'])} s{progress}")  # fmt: skip
            for t in store.tasks():  # D93/D94: why a task is where it is
                if t["state"] in ("integrated",) and not t["interruptions"]:
                    continue
                b = store.budget(t)
                amended = store.db.execute("SELECT count(*) AS n FROM events WHERE task_id=? "
                                           "AND kind='checks_amended'", (t["id"],)).fetchone()["n"]
                lines.append(
                    f"  {t['key']} [{t['state']}]: attempts {b['charged_attempts']}/"
                    f"{b['max_attempts']} charged, interruptions "
                    f"{b['infrastructure_interruptions']}/{b['max_interruptions']} + "
                    f"{b['operator_stops']} operator stops"
                    + (f", reopened {b['reopens']}x" if b["reopens"] else "")
                    + (f", {amended} test amendment(s)" if amended else "")
                    + (f", EXHAUSTED ({b['exhausted']})" if b["exhausted"] else ""))  # fmt: skip
        finally:
            store.close()
    flaky_path = root / "tests" / "flaky.json"
    flaky = None
    if flaky_path.exists():
        try:
            flaky = json.loads(flaky_path.read_text())
        except (OSError, ValueError):
            flaky = None
    if isinstance(flaky, dict) and flaky:
        ordered = sorted(flaky.items(), key=lambda kv: (-kv[1].get("count", 0), kv[0]))
        lines.append(f"known flaky tests: {len(flaky)}")
        for test_id, entry in ordered[:5]:
            lines.append(f"  flaky: {test_id} (seen {entry.get('count', 0)} times)")
    return "\n".join(lines)


def architecture_map(root: Path, focus=()):
    from .architecture import ArchitectureMap

    cfg = config(root)
    head = git(root / "repo.git", "rev-parse", "refs/heads/main")
    files = load_tree(root / "repo.git", head, layout_of(cfg))
    return ArchitectureMap(graph_of(root, cfg)(head), files).render(focus, budget=20_000)


class RootBusy(RuntimeError):
    """Another driver process holds this run root."""


def hold_root(root: Path):
    """D108: an exclusive lock on the run root for this process's lifetime (returns the open
    lock file; closing it releases). A second driver on the same root would recover the
    first one's live leases as interrupted and duplicate its work."""
    import fcntl
    import os

    path = Path(root) / "runtime" / "driver.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.seek(0)
        holder = handle.read().strip() or "unknown"
        handle.close()
        raise RootBusy(f"run root {root} is held by driver pid {holder}") from None
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def run(root: Path, seconds=3600, worker_slots=4, decode_budget=6, tier="worker", drain=False,
        idle=False, finish=None):  # fmt: skip
    """Drive every active objective until nothing is in flight and nothing new is ready, or
    the time is used. Each pass dispatches the ready items, runs the scheduler, and syncs outcomes
    back, so items whose prerequisites integrated in one pass start in the next. D157: when a
    pass finds nothing to do, the oldest queued goal is planned and run; with ``idle`` the
    driver then waits for new goals or ready work until its time is used."""
    global _HEARTBEAT
    from .. import deadlines
    from .monitor import Heartbeat

    lock = hold_root(root)
    _HEARTBEAT = Heartbeat(root).start()  # D165
    finish = FINISH_SECONDS if finish is None else finish
    run_deadline = run_deadline_for(seconds, finish)
    # the hard safety deadline, and a supervisor that died (an orphaned driver must not run on
    # unsupervised): the driver stops itself with the platform's ordinary SIGTERM stop
    watchdog = deadlines.Watchdog(run_deadline, lambda cause: _stopping(root, cause),
                                  supervisor_pid=deadlines.supervisor_pid_from_env()).start()
    try:
        return _run(root, seconds, worker_slots, decode_budget, tier, drain, idle, finish,
                    run_deadline=run_deadline)
    finally:
        watchdog.stop()
        _HEARTBEAT.stop()
        _HEARTBEAT = None
        lock.close()


HARD_GRACE_SECONDS = 300  # after the completion deadline, the watchdog stops the process
_STOP_CAUSE = None  # why this process is being stopped (the SIGTERM handler records it)


def run_deadline_for(seconds, finish, clock=time.monotonic):
    """The run's deadlines (``deadlines.Deadline``): dispatch for ``seconds``, let work in
    flight finish for ``finish`` more, stop hard HARD_GRACE_SECONDS after that."""
    from ..deadlines import Deadline

    return Deadline.after(seconds, finish, HARD_GRACE_SECONDS, clock=clock)


def _stopping(root: Path, cause: str):
    """The watchdog's stop: record the cause for the SIGTERM handler and the next start."""
    global _STOP_CAUSE
    from ..scheduler import write_stop_marker

    _STOP_CAUSE = cause
    print(f"driver stopping itself: {cause}", flush=True)
    write_stop_marker(Path(root) / "runtime", None, cause)


_HEARTBEAT = None


def _beat(phase):
    """D165: the driver's current phase, for its heartbeat (no-op outside ``run``)."""
    if _HEARTBEAT is not None:
        _HEARTBEAT.phase(phase)


PLAN_MIN_SECONDS = 1800  # D157: do not start planning a queued goal with less time left
# D162: after the run's time (the soft deadline) nothing new starts and the units in flight
# may finish for this long (a 27B implementation session: 2,400 charged seconds, up to about
# 47 minutes of wall time under contention); units still running then are cut, uncharged.
FINISH_SECONDS = 3000
POOL_MARGIN_SECONDS = 120  # D162: stop using the pool this long before its own deadline


def time_window(remaining: float, finish: float, pool=None, now=None):
    """D162: (dispatch seconds, finish seconds) for a scheduler pass: dispatch until the
    run's soft deadline, finish in-flight work for at most ``finish`` more, and never past the
    pool's own deadline (``deadline_at`` of the pool record, less a margin): the work must be
    done while the models still serve it (live 2026-11-17: the pool stopped at 11:34 with a
    27B session in flight on a driver that was meant to end at 10:59)."""
    now = time.time() if now is None else now
    hard = remaining + finish
    if pool and pool.get("deadline_at"):
        hard = min(hard, float(pool["deadline_at"]) - now - POOL_MARGIN_SECONDS)
    dispatch = max(0.0, min(remaining, hard - finish))
    return dispatch, max(0.0, hard - dispatch)
IDLE_POLL_SECONDS = 120


def queued_goals(root: Path) -> list[str]:
    """D157: recorded goals (``goals/<key>.json``, oldest first) that have neither an objective
    nor a plan outcome (``plans/<key>/outcome.json``, approved or not) nor a recorded queue
    failure. Run config ``auto_plan: false`` turns the queue off."""
    gdir = root / "goals"
    if not gdir.is_dir() or config(root).get("auto_plan", True) is False:
        return []
    obj = objectives(root)
    try:
        out = []
        for path in sorted(gdir.glob("*.json"), key=lambda p: (p.stat().st_mtime, p.name)):
            key, plans = path.stem, root / "plans" / path.stem
            if (plans / "outcome.json").exists() or (plans / "queue-failed.json").exists():
                continue
            if (plans / "withdrawn.json").exists():  # A17: an operator took it out
                continue
            if obj.objective(key, missing_ok=True) is not None:
                continue
            from .parking import waiting_on

            if waiting_on(root, obj, key):  # D163: builds on a goal that is not verified yet
                continue
            try:
                _planning_lock(root, key).close()
            except PlanningBusy:
                continue  # being planned elsewhere (driver plan): not this run's to start
            out.append(key)
        return out
    finally:
        obj.close()


MAX_PLAN_INFRA_RETRIES = 8  # D204: planning attempts lost to the pool before the goal fails


def failure_class(exc: BaseException) -> str:
    """D204: ``infrastructure`` (the pool or a model server was unavailable: a planned stop, a
    drain, a restart; says nothing about the goal) or ``task``."""
    from ..contracts import InfrastructureFailure

    if isinstance(exc, (InfrastructureFailure, PoolDraining)):
        return "infrastructure"
    if isinstance(exc, RuntimeError) and "pool host is not ready" in str(exc):
        return "infrastructure"
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return "infrastructure"
    return "task"


def plan_queued(root: Path, key, log=print) -> bool:
    """D157: plan a queued goal inside the run (the 27B planner and plan review, as ``driver
    plan``). False when the pool is not available (the caller stops; supervision waits for the
    pool). D204: an infrastructure failure (live 2026-11-20: "connection refused" while the pool
    was stopped for a strategic window) is that case too, recorded in ``infra-retries.json`` and
    bounded by MAX_PLAN_INFRA_RETRIES; only a task failure, or a spent bound, is recorded in
    ``queue-failed.json`` and takes the goal out of the queue (an operator decision)."""
    error, kind = "the planner returned no outcome", "task"
    try:
        outcome = plan_objective(root, key, log=log)
    except PlanningBusy:
        return True  # started elsewhere meanwhile; queued_goals skips it while it runs
    except Exception as exc:  # noqa: BLE001 - classified and recorded, the queue moves on
        outcome = None
        error, kind = f"{type(exc).__name__}: {exc}", failure_class(exc)
        if kind == "infrastructure":
            path = root / "plans" / key / "infra-retries.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                retries = json.loads(path.read_text())
            except (OSError, ValueError):
                retries = []
            retries.append({"error": error[:500], "time": time.time()})
            atomic_json(path, retries)
            if len(retries) < MAX_PLAN_INFRA_RETRIES:
                log(f"planning of {key} lost to the pool ({len(retries)} of "
                    f"{MAX_PLAN_INFRA_RETRIES}): {error[:200]}")
                return False
            error = (f"{len(retries)} planning attempts lost to pool unavailability; "
                     f"last: {error}")
    if outcome is not None and outcome.get("deferred"):
        log(f"planning of {key} deferred by the run's deadline; it stays queued")
        return True
    if outcome is None:
        (root / "plans" / key).mkdir(parents=True, exist_ok=True)
        atomic_json(root / "plans" / key / "queue-failed.json",
                    {"error": error[:2000], "time": time.time(), "class": kind})  # fmt: skip
    elif silent_before_review(outcome):
        retire_silent_plan(root, key, log)
    return True


MAX_SILENT_PLAN_RETRIES = 1  # D242


def silent_before_review(outcome: dict) -> bool:
    """A plan outcome where the planner ended without submitting (silent, steps, timeout) in a
    round no reviewer saw: nothing judged the goal."""
    rounds = outcome.get("rounds") or []
    return (not outcome.get("approved") and len(rounds) == 1
            and rounds[0].get("plan_status") not in ("submitted", "direct"))


def retire_silent_plan(root: Path, key, log=print) -> bool:
    """D242 (live 11-22: exercise 2b's planner hit malformed tool calls at step 7 and ended
    "silent"; the goal was failed permanently with no plan ever reviewed): the attempt's folder
    is kept under ``plans-retired/<key>-silent-<n>`` and the goal goes back to the queue, at most
    MAX_SILENT_PLAN_RETRIES times."""
    retired = root / "plans-retired"
    done = sorted(retired.glob(f"{key}-silent-*")) if retired.exists() else []
    if len(done) >= MAX_SILENT_PLAN_RETRIES:
        return False
    retired.mkdir(parents=True, exist_ok=True)
    target = retired / f"{key}-silent-{len(done) + 1}"
    (root / "plans" / key).rename(target)
    atomic_json(target / "retired.json", {"time": time.time(), "why": "silent planner, no review"})
    log(f"planning of {key} ended without a plan before any review: retired to {target.name}, "
        "queued again")
    return True


def has_ready_work(root: Path, replans=True) -> bool:
    """D157: a ready task in the store (a retry, an operator reopen) or a ready item of an
    active objective: an idle driver runs a pass only then. D269: an objective held open by a
    failed verification is work only when a replan may start (``replans``); it is never
    closed by a pass, so without that time it is no work at all (no empty passes)."""
    store_db = root / "runtime" / "state.db"
    if store_db.exists():
        from ..storage import Store

        store = Store(store_db)
        try:
            if store.db.execute("SELECT 1 FROM tasks WHERE state='ready' LIMIT 1").fetchone():
                return True
        finally:
            store.close()
    obj = objectives(root)
    try:
        active = [r["key"] for r in obj.db.execute(
            "SELECT key FROM objectives WHERE state='active'")]
        if any(obj.ready(k) for k in active):
            return True
        # D247: an active objective whose items are all settled needs a pass to close it;
        # D269: one held open by a failed verification needs its replan instead
        for k in active:
            items = obj.items(k)
            if not items or any(i["state"] not in ("integrated", "abandoned") for i in items):
                continue
            held = obj.held_by_failed_verification(k) or obj.held_by_decision(k)  # D274
            if not held or (replans and replan_needed(obj, k)):
                return True
        # D266: a finished objective awaiting verification (a resume settled it, D256) needs a
        # pass too: only a pass runs verify_finished
        try:
            head = git(root / "repo.git", "rev-parse", "refs/heads/main")
        except Exception:  # noqa: BLE001 - no repository yet: only never-verified ones count
            head = ""
        if pending_verification(obj, head):
            return True
    finally:
        obj.close()
    # D274: a strategic decision to compare with integrated work needs a pass (one 27B call)
    return replans and compliance_due(root)


def _run(root: Path, seconds, worker_slots, decode_budget, tier, drain, idle=False,
         finish=FINISH_SECONDS, run_deadline=None):
    """The run's loop under its deadlines: after the dispatch deadline nothing new begins
    (no planning, replan, compliance check, advisory review or scheduler pass); the planner's
    rounds and sessions in flight observe the same deadlines (``deadlines.current()``)."""
    from .. import deadlines

    run_deadline = run_deadline or run_deadline_for(seconds, finish)
    with deadlines.active(run_deadline):
        return _run_loop(root, seconds, worker_slots, decode_budget, tier, drain, idle, finish,
                         run_deadline)


def _run_loop(root: Path, seconds, worker_slots, decode_budget, tier, drain, idle, finish,
              run_deadline):
    from .. import deadlines

    # the dispatch deadline on the monotonic clock (run_deadline's, when it uses that clock)
    deadline = (run_deadline.dispatch_at if run_deadline.clock is time.monotonic
                else time.monotonic() + seconds)
    refuse_self_target(root / "repo.git", "refs/heads/main")
    if (root / "tasks.json").exists():
        plan(root, tier)
    summary, passes, verified, quiet, force = {}, 0, {}, False, False
    while True:
        remaining = int(deadline - time.monotonic())
        if remaining < 60:
            break
        if quiet:  # D157: the last pass found nothing to do
            queued = queued_goals(root)
            # D166: planning needs the time and a pool that lasts (time_window's dispatch)
            if queued and time_window(remaining, finish, _pool())[0] >= PLAN_MIN_SECONDS:
                _beat(f"planning {queued[0]}")
                try:  # D204: planning holds a pool lease; a drain refuses it (not a failure)
                    with _lease(root, f"planning {queued[0]}"):
                        planned = plan_queued(root, queued[0])
                except PoolDraining as exc:
                    print(f"planning of {queued[0]} not started: {exc}")
                    summary["reason"] = "pool_drain"  # D214: exit 77, resume after the drain
                    break
                if not planned:
                    # the pool is gone (rotation, restart): exit 76 so that the supervision
                    # waits for the next pool instead of ending (D166)
                    summary["reason"] = "pool_ending"
                    break
                quiet = False
                continue
            if not idle:
                break
            if not has_ready_work(root, replans=time_window(
                    remaining, finish, _pool())[0] >= PLAN_MIN_SECONDS):
                _beat("idle")
                time.sleep(min(IDLE_POLL_SECONDS, max(1, remaining - 59)))
                continue
            quiet, force = False, True  # ready work: run the scheduler even if none is new
        drained = False
        # D274: integrated work of a Flash-decided dispute is compared with the decision
        # (one 27B call per item, once) before the replans, which a contradiction requires
        if (time_window(deadline - time.monotonic(), finish, _pool())[0] >= COMPLIANCE_MIN_SECONDS
                and compliance_due(root)):
            _beat("decision compliance")
            try:  # D204
                with _lease(root, "decision compliance"):
                    check_decision_compliance(root)
            except PoolDraining as exc:
                print(f"decision compliance not checked: {exc}")
                summary["reason"] = "pool_drain"
                break
            except Exception as exc:  # noqa: BLE001 - a check never stops the run
                print(f"decision compliance failed: {type(exc).__name__}: {exc}")
        obj = objectives(root)
        try:
            stalled = [r["key"] for r in obj.db.execute(
                "SELECT key FROM objectives WHERE state='active' ORDER BY created")
                if replan_needed(obj, r["key"])]
        finally:
            obj.close()
        for key in stalled:  # autonomous recovery of a planned objective (bounded)
            # D162: a replan is a 27B planning session and a plan review (28-90 minutes on
            # 2026-11-17): not started without the time a queued goal's planning gets
            if time_window(deadline - time.monotonic(), finish, _pool())[0] < PLAN_MIN_SECONDS:
                print(f"replan of {key} deferred: less than {PLAN_MIN_SECONDS} s of dispatch "
                      "time left (run or pool)")  # fmt: skip
                continue
            _beat(f"replanning {key}")
            try:  # D204
                with _lease(root, f"replanning {key}"):
                    result = replan(root, key)
            except PoolDraining as exc:
                print(f"replan of {key} not started: {exc}")
                drained = True
                break
            if result.get("limit"):
                # D163: recovery is spent: park it (once, with its evidence) and go on
                from .parking import park

                parking = park(root, key, result["reason"])
                print(f"objective {key} parked: {parking['reason']}")
                # D179: was the specification at fault? The goal review of its description
                # (never its tests), for the operator; advisory, failures only logged
                if not (root / "plans" / key / "goal-review.json").exists() and (
                        deadlines.may_start()):
                    try:
                        _beat(f"goal review of parked {key}")
                        with _lease(root, f"goal review of parked {key}"):  # D204
                            verdict = goal_review(root, key)
                        print(f"goal review of parked {key}: {verdict['verdict']}")
                    except Exception as exc:  # noqa: BLE001 - advisory only
                        print(f"goal review of parked {key} failed: {type(exc).__name__}")
                continue
            if result.get("deferred"):  # the deadline came during the replan: resumed later
                print(f"replan of {key} deferred: {result.get('reason')}")
                continue
            atomic_json(root / "plans" / key / f"replan-result-{int(time.time())}.json", result)
        if drained:  # D204/D214: the pool is being drained for a planned stop
            summary["reason"] = "pool_drain"
            break
        # D162: the time left after the replans (live 2026-11-17: the value from before a
        # 1 h 28 min replan was given to the scheduler, which ran 88 minutes past the deadline)
        left = deadline - time.monotonic()
        dispatch, finishing = time_window(left, finish, _pool())
        if dispatch < 60:
            if left >= 60:  # D166: the pool ends before the run: its supervisor waits for the next
                summary["reason"] = "pool_ending"
            break
        try:  # D204: a scheduler pass holds a pool lease for its whole length
            held = _lease(root, "scheduler pass")
            held.__enter__()
        except PoolDraining as exc:
            print(f"scheduler pass not started: {exc}")
            summary["reason"] = "pool_drain"
            break
        try:
            sched = scheduler(root, worker_slots, decode_budget, drain=drain)
        except BaseException:
            held.__exit__(None, None, None)
            raise
        obj = objectives(root)
        try:
            keys = [r["key"] for r in obj.db.execute(
                "SELECT key FROM objectives WHERE state='active' ORDER BY created")]
            precheck, fresh = contract_precheck(root), plan_freshness(root)
            dispatched = [k for key in keys for k in obj.dispatch(key, sched,
                                                                  precheck=precheck,
                                                                  freshness=fresh)]
            if passes and not dispatched and not force:
                # an objective closed by dispatch (its last item settled without work) is
                # verified now, not after the next pass (live 2026-11-17)
                verified.update(verify_finished(root))
                quiet = True
                continue
            passes, force = passes + 1, False
            _beat("scheduler pass")
            summary = sched.run(max_seconds=int(min(dispatch, 4 * 3600)),
                                drain_seconds=int(min(finishing, 2 * 3600)))
            for key in keys:
                obj.sync(key, sched.store, root / "repo.git")
        finally:
            obj.close()
            sched.close()
            held.__exit__(None, None, None)
        try:  # D221: agent memory from the pass's review rejections (durable records)
            from ..memory.curation import curate_pitfalls
            from ..memory.hooks import memory_path

            curate_pitfalls(root, memory_path())
        except Exception as exc:  # noqa: BLE001 - memory never stops a run
            print(f"memory curation skipped: {type(exc).__name__}: {exc}")
        # a planned objective that finished is verified at once (deterministic, no model);
        # D152: one that fails is active again and replanned in the next pass (bounded)
        _beat("verifying")
        verified.update(verify_finished(root))
        if summary.get("reason") == "pool_drain":  # D214: the window takes the pool now
            break
        if summary.get("reason") == "deadline" and deadline - time.monotonic() >= 60:
            # D170: the pass ended at a window shorter than the run's own (the pool's end, or
            # the 4 h bound of one pass): the next iteration decides between another pass and
            # pool_ending (exit 76, restarted on the next pool). Live 2026-11-18 02:49: two
            # drivers ended "finished" 35 minutes before a pool rotation, with 6.7 h of their
            # own run left, and their supervisions ended with them.
            continue
        if summary.get("reason") != "complete":
            break
    summary["passes"] = passes
    if deadlines.finished():
        print("verification of finished objectives deferred: past the completion deadline "
              "(the next run verifies them)")
    else:
        verified.update(verify_finished(root))
    summary["deadline"] = run_deadline.as_record()
    summary["verified"] = verified
    atomic_json(root / f"run-{time.strftime('%Y%m%dT%H%M%S')}.json", summary)
    return summary


def install_stop_marker(root: Path):
    """D93: on SIGTERM, record the stop for the scheduler's next start, then die exactly as
    before (default action: in-flight sessions are left to resume from their transcripts).
    The interruptions this causes are then recorded as ``operator_stop``, not as crashes."""
    import os
    import signal

    from ..scheduler import write_stop_marker

    def handler(signum, frame):
        write_stop_marker(root / "runtime", signum, _STOP_CAUSE or "operator_stop")
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)

    signal.signal(signal.SIGTERM, handler)


def reopen(root: Path, key, reason, attempts=0, interruptions=0):
    """D93: reopen a blocked task of this run root with a recorded reason and a bounded
    budget grant (``Store.reopen``), and return its objective item (if any) to the state that
    lets ``run`` continue it: ``submitted`` (the task exists). Counters, feedback, transcripts
    and drafts are kept; the reason is also recorded as an objective decision."""
    from ..storage import Store

    problem = holdout_count_problem(root, reason)
    if problem:
        raise ValueError(problem)
    store = Store(root / "runtime" / "state.db")
    try:
        data = store.reopen(key, reason, attempts, interruptions)
        reopened = data.pop("tasks")
    finally:
        store.close()
    obj = objectives(root)
    try:
        items = []
        for task_key in reopened:
            row = obj.db.execute("SELECT * FROM items WHERE task_key=? AND state='blocked'",
                                 (task_key,)).fetchone()  # fmt: skip
            if row is None:
                continue
            obj._set(row["key"], "submitted")
            objective = obj.objective(row["objective"])
            if objective["state"] == "parked":  # D163: the operator's reopen resumes it
                obj.unpark(row["objective"], "operator (reopen)", reason)
            elif objective["state"] != "active":
                obj.db.execute("UPDATE objectives SET state='active', updated=? WHERE key=?",
                               (time.time(), row["objective"]))  # fmt: skip
            obj.decide(row["objective"], f"item {row['key']} reopened (task {task_key})",
                       f"{reason} [grant {data['grant']}; budget before {data['budget_before']}]",
                       item=row["key"])  # fmt: skip
            items.append(row["key"])
        # items blocked only because a reopened prerequisite was blocked go back to proposed
        for row in obj.db.execute("SELECT * FROM items WHERE state='blocked' AND task_key IS NULL"):
            if json.loads(row["result"] or "{}").get("reason") == "a prerequisite is blocked":
                states = [obj.item(d)["state"] for d in obj.deps(row["key"])]
                if not any(s in ("blocked", "abandoned") for s in states):
                    obj._set(row["key"], "proposed")
                    items.append(row["key"])
    finally:
        obj.close()
    return {**data, "tasks": reopened, "items": items}


def report(root: Path) -> dict:
    """One row per task from the durable records: state, who implemented and reviewed it,
    attempts, escalation, times, and (for generated tasks) the localization ranks."""
    from ..storage import Store

    store = Store(root / "runtime" / "state.db")
    try:
        generated = {}
        if (root / "tasks.json").exists():
            listed = json.loads((root / "tasks.json").read_text())["tasks"]
            generated = {t["key"]: t for t in listed}
        rows = []
        for task in store.tasks():
            route = store.db.execute("SELECT * FROM routes WHERE task_id=?",
                                     (task["id"],)).fetchone()  # fmt: skip
            units = list(store.db.execute(
                "SELECT kind,agent,model,outcome,started,ended FROM assignments WHERE "
                "task_id=? AND agent!='scheduler' ORDER BY started", (task["id"],)))
            implement = [u for u in units if u["kind"] == "implement"]
            review = [u for u in units if u["kind"] == "review"]
            submitted = [u for u in implement if u["outcome"] == "submitted"]
            g = generated.get(task["key"], {})
            rows.append({
                "key": task["key"], "state": task["state"], "attempts": task["attempts"],
                "escalated": bool(route["escalations"]) if route else False,
                "implemented_by": submitted[-1]["model"] if submitted and task["state"] in (
                    "integrated", "accepted", "review") else None,
                "implement_units": [[u["model"], u["outcome"],
                                     round((u["ended"] or u["started"]) - u["started"])]
                                    for u in implement],
                "review_units": [[u["model"], u["outcome"],
                                  round((u["ended"] or u["started"]) - u["started"])]
                                 for u in review],
                "symbol_rank": g.get("rank"), "file_rank": g.get("file_rank"),
                "in_scope": (g["mutation"]["path"] in g["scope"]) if g else None,
                "mutation": (f"{g['mutation']['path']}:{g['mutation']['line']} "
                             f"{g['mutation']['before']} -> {g['mutation']['after']}")
                if g else None})  # fmt: skip
        events = [r["kind"] for r in store.db.execute("SELECT kind FROM events")]
        summary = {
            "tasks": len(rows),
            "integrated": sum(r["state"] == "integrated" for r in rows),
            "blocked": sum(r["state"] == "blocked" for r in rows),
            "by_worker": sum(r["state"] == "integrated" and (r["implemented_by"] or "")
                             .startswith("ornith") for r in rows),
            "escalated": sum(r["escalated"] for r in rows),
            "salvaged": events.count("candidate_salvaged"),
            "rows": rows}  # fmt: skip
        return summary
    finally:
        store.close()


def engineering_topology() -> list[dict]:
    """The pool topology engineering runs use (``topology``): the manager server and one
    server per distinct coding-agent model, one slot per concurrent agent assigned to it, in
    roster order. ``driver topology`` prints it for ``pool_host``."""
    from .. import topology
    from ..models import WORKER_ASSIGNMENT, worker_server

    out = [{**spec, "ctx_per_slot": topology.MANAGER_CTX_PER_SLOT}
           for spec in topology.TOPOLOGY if spec["name"] == "manager"]
    agents = list(WORKER_ASSIGNMENT)[:topology.WORKER_SLOTS]
    counts = {}
    for agent in agents:
        model = WORKER_ASSIGNMENT[agent]
        counts[model] = counts.get(model, 0) + 1
    base = {spec["name"]: spec for spec in topology.TOPOLOGY}
    for model, n in counts.items():
        name = worker_server(model)
        spec = dict(base.get(name) or {"name": name, "model": model,
                                       "reasoning_budget": topology.WORKER_REASONING_BUDGET})
        spec.update(model=model, parallel=n, ctx_per_slot=topology.WORKER_CTX_PER_SLOT)
        out.append(spec)
    return out


def decisions_command(argv) -> dict | list:
    """Binding decisions of a run root (``binding``), by the operator:

    driver decide ROOT --text T --rationale R [--objective KEY] [--paths P1,P2]
                       [--checks FILE] [--enforce preserve|require] [--supersedes ID]
    driver decisions ROOT [--objective KEY]
    driver revoke ROOT ID --reason R
    """
    from .binding import Decisions

    rest, opts = [], {}
    it = iter(argv[1:])
    for a in it:
        if a.startswith("--"):
            opts[a[2:]] = next(it, "")
        else:
            rest.append(a)
    if not rest:
        raise SystemExit(decisions_command.__doc__)
    root = Path(rest[0]).resolve()
    reg = Decisions.of(root)
    try:
        if argv[0] == "decisions":
            return reg.active(opts.get("objective"))
        if argv[0] == "revoke":
            reg.revoke(int(rest[1]), "operator", "operator", opts.get("reason", ""))
            return reg.decision(int(rest[1]))
        checks = Path(opts["checks"]).read_text() if opts.get("checks") else ""
        return reg.record(opts.get("text", ""), opts.get("rationale", ""), "operator",
                          "operator", objective=opts.get("objective") or None,
                          paths=[p for p in opts.get("paths", "").split(",") if p],
                          checks=checks, enforce=opts.get("enforce", "preserve"),
                          supersedes=int(opts["supersedes"]) if opts.get("supersedes") else None,
                          provenance={"via": "driver decide"})
    finally:
        reg.close()


def main(argv):
    if argv and argv[0] == "strategy":  # 2026-11-19: the strategy layer (strategy/cli.py)
        from ..strategy.cli import main as strategy_main

        sys.exit(strategy_main(argv[1:]))
    if argv and argv[0] == "topology":  # python -m ...pool_host STATE "$(driver topology)"
        print(json.dumps(engineering_topology()))
        return
    if argv and argv[0] == "pin":  # driver pin COMMIT [ROOT ...] (D162: deploy in one step)
        from .supervise import make_pin

        print(json.dumps(make_pin(Path.cwd(), argv[1], [Path(a) for a in argv[2:]]), indent=1))
        return
    if argv and argv[0] in ("decide", "decisions", "revoke"):
        print(json.dumps(decisions_command(argv), indent=1, default=str))
        return
    if argv and argv[0] == "monitor":  # D165: driver monitor [--seconds S] [--every N]
        from .monitor import run_monitor

        opts = dict(zip(argv[1::2], argv[2::2], strict=False))
        n = run_monitor(Path(opts.get("--out", "runs/monitor")),
                        Path(opts.get("--pool", "runs/pool-host")),
                        int(opts.get("--seconds", 43200)), int(opts.get("--every", 60)))
        print(f"{n} samples")
        return
    if argv and argv[0] == "summary":  # D165: driver summary [--since EPOCH|--hours H] [ROOT]
        from .monitor import summary

        rest, opts = [], {}
        it = iter(argv[1:])
        for a in it:
            if a.startswith("--"):
                opts[a] = next(it)
            else:
                rest.append(a)
        since = float(opts["--since"]) if "--since" in opts else (
            time.time() - 3600 * float(opts.get("--hours", 12)))  # fmt: skip
        roots = [Path(a).resolve() for a in rest] or summary_roots(Path("runs").resolve(), since)
        print(summary(roots, since, Path(opts.get("--monitor", "runs/monitor"))))
        return
    if argv and argv[0] == "session":  # D166: driver session --until T ROOT [ROOT ...]
        from .unattended import Session, parse_until

        rest, opts = [], {}
        it = iter(argv[1:])
        for a in it:
            if a.startswith("--"):
                opts[a[2:].replace("-", "_")] = next(it)
            else:
                rest.append(a)
        run_args = []
        for name in ("worker_slots", "decode_budget", "drain", "idle"):
            if name in opts:
                run_args += ["--" + name.replace("_", "-"), opts[name]]
        extra = {}
        if "supply_low" in opts:  # D173: automatic admission from the reserve
            extra["supply_low"] = int(opts["supply_low"])
        if "generate" in opts:  # D177: at most N automatic generation rounds in the window
            extra["generate"] = int(opts["generate"])
        if "pool_hours" in opts:  # D173: bound each pool's lifetime (a rotation in the window)
            extra["pool_seconds"] = int(float(opts["pool_hours"]) * 3600)
        if "strategic" in opts:  # 2026-11-19: supervisor-initiated Flash windows (authorized)
            extra["strategic"] = float(opts["strategic"])
        if "study" in opts:  # D200: reading blocks (and research windows) every H hours
            extra["study"] = float(opts["study"])
        session = Session(Path.cwd(), [Path(a) for a in rest], parse_until(opts["until"]),
                          int(opts.get("finish_seconds", FINISH_SECONDS)), run_args,
                          json.dumps(engineering_topology()), opts.get("authorization", ""),
                          **extra)
        session.install()
        print(json.dumps(session.run(), indent=1))
        return
    if argv and argv[0] == "goalgen":  # D167 prototype (operator-run stages)
        print(json.dumps(goalgen_command(argv[1:]), indent=1, default=str))
        return
    if argv and argv[0] == "fleet":  # driver fleet [ROOT ...]: every live root at a glance
        roots = [Path(a).resolve() for a in argv[1:]] or fleet_roots(Path("runs").resolve())
        print(fleet(roots))
        return
    command, root, *rest = argv
    root = Path(root).resolve()
    options = {}
    positional = []
    it = iter(rest)
    for arg in it:
        if arg.startswith("--"):
            options[arg[2:].replace("-", "_")] = next(it)
        else:
            positional.append(arg)
    if command == "init":
        overrides = json.loads(positional[2]) if len(positional) > 2 else None
        print(json.dumps(init(root, Path(positional[0]).resolve(),
                              positional[1] if len(positional) > 1 else "HEAD", overrides),
                         indent=1))  # fmt: skip
    elif command == "seed":
        seed(root, int(options.get("count", 8)), int(options.get("seed", 1112)))
    elif command == "submit":
        print(len(submit(root, options.get("tier", "worker"))), "items dispatched")
    elif command == "adopt":
        from .backlog import adopt

        obj = objectives(root)
        print(json.dumps(adopt(obj, positional[0]), indent=1))
        print(obj.brief(positional[0]))
        obj.close()
    elif command == "sync":
        print(json.dumps(sync(root), indent=1))
    elif command == "brief":
        obj = objectives(root)
        for row in obj.db.execute("SELECT key FROM objectives ORDER BY created"):
            print(obj.brief(row["key"]))
        obj.close()
    elif command == "reopen":
        print(json.dumps(reopen(root, positional[0], options.get("reason", ""),
                                int(options.get("attempts", 0)),
                                int(options.get("interruptions", 0))), indent=1))  # fmt: skip
    elif command == "grant-replan":
        print(json.dumps(grant_replan(root, positional[0], options.get("reason", ""))))
    elif command == "resume":  # D163: an operator resumes a parked objective
        from .parking import resume

        print(json.dumps(resume(root, positional[0], options.get("reason", ""),
                                options.get("instructions", ""))))  # fmt: skip
    elif command == "abandon":  # D199: driver abandon ROOT KEY --reason R
        from .parking import abandon

        print(json.dumps(abandon(root, positional[0], options.get("reason", ""),
                                 options.get("by", "operator"))))  # fmt: skip
    elif command == "withdraw":  # A17: driver withdraw ROOT KEY --reason R
        from .parking import withdraw

        print(json.dumps(withdraw(root, positional[0], options.get("reason", ""),
                                  options.get("by", "operator"))))  # fmt: skip
    elif command == "clarify":  # D176: driver clarify ROOT KEY --text T --basis B
        from .parking import propose_clarification

        print(propose_clarification(root, positional[0], options["text"], options["basis"],
                                    options.get("by", "operator agent")))
    elif command == "queue":  # D163: every goal of the root and where it stands
        from .parking import render_queue

        print(render_queue(root))
    elif command == "run":
        install_stop_marker(root)
        try:
            outcome = run(root, int(options.get("seconds", 3600)),
                          int(options.get("worker_slots", 4)),
                          int(options.get("decode_budget", 6)),
                          drain=options.get("drain", "0") == "1",
                          idle=options.get("idle", "0") == "1",
                          finish=int(options.get("finish_seconds", FINISH_SECONDS)))
            print(json.dumps(outcome, indent=1))
            if outcome.get("reason") == "pool_ending":  # D166: restart after the next pool
                from .supervise import POOL_EXIT

                raise SystemExit(POOL_EXIT)
            if outcome.get("reason") == "pool_drain":  # D214: restart after the drain
                from .supervise import DRAIN_EXIT

                raise SystemExit(DRAIN_EXIT)
        except RootBusy as exc:
            from .supervise import BUSY_EXIT

            print(f"not started: {exc}", file=sys.stderr)
            raise SystemExit(BUSY_EXIT) from None
    elif command == "supervise":
        # D108: run the driver under a supervisor (bounded restarts, pool waits, code reload)
        from .supervise import Supervisor

        run_args = []
        for name in ("worker_slots", "decode_budget", "drain", "idle", "finish_seconds"):
            if name in options:
                run_args += ["--" + name.replace("_", "-"), options[name]]
        supervisor = Supervisor(root, run_args, int(options.get("seconds", 3600)),
                                pin=Path(options["pin"]) if "pin" in options else None,
                                max_restarts=int(options.get("max_restarts", 5)),
                                pool_ready=lambda: _pool() is not None,
                                pool_deadline=lambda: (_pool() or {}).get("deadline_at"))
        supervisor.install()
        print(json.dumps(supervisor.run(), indent=1))
    elif command == "stop":
        # D121: stop a run root's supervisor and driver without knowing their pids
        from .supervise import request_stop

        print(json.dumps(request_stop(root, options.get("reason", "operator stop"))))
    elif command == "report":
        print(json.dumps(report(root), indent=1))
    elif command == "goal":
        goal = save_goal(root, Path(positional[0]))
        print(f"goal {goal.key}: {goal.title} (acceptance tests recorded)")
    elif command == "goal-review":  # D179: driver goal-review ROOT KEY (advisory; needs the pool)
        print(json.dumps(goal_review(root, positional[0]), indent=1))
    elif command == "plan":
        print(json.dumps(plan_objective(root, positional[0], int(options.get("rounds", 2))),
                         indent=1, default=str))  # fmt: skip
    elif command == "verify":
        print(json.dumps(verify(root, positional[0]), indent=1))
    elif command == "status":
        print(status(root))
    elif command == "losses":  # where work is lost (read-only): driver losses ROOT [ROOT ...]
        from .losses import report as loss_report

        print(json.dumps(loss_report([root] + [Path(p) for p in positional],
                                float(options.get("since", 0))), indent=1))
    elif command == "audit-holdout":  # D145: did any model see a hidden operator test?
        from .holdout_audit import audit as holdout_audit

        print(json.dumps(holdout_audit(root), indent=1))
    elif command == "map":
        print(architecture_map(root, positional))
    else:
        raise SystemExit(f"unknown command {command!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
