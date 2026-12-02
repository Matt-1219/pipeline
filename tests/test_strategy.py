"""Strategic memory, the master prompt and upward messages (2026-11-19)."""

import json
import subprocess

import pytest

from pipeline_agents.strategy import directive, messages, registry
from pipeline_agents.strategy.store import MAX_OPEN, StrategyStore, tokens


@pytest.fixture
def store(tmp_path):
    s = StrategyStore(tmp_path / "strategy.db")
    yield s
    s.close()


# ---- master prompt


def test_the_strategic_prompt_has_all_nineteen_sections():
    sections = directive.load_sections()
    assert list(sections) == list(directive.NUMERALS)
    text = directive.MASTER.read_text()
    for phrase in ("You are the strategic planner of a hierarchical software engineering "
                   "organization.", "A + B(parameters 2) + D", "Never report an unresolved "
                   "technical issue as completed.", "Recovery and rollback procedures.".lower(),
                   "Do not optimize for raw lines of code, number of proposals, number of "
                   "experiments, or number of agent calls."):  # fmt: skip
        flat = " ".join(text.split())
        assert phrase in flat or phrase in flat.lower()


def test_full_assembly_carries_every_section_and_the_overlay_corrections(tmp_path):
    overlay = tmp_path / "overlay.json"
    overlay.write_text(json.dumps({"entries": [{
        "id": "library-size", "section": "VI", "find": "read the relevant passages in full",
        "replace": "read the relevant passages in full (120 documents)"}]}))
    a = directive.assemble("strategic", 32768, "FACT: two manager slots", overlay=overlay)
    assert a.mode == "full" and a.full_sections == directive.NUMERALS
    for _, (title, _) in directive.load_sections().items():
        assert title in a.text
    assert "(120 documents)" in a.text
    assert a.overlay == ("library-size",) and "FACT: two manager slots" in a.text


def test_core_assembly_names_every_section_and_includes_the_kind_sections_in_full():
    for kind, full in directive.KIND_SECTIONS.items():
        a = directive.assemble(kind, 16384)
        assert a.mode == "core"
        for numeral in directive.NUMERALS:  # one binding line per section, or the full text
            assert f"\n{numeral}. " in a.text or a.text.startswith(f"{numeral}. ") or \
                f"## {numeral}. " in a.text
        sections = directive.load_sections()
        for numeral in full:
            body = sections[numeral][1].split("\n", 2)[2][:200]
            assert body in a.text
        assert "Every development decision must account for what has already been built" in a.text
        assert directive.estimate_tokens(a.text) < 3200  # leaves room in a 16K context


def test_read_directive_returns_sections_and_records_every_read(tmp_path):
    a = directive.assemble("strategic", 16384)
    tool = directive.directive_tool(a, tmp_path)
    out = tool.handler({"section": "ix"})
    assert "A + C + D" in out.text and not out.error
    assert tool.handler({"section": "XX"}).error
    record = json.loads((tmp_path / "prompt.json").read_text())
    assert record["reads"] == ["IX"] and record["sha256"] == a.sha256
    assert record["master_sha256"] == directive.master_sha256()


def test_an_overlay_entry_whose_text_is_gone_fails_the_assembly(tmp_path):
    bad = tmp_path / "overlay.json"
    bad.write_text(json.dumps({"entries": [{"id": "x", "section": "VI", "find": "no such text",
                                            "replace": "y"}]}))
    with pytest.raises(ValueError, match="text not found"):
        directive.assemble("research", 16384, overlay=bad)


# ---- plan hierarchy


def _plan(store):
    store.add_program("quant-core", "Quant core", "A coherent estimator library", "flash")
    store.add_initiative("vol-suite", "quant-core", "Volatility estimators", "Range-based "
                         "volatility estimation", {"completion_criteria": "all verified"},
                         ["r"], "flash")  # fmt: skip
    store.add_milestone("vol-m1", "vol-suite", 1, "Estimators", "each estimator verified")
    store.add_milestone("vol-m2", "vol-suite", 2, "Comparison", "ranked by efficiency",
                        depends=["vol-m1"])  # fmt: skip


def test_plans_form_a_hierarchy_with_dependency_aware_ready_milestones(store):
    _plan(store)
    assert [m["id"] for m in store.ready_milestones()] == ["vol-m1"]
    pid = store.add_package("vol-m1", "r", "garman-klass", "Garman-Klass variance")
    assert pid == "r/garman-klass" and store.milestones("vol-suite")[0]["status"] == "active"
    assert store.ready_milestones() == []  # a package in flight
    with pytest.raises(KeyError, match="unknown milestone"):
        store.add_milestone("vol-m3", "vol-suite", 3, "x", "y", depends=["nope"])
    with pytest.raises(ValueError, match="state"):
        store.set_state("packages", pid, "finished")
    with pytest.raises(ValueError, match="lowercase"):
        store.add_program("Bad Id", "t", "p", "flash")


def test_sync_plans_moves_packages_milestones_and_initiatives_from_root_records(store, tmp_path):
    _plan(store)
    main = tmp_path / "main"
    root = main / "runs" / "r"
    (root / "goals").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    store.add_package("vol-m1", "r", "garman-klass", "Garman-Klass variance",
                      goalgen_run="run1")  # fmt: skip
    run = main / "runs" / "goalgen" / "run1"
    run.mkdir(parents=True)
    (run / "evaluate.pending").write_text("x")
    registry.sync_plans(store, main, [root])
    assert store.packages("vol-m1")[0]["status"] == "evaluating"
    (run / "record.json").write_text(json.dumps({"garman-klass": {"stage": "review",
                                                                  "reasons": ["vague"]}}))
    out = registry.sync_plans(store, main, [root])
    assert store.packages("vol-m1")[0]["status"] == "rejected"
    assert out["milestones_blocked"] == ["vol-m1"]
    report = store.inbox("flash")[0]
    assert report["kind"] == "failure" and "review: vague" in report["body"]
    registry.sync_plans(store, main, [root])
    assert len(store.inbox("flash")) == 1  # once
    # a re-specified package of the same milestone moves it back to active, then verified
    store.add_package("vol-m1", "r", "garman-klass-v2", "Garman-Klass variance (v2)")
    store.set_state("packages", "r/garman-klass", "abandoned")
    (root / "goals" / "garman-klass-v2.json").write_text(json.dumps({"key": "garman-klass-v2"}))
    registry.sync_plans(store, main, [root])
    assert store.packages("vol-m1")[1]["status"] == "admitted"
    assert store.milestones("vol-suite")[0]["status"] == "active"


# ---- messages


def test_messages_are_bounded_typed_and_end_in_one_of_six_outcomes(store):
    mid = store.post("clarification", "worker", "ornith", "manager", "Which tolerance?",
                     "rel 1e-9 or abs?", root="r", objective="o", item="i")  # fmt: skip
    with pytest.raises(ValueError, match="kind"):
        store.post("chat", "worker", "ornith", "manager", "s", "b")
    with pytest.raises(ValueError, match="states what"):
        store.resolve(mid, "mgr", "resolution", "ok")
    child = store.escalate(mid, "mgr", "the task leaves it open")
    assert store.message(mid)["status"] == "escalated"
    m = store.message(child)
    assert m["to_role"] == "flash" and m["hops"] == 1 and "ESCALATED BY mgr" in m["body"]
    top = store.escalate(child, "flash", "needs the operator")
    assert store.message(top)["to_role"] == "operator"
    with pytest.raises(PermissionError, match="no role above"):
        store.escalate(top, "operator", "x")
    store.resolve(top, "operator", "deferral", "deferred until the tolerance convention exists")
    closed = store.message(top)
    assert closed["status"] == "deferred" and closed["outcome"] == "deferral"
    assert [t["id"] for t in store.thread(child)] == [mid, child, top]


def test_open_messages_per_objective_are_bounded_and_ingestion_is_idempotent(store):
    for n in range(MAX_OPEN):
        store.post("question", "worker", "w", "manager", f"q{n}", "body", objective="o",
                   root="r")  # fmt: skip
    with pytest.raises(PermissionError, match="open messages"):
        store.post("question", "worker", "w", "manager", "q", "body", objective="o", root="r")
    a = store.post("failure", "worker", "w", "flash", "s", "b", source="blocker:r:i")
    assert store.post("failure", "worker", "w", "flash", "s2", "b2", source="blocker:r:i") == a


def test_an_unanswered_message_escalates_at_its_deadline(store):
    mid = store.post("question", "worker", "w", "manager", "q", "b", deadline=0.0)
    new = store.expire()
    assert len(new) == 1 and store.message(new[0])["to_role"] == "flash"
    assert store.message(mid)["status"] == "escalated"


class FakeClient:
    def __init__(self, answer):
        self.answer, self.seen = answer, []

    def chat(self, messages, tools, max_tokens, timeout):
        self.seen.append(messages)
        return {"content": self.answer}


def test_clarify_answers_routine_questions_and_escalates_specification_decisions(store):
    client = FakeClient(json.dumps({"answer": "Use the relative tolerance 1e-9 that the "
                                    "conventions state.", "escalate": False}))
    out = clarify(store, client, "Which tolerance applies?")
    assert not out["escalated"] and "1e-9" in out["text"]
    assert store.message(out["message"])["status"] == "resolved"
    assert "THE TASK" in client.seen[0][1]["content"]
    client = FakeClient("thinking...\n" + json.dumps({"answer": "Treat NaN as invalid input.",
                                                      "escalate": True,
                                                      "reason": "NaN handling is unspecified"}))
    out = clarify(store, client, "Should NaN raise?")
    assert out["escalated"] and "ESCALATED" in out["text"] and "NaN as invalid" in out["text"]
    flash = store.inbox("flash")
    assert len(flash) == 1 and flash[0]["evidence"]["manager_reading"]


def clarify(store, client, question):
    return messages.clarify(store, client, root="r", objective="o", item="i", commit="c",
                            agent="ornith", task_text="TASK: add f()", question=question)


def test_a_manager_that_cannot_be_reached_leaves_the_question_open_not_an_exception(store):
    class Down:
        def chat(self, *a):
            raise OSError("pool down")

    out = clarify(store, Down(), "Which file?")
    assert "could not be reached" in out["text"]
    assert store.message(out["message"])["status"] == "open"


# ---- registry


def test_analyse_records_modules_layers_dependencies_tests_and_public_symbols():
    sources = {"pkg/__init__.py": '"""The package."""\nfrom .core import f\n',
               "pkg/core.py": '"""Core maths."""\ndef f(x, y=1):\n    """Add."""\n    return x\n'
                              'def _private():\n    pass\nclass Model:\n    def fit(self, data):\n'
                              '        pass\n',
               "pkg/report.py": '"""Reports."""\nfrom pkg.core import Model\n'}
    tests = {"tests/test_core.py": "from pkg.core import f\n"}
    modules, symbols = registry.analyse(sources, tests)
    by = {m["path"]: m for m in modules}
    assert by["pkg/core.py"]["layer"] == 0 and by["pkg/report.py"]["layer"] == 1
    assert by["pkg/core.py"]["dependents"] == ["pkg/__init__.py", "pkg/report.py"]
    assert by["pkg/core.py"]["tests"] == ["tests/test_core.py"]
    names = {s["name"] for s in symbols}
    assert {"f", "Model", "Model.fit"} <= names and "_private" not in names
    assert by["pkg/core.py"]["summary"] == "Core maths."


def _git_root(tmp_path):
    from pipeline_agents.engineering import driver

    src = tmp_path / "src-repo"
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "__init__.py").write_text('"""Pkg."""\n')
    (src / "pkg" / "stats.py").write_text('"""Statistics."""\ndef mean(xs):\n    """Mean."""\n'
                                          '    return sum(xs) / len(xs)\n')
    (src / "tests").mkdir()
    (src / "tests" / "test_stats.py").write_text("from pkg.stats import mean\n")
    for args in (["init", "-q", "-b", "main"], ["add", "-A"],
                 ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"]):
        subprocess.run(["git", *args], cwd=src, check=True)
    root = tmp_path / "runs" / "r"
    driver.init(root, src)
    return root, src


def test_snapshots_are_incremental_and_duplicates_are_found(store, tmp_path):
    root, src = _git_root(tmp_path)
    first = registry.snapshot(store, root)
    assert first["recorded"] and first["modules"] == 2 and first["added"] == ["pkg/__init__.py",
                                                                             "pkg/stats.py"]
    assert registry.snapshot(store, root)["recorded"] is False  # same commit: not read again
    hits = store.similar("arithmetic mean of a sequence", extra_names=["mean"])
    assert hits[0]["where"].endswith("pkg/stats.py::mean") and hits[0]["exact_name"]
    assert tokens("StatsHelper values") == ["stat", "helper"]  # split, singular, stopword
    text = registry.overview(store, [root])
    assert "pkg/stats.py" in text and "Statistics." in text


# ---- compositional experiments


def test_configurations_have_content_identities_lineage_and_keep_valid_components(store):
    from pipeline_agents.strategy import experiments as ex

    xs = ex.ExperimentStore(store)
    a = xs.component("parkinson", "1", "estimator", assumptions="zero drift", status="verified")
    b = xs.component("rogers-satchell", "1", "estimator", status="verified")
    d = xs.component("gbm", "1", "data", provenance="derived", status="verified")
    with pytest.raises(ValueError, match="new version"):
        xs.component("parkinson", "1", "estimator", assumptions="any drift")
    c1 = xs.configuration("A+B", [(d, {"mu": 0}), (a, {})])
    assert xs.configuration("same", [(d, {"mu": 0}), (a, {})]) == c1  # content identity
    c4 = xs.configuration("A+B under drift", [(d, {"mu": 1}), (a, {})], c1, "drift")
    c5 = xs.configuration("A+C under drift", [(d, {"mu": 1}), (b, {})], c4, "substitution")
    assert [x["id"] for x in xs.lineage(c5)] == [c5, c4, c1]
    with pytest.raises(ValueError, match="failure class"):
        xs.record_run(c4, "H2", {"m": 1}, "|bias|<=0.05", outcome="unsuccessful")
    xs.record_run(c4, "H2", {"m": 1}, "|bias|<=0.05", outcome="unsuccessful",
                  failure_class="assumptions", explanation="drift violates the assumption")
    assert xs.valid_components(c4) == [d, a]  # a violated assumption implicates no component
    with pytest.raises(PermissionError, match="reason to repeat"):
        xs.record_run(c4, "H2", {"m": 1}, "|bias|<=0.05", outcome="unsuccessful",
                      failure_class="assumptions")
    xs.record_run(c5, "H2", {"m": 1}, "|bias|<=0.05", outcome="unsuccessful",
                  failure_class="implementation", implicated=[b])
    assert xs.valid_components(c5) == [d]  # an implementation failure implicates b only
    lines = ex.render(xs, "drift")
    assert any("still valid components" in x for x in lines)


# ---- D191: direct plans


def _direct_goal(root, key="stats-median", items=1, hidden=True):
    from pipeline_agents.context_pack import HIDDEN_MARKER

    visible = ("from pkg.stats import median\n\n\ndef test_odd():\n    assert median([3, 1, 2]) "
               "== 2\n\n\ndef test_even():\n    assert median([1, 3]) == 2.0\n")
    acceptance = visible + (f"\n\n{HIDDEN_MARKER}\ndef test_secret():\n    assert median([5]) "
                            "== 5\n" if hidden else "")
    goal = {"key": key, "title": "Median in pkg/stats.py", "description": "Feature request: add "
            "median to pkg/stats.py.\n\nRequirements:\n1. odd\n2. even\n3. empty raises",
            "acceptance": acceptance, "max_items": items,
            "generated": {"kept_tests": 3, "proposer": "flash (strategic window, "
                          "operator-initiated)"}}  # fmt: skip
    (root / "goals").mkdir(exist_ok=True)
    (root / "goals" / f"{key}.json").write_text(json.dumps(goal))
    return goal


def test_a_direct_plan_carries_only_the_visible_tests_and_needs_no_planner(tmp_path):
    from pipeline_agents.engineering import driver, fastpath

    root, _ = _git_root(tmp_path)
    cfg = json.loads((root / "engineering.json").read_text())
    (root / "engineering.json").write_text(json.dumps({**cfg, "direct_plans": "on"}))
    raw = _direct_goal(root)
    outcome = driver.plan_objective(root, "stats-median", log=lambda *a: None)  # no pool needed
    assert outcome["direct"] and outcome["adopted"] == ["stats-median-direct"]
    obj = driver.objectives(root)
    item = obj.items("stats-median")[0]
    spec = json.loads(item["spec"])
    obj.close()
    assert "def test_odd" in spec["checks"] and "test_secret" not in spec["checks"]
    assert spec["scope"] == ["pkg/stats.py"] and spec["tier"] == "worker"
    assert json.loads((root / "plans" / "stats-median" / "fast-path.json").read_text())["arm"] \
        == "direct"
    assert fastpath.eligible(dict(raw, max_items=2)) == "more than one work item"
    assert fastpath.eligible({**raw, "generated": None}) == "not a validated generated goal"
    assert fastpath.arm({}, raw) == ("planned", "direct plans are off for this root")
    arms = {fastpath.arm({"direct_plans": "ab"}, dict(raw, key=f"k{i}"))[0] for i in range(12)}
    assert arms == {"direct", "planned"}  # both arms occur under A/B


def test_a_manager_panel_records_agreement_and_escalates_disagreement(store):
    def mk(choice):
        return FakeClient(json.dumps({"position": f"choose {choice}", "choice": choice,
                                      "reasoning": "because", "evidence_that_would_change_it":
                                      "a benchmark"}))  # fmt: skip

    out = messages.panel(store, [mk("opt-in"), mk("Opt-in")], "Default or opt-in?", "ctx",
                         options=("default", "opt-in"))  # fmt: skip
    assert out["agreed"] and store.message(out["message"])["status"] == "answered"
    assert store.inbox("flash") == []
    out = messages.panel(store, [mk("default"), mk("opt-in")], "Default or opt-in?", "ctx")
    m = store.message(out["message"])
    assert not out["agreed"] and m["kind"] == "disagreement" and m["to_role"] == "flash"
    assert "MANAGER 1" in m["body"] and "MANAGER 2" in m["body"]


def test_milestones_without_declared_dependencies_follow_their_order(store):
    store.add_program("p1", "P", "purpose of p", "flash")
    store.add_initiative("i1", "p1", "I", "purpose", {}, ["r"], "flash")
    for n in (1, 2, 3):
        store.add_milestone(f"m{n}", "i1", n, f"M{n}", "criteria text here")
    assert [m["id"] for m in store.ready_milestones()] == ["m1"]
    store.set_state("milestones", "m1", "done")
    assert [m["id"] for m in store.ready_milestones()] == ["m2"]


def test_a_milestone_with_a_superseded_package_and_a_verified_one_is_done(store, tmp_path):
    _plan(store)
    main = tmp_path / "main"
    root = main / "runs" / "r"
    (root / "goals").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    store.add_package("vol-m1", "r", "gk-v1", "Garman-Klass v1")
    store.add_package("vol-m1", "r", "gk-v2", "Garman-Klass v2")
    store.set_state("packages", "r/gk-v1", "abandoned", "superseded by r/gk-v2")
    store.set_state("packages", "r/gk-v2", "verified")
    out = registry.sync_plans(store, main, [root])
    assert out["milestones_done"] == ["vol-m1"]



def test_a_rejected_package_with_a_verified_versioned_successor_is_superseded(store, tmp_path):
    """D248 (live 11-22): hash-chain-log-v2 was delegated without `supersedes`; once it is
    verified, the rejected hash-chain-log no longer blocks the milestone. Another root's or
    another key's -v2 does not supersede, and an unverified -v2 does not either."""
    _plan(store)
    main = tmp_path / "main"
    root = main / "runs" / "r"
    (root / "goals").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    store.add_package("vol-m1", "r", "log", "log v1")
    store.add_package("vol-m1", "r", "log-v2", "log v2")
    store.add_package("vol-m1", "r", "other", "other")
    store.set_state("packages", "r/log", "rejected", "review: unclear")
    store.set_state("packages", "r/other", "rejected", "review: unclear")
    store.set_state("packages", "r/log-v2", "evaluating")
    registry.sync_plans(store, main, [root])
    assert store.rows("packages", "id=?", ("r/log",))[0]["status"] == "rejected"
    store.set_state("packages", "r/log-v2", "verified")
    registry.sync_plans(store, main, [root])
    row = store.rows("packages", "id=?", ("r/log",))[0]
    assert row["status"] == "abandoned" and "inferred" in row["detail"]
    assert store.rows("packages", "id=?", ("r/other",))[0]["status"] == "rejected"

@pytest.mark.usefixtures("research_readers")
def test_a_component_linked_to_an_uncertain_equation_cannot_be_verified(tmp_path):
    """D201: the component records the equation it implements and its status; verified needs
    an equation agreed by readers of two families, at registration and at promotion."""
    from pipeline_agents.math_store import MathStore
    from pipeline_agents.strategy.experiments import ExperimentStore as Experiments

    math = MathStore(tmp_path / "m.db")
    d, eq = "d" * 64, "$$h_t = \\omega + \\alpha \\epsilon_{t-1}^2 + \\beta h_{t-1}$$"
    math.ingest_page(d, 4, "qwen27b-vision", "v", eq)
    math.ingest_page(d, 4, "olmocr2", "v", eq)  # one family: same_family
    math.reconcile(d, 4)
    eid = next(math.db.execute("SELECT id FROM equations"))["id"]
    store = StrategyStore(tmp_path / "s.db")
    try:
        ex = Experiments(store)
        with pytest.raises(PermissionError, match="same_family"):
            ex.component("garch", "1", "estimator", status="verified", equation_id=eid,
                         math=math)  # fmt: skip
        cid = ex.component("garch", "1", "estimator", equation_id=eid, math=math)
        src = json.loads(store.db.execute("SELECT source FROM exp_components WHERE id=?",
                                          (cid,)).fetchone()["source"])  # fmt: skip
        assert src["equation"]["status"] == "same_family"
        with pytest.raises(PermissionError, match="two families"):
            ex.set_status(cid, "verified", "flash", "verified on the hidden tests today", math=math)
        math.ingest_page(d, 4, "gemma4-31b", "v", eq)
        math.reconcile(d, 4)
        ex.set_status(cid, "verified", "flash", "verified on the hidden tests today", math=math)
        with pytest.raises(ValueError, match="no transcribed"):
            ex.component("x", "1", "estimator", equation_id="nope", math=math)
    finally:
        store.close()


def test_a_repeated_question_reuses_the_earlier_outcome_without_a_second_escalation(store):
    """D231 (live 11-21, S4): a later attempt re-asking an escalated question gets the
    escalation's interim reading, then Flash's decision; no manager call, no second message to
    Flash. A routine answer is reused the same way; a different question is asked anew."""
    client = FakeClient(json.dumps({"answer": "Use the existing update kind meanwhile.",
                                    "escalate": True, "reason": "an event contract decision"}))
    first = clarify(store, client, "Which event kind should Table.replace emit to listeners?")
    assert first["escalated"] and len(store.inbox("flash")) == 1
    again = FakeClient("must not be called")
    out = clarify(store, again, "S4 open question: which event kind should Table.replace emit "
                                "to Table.on listeners? My reading: update")
    assert not again.seen and out["duplicate_of"] == first["message"]
    assert "not decided yet" in out["text"] and "existing update kind" in out["text"]
    assert len(store.inbox("flash")) == 1
    [child] = store.inbox("flash")
    store.resolve(child["id"], "flash", "resolution",
                  "Emit the existing 'update' kind; KINDS stays unchanged for listeners.")
    out = clarify(store, again, "Which event kind should replace emit for the listeners?")
    assert not again.seen and "decided at the strategic level" in out["text"]
    assert "KINDS stays unchanged" in out["text"]
    routine = FakeClient(json.dumps({"answer": "Raise KeyError, as get(doc_id) callers expect "
                                     "for a missing document.", "escalate": False}))
    clarify(store, routine, "What does replace raise for a missing doc_id?")
    out = clarify(store, again, "For a missing doc_id, what does replace raise?")
    assert not again.seen and "KeyError" in out["text"]
    other = FakeClient(json.dumps({"answer": "Return the doc_id, as insert does.",
                                   "escalate": False}))
    out = clarify(store, other, "What should the return value be?")
    assert other.seen and "duplicate_of" not in out


def test_a_delegation_whose_key_a_finished_package_holds_gets_the_next_free_key(store, tmp_path):
    """D249 (live 11-22): a window lost its only delegation to "package .../spanning-report
    exists" (an abandoned package); a finished package's key is now renamed to the next free
    -vN; a live package keeps its key (and the collision)."""
    from pipeline_agents.strategy.desk import StrategicDesk

    _plan(store)
    store.add_package("vol-m1", "r", "report", "v1")
    store.add_package("vol-m1", "r", "report-v2", "v2")
    store.add_package("vol-m1", "r", "live", "live one")
    store.set_state("packages", "r/report", "abandoned", "superseded")
    store.set_state("packages", "r/report-v2", "rejected", "review")
    store.set_state("packages", "r/live", "evaluating")
    desk = StrategicDesk(store, tmp_path, [], None, tmp_path / "w", "operator", "w1")
    assert desk._free_key({"key": "report", "root": "r"}) == "report-v3"
    assert desk._free_key({"key": "report-v2", "root": "r"}) == "report-v3"
    assert desk._free_key({"key": "live", "root": "r"}) == "live"
    assert desk._free_key({"key": "new", "root": "r"}) == "new"


def test_the_commit_nudge_names_an_unmet_delegation_precondition(store, tmp_path):
    """D250 (live 11-22): a window's only delegate call was refused at its last call because
    find_existing had not been run; the commit nudge now says so while calls are left."""
    from pipeline_agents.strategy.desk import StrategicDesk

    desk = StrategicDesk(store, tmp_path, [], None, tmp_path / "w", "operator", "w1")
    assert "find_existing" in desk.commit_hint()
    desk.checks = ["found"]
    assert desk.commit_hint() == ""
    desk.checks, desk.kind = [], "verify"
    assert desk.commit_hint() == ""


def test_the_commit_nudge_names_open_messages_still_unresolved(store, tmp_path):
    """D252 (live 11-23, window 20261123T000845-sup): Flash acted on messages 44 and 45 and wrote
    'RESOLVED BY ACTION' in its summary, but never called resolve_message: both stayed open. The
    commit nudge now lists the open messages this window has not resolved."""
    from pipeline_agents.strategy.desk import StrategicDesk

    a = store.post("question", "operator", "op", "flash", "idle roots", "body " * 10)
    b = store.post("failure", "platform", "p", "flash", "package rejected", "body " * 10)
    desk = StrategicDesk(store, tmp_path, [], None, tmp_path / "w", "operator", "w1")
    desk.checks = ["found"]
    hint = desk.commit_hint()
    assert f"#{a}" in hint and f"#{b}" in hint and "resolve_message" in hint
    desk.resolved.append(a)
    hint = desk.commit_hint()
    assert f"#{a}" not in hint and f"#{b}" in hint
    desk.resolved.append(b)
    assert desk.commit_hint() == ""
    desk.checks = []
    assert "find_existing" in desk.commit_hint() and "resolve_message" not in desk.commit_hint()


def test_the_answering_manager_sees_the_plan_around_the_item(store, tmp_path):
    """D263 (live 11-23, message 54): the implementer of `expired-module` (scope _expired.py)
    asked whether it may also edit __init__.py for the package export; the plan already gave that
    to the next item, `export-package`, but the manager saw only the task text and escalated the
    question to Flash (message 55)."""
    from pipeline_agents.engineering.objectives import Objectives

    root = tmp_path / "root"
    root.mkdir()
    obj = Objectives(root / "objectives.db")
    obj.create("o", "t")
    obj.add_item("o", "expired-module", "Add _expired.py", "feature",
                 {"objective": "x", "scope": ["src/c/_expired.py"], "checks": ["true"]})
    obj.add_item("o", "export-package", "Export from the package", "feature",
                 {"objective": "y", "scope": ["src/c/__init__.py"], "checks": ["true"]},
                 deps=["expired-module"])
    obj.close()
    text = messages.plan_context(root, "o", "expired-module")
    assert "export-package" in text and "src/c/__init__.py" in text
    assert "THIS ITEM" in text and "after expired-module" in text
    client = FakeClient(json.dumps({"answer": "No: export-package owns src/c/__init__.py.",
                                    "escalate": False}))
    out = messages.clarify(store, client, root=str(root), objective="o", item="expired-module",
                           commit="c", agent="w", task_text="TASK", question="May I edit it?",
                           plan=text)  # fmt: skip
    assert not out["escalated"]
    assert "export-package" in client.seen[0][1]["content"]
    assert "another item" in client.seen[0][0]["content"]  # the system prompt says so
    assert messages.plan_context(tmp_path / "none", "o", "x") == ""
