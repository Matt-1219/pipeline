"""Strategic windows with scripted model fixtures (no real inference: mocked by design)."""

import json
import time
import types

import pytest
from test_engineering_session import Scripted
from test_strategy import _git_root

from pipeline_agents.strategy import authority, window
from pipeline_agents.strategy import desk as desk_mod
from pipeline_agents.strategy.store import StrategyStore

REQS = ("Feature request: a median helper.\n\nRequirements:\n1. `median(xs)` returns the middle "
        "value of a sorted copy of xs for odd lengths.\n2. For even lengths it returns the mean "
        "of the two middle values; median([1, 3]) == 2.0.\n3. An empty sequence raises "
        "ValueError.")
PLAN = {"scientific_basis": "Robust location estimators are standard building blocks.",
        "architecture": "A new function in pkg/stats.py beside mean (layer 0).",
        "reuse": "pkg.stats.mean for the even case of the median.",
        "completion_criteria": "median and trimmed mean verified by hidden tests.",
        "recovery": "Each package is one goal; a failed one is replanned or deferred."}
INITIATIVE = {"program": {"id": "robust-stats", "title": "Robust statistics",
                          "purpose": "Location and scale estimators robust to outliers."},
              "id": "robust-location", "title": "Robust location", "purpose":
              "Median-based location estimators for the stats module.", "plan": PLAN,
              "roots": ["r"], "milestones": [
                  {"id": "rl-median", "title": "Median", "criteria": "median verified"},
                  {"id": "rl-trimmed", "title": "Trimmed mean", "criteria": "trimmed verified",
                   "depends": ["rl-median"]}]}  # fmt: skip
PACKAGE = {"key": "stats-median", "root": "r", "title": "Median of a numeric sequence",
           "description": REQS, "rationale": "First milestone of robust location.",
           "max_items": 1, "reuse": "pkg.stats.mean (even lengths)",
           "duplication": "find_existing showed only mean; no median exists anywhere."}


@pytest.fixture
def world(tmp_path):
    root, _ = _git_root(tmp_path)
    store = StrategyStore(tmp_path / "strategy.db")
    yield tmp_path, root, store
    store.close()


def research():
    def resolve(source):
        raise ValueError("no passages in this test")

    return types.SimpleNamespace(resolve=resolve, search=lambda *a, **k: [], log=[])


def run(tmp_path, root, store, turns, initiator="operator"):
    client = Scripted(turns)
    rec = window.run_window(tmp_path, [root], initiator, "test", client=client,
                            research=research(), store=store,
                            windows=tmp_path / "windows")  # fmt: skip
    return rec, client


def test_a_window_syncs_memory_defines_an_initiative_and_delegates_through_the_pipeline(world):
    tmp_path, root, store = world
    rec, client = run(tmp_path, root, store, [
        [("plans", {})],
        [("delegate", {"milestone": "x", "packages": [PACKAGE]})],  # refused: no check yet
        [("find_existing", {"description": "median of a numeric sequence", "names": ["median"]})],
        [("define_initiative", INITIATIVE)],
        [("delegate", {"milestone": "rl-median", "packages": [PACKAGE]})],
        [("read_directive", {"section": "IV"})],
        [("finish", {"summary": "Defined robust location; delegated the median package.",
                     "next_step": "When the median is verified, delegate the trimmed mean."})],
    ])
    assert rec["state"] == "finished" and rec["packages"] == ["r/stats-median"]
    # the registry was synced before the model's first turn
    assert rec["changes"]["snapshots"][0]["modules"] == 2
    first = client.prompts[0]
    assert first[0]["content"].startswith("You are the strategic planner")  # core mode prompt
    assert "pkg/stats.py" not in first[1]["content"] or "modules" in first[1]["content"]
    refused = [m for m in client.prompts[2] if m.get("role") == "tool"][-1]["content"]
    assert "REFUSED" in refused and "Section IV" in refused
    run_dir = tmp_path / "runs" / "goalgen" / rec["goalgen_run"]
    proposals = json.loads((run_dir / "proposals.json").read_text())
    assert proposals[0]["proposer"] == "flash (strategic window, operator-initiated)"
    assert proposals[0]["strategy"] == {"initiative": "robust-location", "milestone": "rl-median",
                                        "package": "r/stats-median", "window": rec["window"]}
    assert (run_dir / "evaluate.pending").exists()
    assert store.packages("rl-median")[0]["status"] == "evaluating"  # synced after the session
    assert [m["id"] for m in store.ready_milestones()] == []  # median in flight, trimmed waits
    prompt = json.loads((tmp_path / "windows" / rec["window"] / "prompt.json").read_text())
    assert prompt["mode"] == "core" and prompt["reads"] == ["IV"]
    assert store.decisions("window:")[0]["decided_by"].startswith("flash (strategic window")


def test_a_package_that_duplicates_an_existing_symbol_is_refused_unless_justified(world):
    tmp_path, root, store = world
    dup = dict(PACKAGE, key="stats-mean2", title="Add `mean` to the stats module",
               duplication="it seemed missing to me when I looked")
    alt = dict(dup, key="stats-mean-kahan", title="Compensated `mean` for the stats module",
               alternative_of="pkg/stats.py::mean",
               alternative_reason="an independent Kahan-summed mean to benchmark accuracy")
    rec, client = run(tmp_path, root, store, [
        [("find_existing", {"description": "arithmetic mean of a sequence",
                            "names": ["mean"]})],
        [("define_initiative", INITIATIVE)],
        [("delegate", {"milestone": "rl-median", "packages": [dup]})],
        [("delegate", {"milestone": "rl-median", "packages": [alt]})],
        [("finish", {"summary": "Recorded a Kahan mean as an intentional alternative.",
                     "next_step": "Compare the two means on ill-conditioned data."})],
    ])
    tool_texts = [m["content"] for p in client.prompts for m in p if m.get("role") == "tool"]
    assert any("already exists under that name" in t for t in tool_texts)
    assert rec["packages"] == ["r/stats-mean-kahan"]
    assert store.alternatives("r")[0]["reason"].startswith("an independent Kahan")


def test_supervisor_windows_need_a_recorded_unexpired_authorization_with_a_cap(world, monkeypatch):
    tmp_path, root, store = world
    auth = tmp_path / "authorization.json"
    monkeypatch.setattr(authority, "AUTHORIZATION", auth)
    monkeypatch.setattr(authority, "WINDOWS", tmp_path / "windows")
    finish = [[("finish", {"summary": "Nothing to decide in this test window at all.",
                           "next_step": "Wait for the next trigger of the supervisor."})]]
    with pytest.raises(PermissionError, match="no supervisor authorization"):
        run(tmp_path, root, store, finish, "supervisor")
    now = time.time()
    auth.write_text(json.dumps({"initiator": "supervisor", "granted_by": "user", "quote":
                                "Implement or extend an authorized strategic invocation "
                                "mechanism", "recorded_by": "test", "recorded": now,
                                "until": now + 3600, "max_windows": 1}))  # fmt: skip
    rec, _ = run(tmp_path, root, store, finish, "supervisor")
    assert rec["state"] == "finished"
    with pytest.raises(PermissionError, match="windows are used"):
        run(tmp_path, root, store, finish, "supervisor")
    assert authority.problem("supervisor", count=False) is None  # the runtime's own check
    assert "not authorized" in authority.problem("scheduler")
    assert authority.problem("supervisor", now=now + 7200, count=False) == \
        "the supervisor authorization has expired"


def test_flash_resolves_messages_with_one_of_the_six_outcomes(world):
    tmp_path, root, store = world
    mid = store.post("disagreement", "manager", "plan reviewer vs planner", "flash",
                     "r/x: plan not approved", "they disagree on the tolerance",
                     root="r", objective="x")  # fmt: skip
    esc = store.post("assistance_request", "manager", "platform", "flash", "r/y parked",
                     "needs a decision", root="r", objective="y")  # fmt: skip
    rec, client = run(tmp_path, root, store, [
        [("resolve_message", {"id": mid, "outcome": "victory", "resolution": "x" * 50})],
        [("resolve_message", {"id": mid, "outcome": "deferral", "resolution":
                              "Deferred: the conventions block settles tolerances; replan "
                              "after it is applied to this goal."})],
        [("resolve_message", {"id": esc, "outcome": "escalation", "resolution":
                              "The wording of requirement 2 is the operator's to change."})],
        [("finish", {"summary": "Deferred one disagreement and escalated one parking.",
                     "next_step": "Review the operator's decision in the next window."})],
    ])
    assert store.message(mid)["status"] == "deferred"
    assert store.message(esc)["status"] == "escalated"
    assert store.inbox("operator")[0]["parent"] == esc
    assert rec["resolved"] == [mid, esc]


def test_try_code_runs_flash_reference_code_in_the_sandbox_and_records_it(world, monkeypatch):
    tmp_path, root, store = world

    from pipeline_agents.engineering.testrun import TestReport

    def Report():  # noqa: N802 - the real report type, so its interface cannot drift
        return TestReport(ok=True, outcomes={"t1": "pass", "t2": "pass", "t3": "pass"})

    seen = {}

    class Service:
        def run(self, commit, overlay, files):
            seen.update(overlay=overlay, files=files)
            return Report()

    monkeypatch.setattr("pipeline_agents.engineering.driver.service", lambda root: Service())
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    out = d._try_code({"root": "r", "files": {"pkg/stats.py": "def median(xs):\n    return 1\n"},
                       "tests": "def test_m():\n    assert True\n"})
    assert "pass': 3" in out.text and len(d.tries) == 1
    assert seen["files"][0] == "tests/test_flash_reference.py"
    bad = d._try_code({"root": "r", "files": {"tests/test_x.py": "x"}, "tests": "nothing"})
    assert bad.error and "`tests` argument" in bad.text


def test_equation_pages_flash_reads_are_queued_for_extraction_by_priority(world):
    tmp_path, root, store = world
    research = types.SimpleNamespace(
        read=lambda pid: ({"passage_id": pid, "doc_id": "d1", "page": 4,
                           "has_equation": pid != 9}, "text"), resolve=lambda s: None)
    desk_mod.StrategicDesk(store, tmp_path, [root], research, tmp_path / "w")
    research.read(1)
    research.read(2)  # same page again
    research.read(9)  # no equation: not queued
    queue = store.equation_queue()
    assert [(q["doc_id"], q["page"], q["reads"]) for q in queue] == [("d1", 4, 2)]


def test_the_research_desk_searches_hand_verified_equations_first(monkeypatch):
    from pipeline_agents.engineering import proposer

    monkeypatch.setattr(proposer, "hand_verified", lambda q, k=5: [
        {"doc_id": "abc", "page": 4, "status": "hand_verified", "latex": "h_t", "overlap": 1.0,
         "name": "Bollerslev (1986)"}])
    desk = proposer.ResearchDesk(index=None, store=None)
    found = desk.equations("GARCH variance")
    assert found[0]["status"] == "hand_verified"


def test_research_packages_need_a_read_paper_citation(world, monkeypatch):
    tmp_path, root, store = world
    monkeypatch.setattr(desk_mod, "CODE_CORPUS", "code-corpus")  # research.code_corpus
    cfg = json.loads((root / "engineering.json").read_text())
    (root / "engineering.json").write_text(json.dumps({**cfg, "research": True}))
    cites = {"excerpt": {"passage_id": 1, "read": False, "path": "papers/a.pdf"},
             "code": {"passage_id": 2, "read": True,
                      "path": "Supplementary/code-corpus/x.ipynb"},
             "paper": {"passage_id": 3, "read": True, "path": "papers/b.pdf"}}
    research = types.SimpleNamespace(resolve=lambda s: dict(cites[s["quote"]], quote=s["quote"]),
                                     read=lambda pid: (None, ""))
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research, tmp_path / "w")
    d.checks.append({"query": "x"})
    d._define_initiative(INITIATIVE)
    for quotes, ok in ((["excerpt"], False), (["code", "excerpt"], False), (["paper"], True)):
        pkg = dict(PACKAGE, key=f"stats-median-{len(quotes)}{int(ok)}",
                   sources=[{"passage_id": 0, "quote": q} for q in quotes])
        out = d._delegate({"milestone": "rl-median", "packages": [pkg]})
        assert out.error != ok, out.text


def test_package_detail_shows_the_review_findings_and_revisions(world):
    tmp_path, root, store = world
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    d.checks.append({"query": "x"})
    d._define_initiative(INITIATIVE)
    d._delegate({"milestone": "rl-median", "packages": [PACKAGE]})
    run = d.run
    (run / "review").mkdir(exist_ok=True)
    (run / "review" / "stats-median.revision-1.json").write_text(json.dumps(
        {"description": "Feature request: revised median"}))
    (run / "record.json").write_text(json.dumps({"stats-median": {
        "stage": "review", "revisions": 1, "reasons": ["NaN handling is unspecified"]}}))
    out = d._package_detail({"id": "r/stats-median"})
    assert "NaN handling is unspecified" in out.text and "revised median" in out.text
    assert "package_detail" in [t.name for t in d.tools()]


def test_resolving_a_request_about_a_label_records_it_without_a_resume(world):
    tmp_path, root, store = world
    mid = store.post("assistance_request", "operator", "op", "flash", "experiment follow-up",
                     "needs a decision", root="r", objective="range-vol-discrete-bias")
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    out = d._resolve({"id": mid, "outcome": "revised_plan",
                      "resolution": "Delegated package r/x answers it with a derived correction."})
    assert not out.error, out.text
    assert store.message(mid)["status"] == "resolved"


def test_a_re_specified_package_supersedes_the_rejected_one(world):
    tmp_path, root, store = world
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    d.checks.append({"query": "x"})
    d._define_initiative(INITIATIVE)
    d._delegate({"milestone": "rl-median", "packages": [PACKAGE]})
    store.set_state("packages", "r/stats-median", "rejected", "review: vague")
    v2 = dict(PACKAGE, key="stats-median-v2", title="Median of a numeric sequence, v2",
              supersedes=["r/stats-median"])
    assert not d._delegate({"milestone": "rl-median", "packages": [v2]}).error
    assert store.packages("rl-median")[0]["status"] == "abandoned"


def test_try_code_decodes_double_encoded_source_and_reports_runs_with_no_tests(world,
                                                                               monkeypatch):
    from pipeline_agents.engineering.testrun import TestReport

    tmp_path, root, store = world
    seen = {}

    class Service:
        def run(self, commit, overlay, files):
            seen.update(overlay)
            ok = "def test_" in overlay["tests/test_flash_reference.py"].splitlines()[0] or \
                overlay["tests/test_flash_reference.py"].startswith("def test")
            return TestReport(ok=True, outcomes={"t": "pass"} if ok else {}, output="no tests")

    monkeypatch.setattr("pipeline_agents.engineering.driver.service", lambda root: Service())
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    encoded = json.dumps("def test_a():\n    assert True\n")
    out = d._try_code({"root": "r", "files": {"pkg/x.py": "X = 1\n"}, "tests": encoded})
    assert seen["tests/test_flash_reference.py"].startswith("def test_a():\n")
    assert not out.error
    out = d._try_code({"root": "r", "files": {"pkg/x.py": "X = 1\n"},
                       "tests": "x = 1  # def test nothing"})
    assert out.error and "no test ran" in out.text


def test_a_reference_try_named_in_a_sentence_is_accepted(world):
    tmp_path, root, store = world
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    d.tries["c8eb3181"] = {"root": "r", "files": {"pkg/x.py": "X = 1"}, "counts": {"pass": 1}}
    assert d._try_id("try c8eb3181 on r main abc (my reference)") == "c8eb3181"
    assert d._try_id("c8eb3181") == "c8eb3181" and d._try_id("") is None
    assert d._try_id("unknown") == "unknown"


def test_try_code_iterates_from_a_base_try_sending_only_changes(world, monkeypatch):
    from pipeline_agents.engineering.testrun import TestReport

    tmp_path, root, store = world
    seen = []

    class Service:
        def run(self, commit, overlay, files):
            seen.append(dict(overlay))
            return TestReport(ok=True, outcomes={"t": "pass"})

    monkeypatch.setattr("pipeline_agents.engineering.driver.service", lambda root: Service())
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    d._try_code({"root": "r", "files": {"pkg/a.py": "A = 1\n", "pkg/b.py": "B = 1\n"},
                 "tests": "def test_a():\n    assert True\n"})
    first = list(d.tries)[0]
    out = d._try_code({"base_try": first, "files": {"pkg/b.py": "B = 2\n"}})
    assert not out.error, out.text
    assert seen[1]["pkg/a.py"] == "A = 1\n" and seen[1]["pkg/b.py"] == "B = 2\n"
    assert seen[1]["tests/test_flash_reference.py"].startswith("def test_a")


def test_resolve_message_on_an_empty_inbox_says_there_is_nothing_to_resolve(world):
    """D196 (live 2026-11-19, study window 2: ids 0 and 1 tried on an empty inbox)."""
    tmp_path, root, store = world
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    r = d._resolve({"id": 0, "outcome": "deferral", "resolution": "x" * 50})
    assert r.error and "inbox is empty" in r.text and "no resolve_message" in r.text
    mid = store.post("disagreement", "manager", "panel", "flash", "r/x: disagree", "body",
                     root="r", objective="x")  # fmt: skip
    r = d._resolve({"id": mid + 7, "outcome": "deferral", "resolution": "x" * 50})
    assert r.error and f"#{mid}" in r.text
    # validation unchanged: a short resolution is still refused
    assert d._resolve({"id": mid, "outcome": "deferral", "resolution": "short"}).error


def test_a_study_window_commits_with_explain_and_keeps_explain_in_its_last_quarter():
    """D196: the research kind's commit tool is explain; strategic windows are unchanged."""
    lim = window.limits_for(32768, "research")
    assert lim.commit_tools == ("explain",)
    assert "read_page" in lim.commit_offer and "delegate" not in lim.commit_offer
    assert window.limits_for(32768).commit_tools == ("delegate", "define_initiative",
                                                     "resolve_message")
    assert window.limits_for(32768).context_tokens == lim.context_tokens == 26000


def test_a_window_records_its_context_preflight_and_refuses_an_oversized_fixed_prompt():
    """D198: sizes are recorded; a fixed part over 80% of the budget is refused, not cut."""
    from pipeline_agents.engineering.toolloop import Limits

    ok = window.preflight("s" * 3200, [], "t" * 3200, Limits(context_tokens=26000))
    assert ok["problem"] is None and ok["fixed_tokens_est"] == 2000 and not ok["tight"]
    tight = window.preflight("s" * 64000, [], "t", Limits(context_tokens=30000))
    assert tight["tight"] and tight["problem"] is None
    bad = window.preflight("s" * 80000, [], "t", Limits(context_tokens=26000))
    assert "never the master prompt" in bad["problem"]


def test_a_nine_day_grant_is_accepted_and_its_daily_window_cap_holds(tmp_path, monkeypatch):
    # D209: the user's campaign grant (2026-11-20 to 2026-11-29) is one record of nine days with
    # a cap per 24 hours; a record longer than MAX_DAYS is still refused
    auth = tmp_path / "authorization.json"
    windows = tmp_path / "windows"
    monkeypatch.setattr(authority, "AUTHORIZATION", auth)
    monkeypatch.setattr(authority, "WINDOWS", windows)
    now = time.time()
    rec = {"initiator": "supervisor", "granted_by": "user", "quote": "Begin the autonomous "
           "Pipeline "
           "Development Loop campaign now (directive of 2026-11-20)", "recorded_by": "test",
           "recorded": now - 3600, "until": now + 9 * 86400 - 3600, "max_windows": 90,
           "max_windows_per_day": 2}  # fmt: skip
    auth.write_text(json.dumps(rec))
    assert authority.problem("supervisor", now=now) is None
    for i, age in enumerate((3000, 1000)):  # two windows within the last 24 hours
        (windows / f"w{i}").mkdir(parents=True)
        (windows / f"w{i}" / "window.json").write_text(json.dumps(
            {"initiator": "supervisor", "started": now - age}))
    assert "2 windows per 24 hours" in authority.problem("supervisor", now=now)
    assert authority.problem("supervisor", now=now + 86400) is None  # a day later
    assert authority.problem("supervisor", now=now, count=False) is None
    rec["until"] = rec["recorded"] + 11 * 86400
    auth.write_text(json.dumps(rec))
    assert "exceeds 10 days" in authority.problem("supervisor", now=now)


def test_a_verification_window_commits_with_answers_and_keeps_reading():
    """D243 (live 11-22, job 37): the strategic commit phase refused answer_question and
    read_source in a verification window, so no answer was recorded."""
    from pipeline_agents.strategy.window import limits_for

    v = limits_for(32768, "verify")
    assert v.commit_tools == ("answer_question",) and v.max_steps >= 44
    assert {"read_source", "search_code", "search_library", "read_passage"} <= set(v.commit_offer)
    s = limits_for(32768, "strategic")
    assert "delegate" in s.commit_tools and s.max_steps == 28


def test_the_briefing_states_the_limits_of_the_windows_kind(monkeypatch):
    """D257 (live 11-23, job 46): a verification window ran with 60 calls but its deployment
    facts said "at most 28 tool calls"; Flash planned to that, wrote "28 of 28 used" and ran
    out of calls with 6 of 11 questions unanswered (5 of 5 recorded answers correct)."""
    from pipeline_agents.engineering import driver
    from pipeline_agents.strategy import window

    monkeypatch.setattr(driver, "engineering_topology", lambda: [])
    verify = window.limits_for(32768, "verify")
    assert verify.max_steps >= 110  # about ten calls per question of an 11-question set
    text = window.deployment_facts([], 32768, "operator", "verify")
    assert f"at most {verify.max_steps} tool calls" in text
    assert "at most 28 tool calls" in window.deployment_facts([], 32768, "supervisor",
                                                             "strategic")


def test_a_revised_plan_for_a_finished_objective_needs_a_delegation_in_the_window(world):
    """D260 (live 11-23, window 20261123T084035-sup): Flash resolved message 50 (exercise E3's
    rejected plan, objective failed) as revised_plan, "replaced by two packages" on numkit; both
    delegations had been refused, so no package existed and the record said otherwise."""
    tmp_path, root, store = world
    if not (root / "engineering.json").exists():
        (root / "engineering.json").write_text("{}")
    (root / "goals").mkdir(exist_ok=True)
    (root / "goals" / "e3.json").write_text(json.dumps({"key": "e3"}))
    (root / "plans" / "e3").mkdir(parents=True, exist_ok=True)
    (root / "plans" / "e3" / "outcome.json").write_text(json.dumps(
        {"approved": False, "reason": "the reviewer rejected the last plan"}))
    mid = store.post("disagreement", "manager", "plan reviewer vs planner", "flash",
                     "e3: plan not approved", "body " * 10, root=root.name, objective="e3")
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    text = "Replaced by two packages shape-stats and level-stats on this root, split as planned."
    out = d._resolve({"id": mid, "outcome": "revised_plan", "resolution": text})
    assert out.error and "nothing was delegated" in out.text
    assert store.message(mid)["status"] == "open"
    d.packages.append(f"{root.name}/shape-stats")  # a delegation for the root in this window
    out = d._resolve({"id": mid, "outcome": "revised_plan", "resolution": text})
    assert not out.error, out.text


def test_flash_withdraws_a_package_in_evaluation_and_evaluation_skips_it(world, monkeypatch):
    """D262 (live 11-23, message 52): Flash resolved "withdraw both" for two packages in the goal
    pipeline but had no tool to do it; the packages stayed `evaluating` and would have been
    evaluated, admitted and planned. withdraw_package records the withdrawal in the run (under its
    evaluation lock, so evaluation skips it) and in the strategy store."""
    from pipeline_agents.engineering import goalgen

    tmp_path, root, store = world
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    d.checks.append({"query": "x"})
    d._define_initiative(INITIATIVE)
    assert not d._delegate({"milestone": "rl-median", "packages": [PACKAGE]}).error
    pid = f"{root.name}/{PACKAGE['key']}"
    assert store.rows("packages", "id=?", (pid,))[0]["status"] in ("proposed", "evaluating")
    run = d.run
    out = d._withdraw_package({"id": pid, "reason": "short"})
    assert out.error  # a reason is required
    reason = "A duplicate of an objective already integrated on main (Section IV)."
    out = d._withdraw_package({"id": pid, "reason": reason})
    assert not out.error, out.text
    assert store.rows("packages", "id=?", (pid,))[0]["status"] == "abandoned"
    record = json.loads((run / "record.json").read_text())
    assert record[PACKAGE["key"]]["stage"] == "withdrawn"
    evaluated = goalgen.stage_evaluate(run, [root], None, None)
    assert evaluated == {PACKAGE["key"]: record[PACKAGE["key"]]}  # skipped, nothing evaluated
    again = d._withdraw_package({"id": pid, "reason": reason})
    assert again.error and "abandoned" in again.text
    assert "withdraw_package" in [t.name for t in d.tools()]


def test_a_revised_plan_for_a_rejected_package_also_needs_a_delegation(world):
    """D260 amendment (live 11-23, message 56): Flash resolved the rejection of package
    required-if as revised_plan, "replaced by required-gate", then ran out of calls; nothing
    was delegated. The package was never a goal, so the goal-queue check did not apply."""
    tmp_path, root, store = world
    d = desk_mod.StrategicDesk(store, tmp_path, [root], research(), tmp_path / "w")
    d.checks.append({"query": "x"})
    d._define_initiative(INITIATIVE)
    assert not d._delegate({"milestone": "rl-median", "packages": [PACKAGE]}).error
    pid = f"{root.name}/{PACKAGE['key']}"
    store.set_state("packages", pid, "rejected", "review: vague")
    mid = store.post("failure", "platform", "platform", "flash", f"package {pid} rejected",
                     "body " * 10, root=root.name, objective=PACKAGE["key"])
    d.packages.clear()  # this window delegated nothing yet
    text = "Replaced by a re-specified package that fixes every open choice, pinned by a run."
    out = d._resolve({"id": mid, "outcome": "revised_plan", "resolution": text})
    assert out.error and "nothing was delegated" in out.text
    assert not d._resolve({"id": mid, "outcome": "deferral", "resolution": text}).error
