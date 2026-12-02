"""D177: automatic generation rounds. The proposer is a scripted model; evaluation is faked
(its stages are covered by test_goalgen); the reserve is real."""

import json
import sys
import time

from test_engineering_session import Scripted
from test_proposer import FakeIndex, FakeLibrary
from test_unattended import Fake, _root

from pipeline_agents.engineering import autogen, goalgen, proposer, supply

DESCRIPTION = ("Feature request: a deflated Sharpe ratio.\n\nRequirements:\n"
               "1. deflated_sharpe(sr, n_trials, T) returns a probability in [0, 1].\n"
               "2. It raises ValueError when n_trials < 1.\n"
               "3. With n_trials = 1 it equals the probabilistic Sharpe ratio at 0.")


def _main(tmp_path):
    main = tmp_path / "main"
    roots = []
    for name, research in (("sel", True), ("tdb", False)):
        root = main / "runs" / name
        (root / "goals").mkdir(parents=True)
        (root / "engineering.json").write_text(json.dumps({"research": research}))
        roots.append(root)
    return main, roots


def test_due_roots_are_those_short_of_supply_lowest_first(tmp_path):
    main, roots = _main(tmp_path)
    depth = {"sel": 0, "tdb": 2}
    assert autogen.due(main, roots, low=1, depth_of=lambda r: depth[r.name]) == [roots[0]]
    assert autogen.due(main, roots, low=3, depth_of=lambda r: depth[r.name]) == roots


def test_a_round_proposes_with_the_library_evaluates_and_reserves_as_automatic(
        tmp_path, monkeypatch):
    main, roots = _main(tmp_path)
    monkeypatch.setattr("pipeline_agents.engineering.driver.config",
                        lambda root: json.loads((root / "engineering.json").read_text()))
    monkeypatch.setattr(proposer, "roots_overview", lambda roots: "## run root sel")
    monkeypatch.setattr(supply, "depth", lambda root: 0)
    proposal = {"key": "deflated-sharpe", "root": "sel", "title": "Add a deflated Sharpe ratio",
                "description": DESCRIPTION, "rationale": "multiple testing", "max_items": 1,
                "sources": [{"passage_id": 2, "quote": "We define the deflated Sharpe ratio "
                             "as the probabilistic Sharpe ratio"}]}
    client = Scripted([[("search_library", {"query": "deflated sharpe"})],
                       [("read_passage", {"passage_id": 2})],
                       [("submit_proposals", {"proposals": [proposal]})]])

    def evaluate(folder, roots_, complete, client_, also_recorded=(), on_staged=None):
        (p,) = json.loads((folder / "proposals.json").read_text())
        assert p["provenance"] == "automatic" and p["screen"] == []
        p = goalgen.with_background(p)
        report = {"visible": "def test_r1(): pass\n", "hidden": "def test_r2(): pass\n",
                  "kept": ["test_r1", "test_r2"], "coverage": "2 of 3"}
        goalgen.atomic_json(folder / "admitted" / f"{p['key']}.json",
                            goalgen.goal_record(p, report, folder.name))
        return {p["key"]: {"stage": "staged", "reserved": str(on_staged(p["key"], p))}}

    monkeypatch.setattr(goalgen, "stage_evaluate", evaluate)

    def desk_factory(session):
        return proposer.ResearchDesk(FakeIndex(), server=object(), library=FakeLibrary(),
                                     session=session)

    out = autogen.round_(main, roots, client, lambda m: "", desk_factory, now=time.time())
    assert out["root"] == "sel" and out["research"] and len(out["reserved"]) == 1
    ((path, goal),) = supply.reserved(main, "sel")
    assert supply.provenance(goal) == "automatic"
    assert goal["generated"]["sources"][0]["doc_id"] == "docA"
    assert "[S1]" in goal["description"]  # the verified background travels with the goal
    assert (main / "runs" / "goalgen" / out["run"] / "auto-round.json").exists()


def test_a_round_with_nothing_due_does_nothing(tmp_path, monkeypatch):
    main, roots = _main(tmp_path)
    monkeypatch.setattr(supply, "depth", lambda root: 5)
    assert autogen.round_(main, roots, None, None, None) == {"state": "not_due"}


def test_the_session_starts_bounded_generation_rounds_for_idle_roots_short_of_supply(
        tmp_path, monkeypatch):
    from pipeline_agents.engineering import monitor, unattended

    monkeypatch.setattr(unattended, "GENERATE_EVERY", 0.2)
    monkeypatch.setattr(autogen, "due", lambda main, roots: list(roots))
    monkeypatch.setattr(monitor, "read_heartbeat", lambda root: {"phase": "idle"})
    roots = [_root(tmp_path, "a")]
    s = Fake(tmp_path, roots, time.time() + 4 * 3600,
             supervisor="import time; time.sleep(2.5)", generate=2)
    s.generator_command = lambda target=None, run=None: [sys.executable, "-c",
                                                         "import time; time.sleep(0.3)"]
    s.run()
    lines = [json.loads(x) for x in (s.dir / "events.jsonl").read_text().splitlines()]
    started = [e for e in lines if e["event"] == "generation_started"]
    assert len(started) == 2 and started[0]["work"] == "root:a"  # bounded by --generate
    assert any(e["event"] == "generation_ended" for e in lines)
    # near the end of the window there is no round
    s2 = Fake(tmp_path, roots, time.time() + 3600, supervisor="import time; time.sleep(1)",
              generate=2)
    s2.run()
    assert "generation_started" not in (s2.dir / "events.jsonl").read_text()


def test_a_flagged_proposal_run_is_evaluated_and_reserved_with_its_provenance(
        tmp_path, monkeypatch):
    main, roots = _main(tmp_path)
    monkeypatch.setattr(supply, "depth", lambda root: 0)
    run = main / "runs" / "goalgen" / "flash-1"
    run.mkdir(parents=True)
    p = {"key": "flash-goal", "root": "tdb", "title": "Add a flash goal to tdb",
         "description": DESCRIPTION, "max_items": 1,
         "proposer": "flash (operator-initiated, repository tools only)"}
    (run / "proposals.json").write_text(json.dumps([p]))
    assert autogen.pending(main) == []
    (run / autogen.PENDING).write_text("")
    assert autogen.pending(main) == [run]

    def evaluate(folder, roots_, complete, client_, also_recorded=(), on_staged=None):
        report = {"visible": "v\n", "hidden": "h\n", "kept": ["a"], "coverage": "3 of 3"}
        goalgen.atomic_json(folder / "admitted" / "flash-goal.json",
                            goalgen.goal_record(p, report, folder.name))
        return {"flash-goal": {"stage": "staged", "reserved": str(on_staged("flash-goal", p))}}

    monkeypatch.setattr(goalgen, "stage_evaluate", evaluate)
    out = autogen.evaluate_pending(main, roots, None, None, run)
    assert out["run"] == "flash-1" and len(out["reserved"]) == 1
    ((path, goal),) = supply.reserved(main, "tdb")
    assert supply.provenance(goal) == "flash-operator"
    assert autogen.pending(main) == []  # done once


def test_the_session_evaluates_flagged_runs_before_proposing(tmp_path, monkeypatch):
    from pipeline_agents.engineering import monitor, unattended

    monkeypatch.setattr(unattended, "GENERATE_EVERY", 0.2)
    roots = [_root(tmp_path, "a")]
    run = tmp_path / "main" / "runs" / "goalgen" / "flash-2"
    monkeypatch.setattr(autogen, "pending", lambda main: [run])
    monkeypatch.setattr(autogen, "due", lambda main, roots: [])
    monkeypatch.setattr(monitor, "read_heartbeat", lambda root: {"phase": "idle"})
    s = Fake(tmp_path, roots, time.time() + 4 * 3600,
             supervisor="import time; time.sleep(1.5)", generate=1)
    given = []
    s.generator_command = lambda target=None, run=None: given.append(run) or [
        sys.executable, "-c", "pass"]
    s.run()
    # D253: evaluations do not spend generate=1; a run still flagged is retried, at most
    # MAX_EVALUATIONS_PER_RUN times in a session
    assert given == ["flash-2"] * unattended.MAX_EVALUATIONS_PER_RUN


def test_generation_yields_to_development(tmp_path, monkeypatch):
    """Backpressure: no round starts while a root is planning; one at most while any works."""
    from pipeline_agents.engineering import monitor, unattended

    monkeypatch.setattr(unattended, "GENERATE_EVERY", 0.2)
    monkeypatch.setattr(autogen, "due", lambda main, roots: list(roots))
    monkeypatch.setattr(autogen, "pending", lambda main: [])
    phase = {"a": "planning goal-x", "b": "idle"}
    monkeypatch.setattr(monitor, "read_heartbeat", lambda root: {"phase": phase[root.name]})
    roots = [_root(tmp_path, "a"), _root(tmp_path, "b")]
    s = Fake(tmp_path, roots, time.time() + 4 * 3600,
             supervisor="import time; time.sleep(1.5)", generate=3)
    s.generator_command = lambda target=None, run=None: [sys.executable, "-c", "pass"]
    s.run()
    assert "generation_started" not in (s.dir / "events.jsonl").read_text()
