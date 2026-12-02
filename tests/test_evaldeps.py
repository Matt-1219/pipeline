"""D206: a package is evaluated only after the packages it builds on are verified (live
2026-11-20: four packages whose prerequisites were not on main were reviewed and rejected).
Fakes for every model; real objective stores and run folders."""

import json

from pipeline_agents.engineering import autogen, evaldeps, goalgen
from pipeline_agents.engineering.objectives import Objectives


def _main(tmp_path):
    root = tmp_path / "runs" / "eng-x"
    (root / "goals").mkdir(parents=True)
    (tmp_path / "runs" / "goalgen").mkdir(parents=True)
    return tmp_path, root


def _objective(root, key, state="done"):
    obj = Objectives(root / "objectives.db")
    try:
        obj.create(key, key)
        obj.db.execute("UPDATE objectives SET state=? WHERE key=?", (state, key))
    finally:
        obj.close()


def _p(key, *after):
    return {"key": key, "root": "eng-x", "title": key, "description": key, "after": list(after)}


def test_states_of_prerequisites(tmp_path):
    _, root = _main(tmp_path)
    run = [_p("verdict", "tail", "incr"), _p("incr"), _p("tail")]
    assert evaldeps.check(root, _p("solo"), run, {}) == {"state": "ready"}
    _objective(root, "tail")  # done, no acceptance: verified
    assert evaldeps.check(root, run[0], run, {}) == {"state": "waiting", "waiting": ["incr"]}
    _objective(root, "incr", "active")
    assert evaldeps.check(root, run[0], run, {})["state"] == "waiting"
    obj = Objectives(root / "objectives.db")
    obj.db.execute("UPDATE objectives SET state='done' WHERE key='incr'")
    obj.close()
    assert evaldeps.check(root, run[0], run, {}) == {"state": "ready"}


def test_unknown_failed_and_cyclic_prerequisites_end_without_a_model_call(tmp_path):
    _, root = _main(tmp_path)
    run = [_p("a", "ghost")]
    out = evaldeps.check(root, run[0], run, {})
    assert out["state"] == "blocked" and "ghost is unknown" in out["problems"][0]
    run = [_p("b", "c"), _p("c")]
    out = evaldeps.check(root, run[0], run, {"c": {"stage": "review", "reasons": ["x"]}})
    assert out == {"state": "blocked", "problems": ["prerequisite c is failed"]}
    _objective(root, "gone", "abandoned")
    assert evaldeps.check(root, _p("d", "gone"), [], {})["state"] == "blocked"
    run = [_p("x", "y"), _p("y", "z"), _p("z", "x")]
    out = evaldeps.check(root, run[1], run, {})
    assert out["state"] == "blocked" and out["problems"] == ["dependency cycle: y -> z -> x -> y"]


def test_a_prerequisite_in_the_reserve_or_in_another_run_is_waiting(tmp_path):
    main, root = _main(tmp_path)
    reserve = main / "runs" / "goalgen" / "reserve" / "eng-x"
    reserve.mkdir(parents=True)
    (reserve / "r1.json").write_text("{}")
    assert evaldeps.check(root, _p("d", "r1"), [], {}) == {"state": "waiting",
                                                            "waiting": ["r1"]}
    other = main / "runs" / "goalgen" / "20261120T033030-flash"
    other.mkdir()
    (other / "proposals.json").write_text(json.dumps([_p("earlier")]))
    assert evaldeps.check(root, _p("d", "earlier"), [], {})["state"] == "waiting"
    (other / "record.json").write_text(json.dumps({"earlier": {"stage": "validation"}}))
    assert evaldeps.check(root, _p("d", "earlier"), [], {})["state"] == "blocked"


def _run_folder(main, proposals):
    folder = main / "runs" / "goalgen" / "20261121T010000-flash"
    folder.mkdir(parents=True)
    (folder / "proposals.json").write_text(json.dumps(proposals))
    (folder / autogen.PENDING).write_text("flagged\n")
    return folder


def test_a_waiting_package_is_not_reviewed_and_its_run_is_not_offered_until_ready(
        tmp_path, monkeypatch):
    main, root = _main(tmp_path)
    folder = _run_folder(main, [_p("verdict", "tail")])
    _objective(root, "tail", "active")  # planned, not verified yet
    reviewed = []
    monkeypatch.setattr(goalgen, "screen", lambda *a, **k: [])
    monkeypatch.setattr(goalgen, "review", lambda *a, **k: reviewed.append(a) or {
        "verdict": "reject", "reasons": ["x"]})
    out = goalgen.stage_evaluate(folder, [root], complete=None, client=None, revisions=False)
    assert out == {} and reviewed == []
    assert json.loads((folder / evaldeps.WAITING).read_text()) == {"verdict": ["tail"]}
    assert autogen.pending(main) == []  # nothing to do: windows and evaluators are not held
    obj = Objectives(root / "objectives.db")
    obj.db.execute("UPDATE objectives SET state='done' WHERE key='tail'")
    obj.close()
    assert autogen.pending(main) == [folder]  # its prerequisite verified: evaluate it now
    out = goalgen.stage_evaluate(folder, [root], complete=None, client=None, revisions=False)
    assert out["verdict"]["stage"] == "review" and len(reviewed) == 1
    assert not (folder / evaldeps.WAITING).exists()


def test_evaluate_pending_leaves_a_partly_waiting_run_open(tmp_path, monkeypatch):
    main, root = _main(tmp_path)
    folder = _run_folder(main, [_p("verdict", "tail"), _p("tail")])
    monkeypatch.setattr(goalgen, "screen", lambda *a, **k: [])
    monkeypatch.setattr(goalgen, "revise", lambda *a, **k: None)  # no revision model
    monkeypatch.setattr(goalgen, "review", lambda *a, **k: {"verdict": "reject",
                                                           "reasons": ["vague"]})
    result = autogen.evaluate_pending(main, [root], client=None, complete=None, folder=folder)
    assert result["waiting"] == {"verdict": ["tail"]}
    assert not (folder / autogen.DONE).exists() and (folder / "evaluate.partial.json").exists()
    # its prerequisite was rejected in that evaluation: the run is offered again, and the
    # dependent ends without a review
    assert autogen.pending(main) == [folder]
    result = autogen.evaluate_pending(main, [root], client=None, complete=None, folder=folder)
    assert result["evaluation"]["verdict"]["stage"] == "dependency"
    assert (folder / autogen.DONE).exists()


def test_a_module_a_sibling_creates_is_an_implied_prerequisite():
    """D234 (live 11-21, Flash window 4): hash-chain-log names canonical-digest's module and
    waits on it although Flash left ``after`` empty; the prerequisite naming its consumer by key
    is not an edge back; other roots and modules nobody creates are not edges."""
    from pipeline_agents.engineering.evaldeps import cycles, effective_after, implied_after

    digest = {"key": "canonical-digest", "root": "tinydb", "after": [], "description":
              "Build it standalone; the log (package hash-chain-log) will call it. Requirements: "
              "1. Module tinydb/canonical.py exports canonical_json and content_digest."}
    log = {"key": "hash-chain-log", "root": "tinydb", "after": [], "description":
           "The id function is tinydb/canonical.py content_digest. Requirements: 1. Module "
           "tinydb/log.py exports class Log. It reads tinydb/table.py."}
    other = {"key": "content-memo", "root": "cachetools", "after": [], "description":
             "Requirements: 1. Module src/cachetools/content.py exports content_key; like "
             "tinydb/canonical.py."}
    run = [digest, log, other]
    assert implied_after(log, run) == ["canonical-digest"]
    assert implied_after(digest, run) == [] and implied_after(other, run) == []
    assert effective_after({**log, "after": ["x"]}, run) == ["x", "canonical-digest"]
    assert cycles(run) == {}


def test_an_implied_prerequisite_holds_the_evaluation_and_reaches_the_goal(tmp_path,
                                                                           monkeypatch):
    """D234 at the call site (live 11-21: hash-chain-log, `after` empty, was reviewed before
    canonical-digest existed because stage_evaluate only checked proposals with `after`)."""
    main, root = _main(tmp_path)
    digest = {**_p("digest"), "description": "Requirements: 1. Module eng/canonical.py exports "
                                             "content_digest."}
    log = {**_p("log"), "description": "Its id is eng/canonical.py content_digest. Requirements: "
                                       "1. Module eng/log.py exports Log."}
    folder = _run_folder(main, [log, digest])
    _objective(root, "digest", "active")  # admitted and planned, not verified
    reviewed = []
    monkeypatch.setattr(goalgen, "screen", lambda *a, **k: [])
    monkeypatch.setattr(goalgen, "revise", lambda *a, **k: None)
    monkeypatch.setattr(goalgen, "review", lambda c, p, *a, **k: reviewed.append(p["key"]) or {
        "verdict": "reject", "reasons": ["x"]})
    goalgen.stage_evaluate(folder, [root], complete=None, client=None, revisions=False)
    assert "log" not in reviewed
    assert json.loads((folder / evaldeps.WAITING).read_text()) == {"log": ["digest"]}


def test_a_recorded_goal_that_creates_a_named_module_is_an_implied_prerequisite(tmp_path):
    """D234 across runs (live 11-21, window 5): the creator is an admitted goal of the root,
    not a sibling of the run; the proposal waits on it until it is verified."""
    main, root = _main(tmp_path)
    (root / "goals" / "digest.json").write_text(json.dumps({
        "key": "digest", "description": "1. Module eng/canonical.py exports content_digest."}))
    _objective(root, "digest", "active")
    log = {**_p("log-v2"),
           "description": "Uses eng/canonical.py. 1. Module eng/log.py exports Log."}
    assert evaldeps.implied_by_goals(log, root) == ["digest"]
    assert evaldeps.check(root, log, [log], {}) == {"state": "waiting", "waiting": ["digest"]}
    obj = Objectives(root / "objectives.db")
    obj.db.execute("UPDATE objectives SET state='done' WHERE key='digest'")
    obj.close()
    assert evaldeps.check(root, log, [log], {}) == {"state": "ready"}
    assert evaldeps.implied_by_goals({**log, "key": "digest"}, root) == []  # not itself


def test_new_module_phrasing_also_creates_a_module():
    # window 6 wrote "New module numkit/spanning_ic.py" rather than "Module X exports"
    from pipeline_agents.engineering.evaldeps import implied_after

    ic = {"key": "ic", "root": "eng-x", "after": [],
          "description": "Requirements: 1. New module numkit/spanning_ic.py with ic_summary()."}
    report = {"key": "report", "root": "eng-x", "after": [],
              "description": "Uses numkit/spanning_ic.py. 1. Module numkit/report2.py exports r."}
    assert implied_after(report, [ic, report]) == ["ic"] and implied_after(ic, [ic, report]) == []


def test_backticked_new_modules_and_dotted_references_are_matched():
    """Live 11-22 (window 20261122T170927-sup): record-contract creates "a new module
    `tinydb/contract.py`" and chainlog-contract-append uses `tinydb.contract.RecordContract`."""
    from pipeline_agents.engineering.evaldeps import implied_after

    contract = {"key": "record-contract", "root": "eng-x", "after": [],
                "description": "Feature request: a new module `tinydb/contract.py` with "
                               "RecordContract."}
    append = {"key": "chainlog-contract-append", "root": "eng-x", "after": [], "description":
              "contract must be a `tinydb.contract.RecordContract` instance or None."}
    other = {"key": "chainlog-diagnose", "root": "eng-x", "after": [],
             "description": "ChainLog.diagnose() reports violations of tinydb.chainlog records."}
    run = [contract, append, other]
    assert implied_after(append, run) == ["record-contract"]
    assert implied_after(contract, run) == [] and implied_after(other, run) == []
