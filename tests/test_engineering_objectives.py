"""Durable objectives, generated repair tasks and localization (ADR-044)."""

import ast

import pytest
from test_engineering_graph import TREE, M, P, R

from pipeline_agents.engineering.codegraph import build, sid
from pipeline_agents.engineering.localize import Localizer, subwords, terms, trace_frames
from pipeline_agents.engineering.objectives import Objectives, scopes_overlap
from pipeline_agents.engineering.taskgen import candidates, draw, reached_functions
from pipeline_agents.repository import create_repository, git
from pipeline_agents.scheduler import Scheduler

CHECKS = "import unittest\n\n\nclass A(unittest.TestCase):\n    def test_a(self):\n        pass\n"


def spec(scope, text="do it"):
    return {"objective": text, "scope": list(scope), "checks": CHECKS, "tier": "manager"}


def test_items_become_ready_only_after_their_prerequisites_integrate(tmp_path):
    obj = Objectives(tmp_path / "objectives.db")
    obj.create("pricing", "Rework pricing", "Make discounts explicit.")
    assert obj.add_item("pricing", "model", "Add a Discount type", "feature",
                        spec(["src/shop/models.py"])) == []
    obj.add_item("pricing", "use", "Use it in total()", "refactor",
                 spec(["src/shop/pricing.py"]), deps=["model"])
    obj.add_item("pricing", "report", "Show it in reports", "feature",
                 spec(["src/shop/report.py"]), deps=["use"])
    assert [i["key"] for i in obj.ready("pricing")] == ["model"]
    with pytest.raises(KeyError):  # a prerequisite must exist: the graph cannot cycle
        obj.add_item("pricing", "x", "x", "feature", spec(["a.py"]), deps=["missing"])
    with pytest.raises(ValueError):
        obj.add_item("pricing", "model", "Add a Discount type", "feature", spec(["other.py"]))
    obj._set("model", "integrated", {"attempts": 1})
    assert [i["key"] for i in obj.ready("pricing")] == ["use"]
    # a blocked prerequisite blocks what depends on it, transitively, and is explained
    obj._set("use", "blocked", {"feedback": "tests failed three times"})
    assert obj.ready("pricing") == [] and obj.item("report")["state"] == "blocked"
    brief = obj.brief("pricing")
    assert "[blocked] use" in brief and "tests failed three times" in brief
    assert "after use" in brief and "1 integrated" in brief
    obj.close()
    # everything above survives a restart
    again = Objectives(tmp_path / "objectives.db")
    assert again.status("pricing")["counts"] == {"integrated": 1, "blocked": 2}
    again.close()


def test_overlapping_unordered_items_are_reported_and_ordered_ones_are_not(tmp_path):
    obj = Objectives(tmp_path / "o.db")
    obj.create("o", "t")
    obj.add_item("o", "a", "first", "feature", spec(["src/shop/"]))
    assert obj.add_item("o", "b", "second", "feature", spec(["src/shop/pricing.py"])) == ["a"]
    # the same files, but explicitly ordered: not a conflict
    assert obj.add_item("o", "c", "third", "refactor", spec(["src/shop/pricing.py"]),
                        deps=["b"]) == ["a"]
    assert obj.overlaps("b") == ["a"]
    assert scopes_overlap(["src/a.py"], ["src/"]) and not scopes_overlap(["src/a.py"],
                                                                         ["src/ab.py"])
    obj.close()


def test_dispatch_and_sync_bridge_the_scheduler_idempotently(tmp_path):
    repo = create_repository(tmp_path / "project", dict(TREE))
    sched = Scheduler(tmp_path / "runtime", repo, lambda *a: None, lambda: None, poll=0.02,
                      health=lambda: (True, "fixture"))  # fmt: skip
    obj = Objectives(tmp_path / "o.db")
    obj.create("o", "t")
    obj.add_item("o", "first", "first", "feature", spec(["src/shop/models.py"]))
    obj.add_item("o", "second", "second", "feature", spec(["src/shop/pricing.py"]),
                 deps=["first"])
    assert obj.dispatch("o", sched) == ["first"]
    assert obj.dispatch("o", sched) == []  # nothing new is ready; nothing is duplicated
    assert [t["key"] for t in sched.store.tasks()] == ["first"]
    route = sched.route(sched.store.task("first")["id"])
    assert route["tier"] == "manager" and '"engineering"' in route["assignment"]
    assert obj.sync("o", sched.store, repo) == []  # still running
    sched.store.db.execute("UPDATE tasks SET state='integrated' WHERE key='first'")
    assert obj.sync("o", sched.store, repo) == ["first"]
    status = obj.status("o")
    assert status["ready"] == ["second"] and status["state"] == "active"
    assert status["checkpoints"][0]["commit_id"] == git(repo, "rev-parse", "refs/heads/main")
    assert obj.dispatch("o", sched) == ["second"]
    sched.store.db.execute("UPDATE tasks SET state='integrated' WHERE key='second'")
    obj.sync("o", sched.store, repo)
    assert obj.objective("o")["state"] == "done"
    obj.decide("o", "Discounts are fractions, not percentages", "matches total()'s contract")
    assert "Discounts are fractions" in obj.brief("o")
    obj.close()
    sched.close()


def test_mutations_differ_by_one_token_and_stay_valid_python():
    source = TREE[P]
    graph = build(TREE)
    total = graph.symbols[sid(P, "total")]
    found = list(candidates(source, total.line, total.end))
    kinds = {k for k, *_ in found}
    assert {"arithmetic", "constant"} <= kinds
    for _kind, line, before, after, mutated in found:
        ast.parse(mutated)
        old, new = source.split("\n"), mutated.split("\n")
        assert len(old) == len(new)
        changed = [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]
        assert changed == [line - 1] and before != after
    # only functions that tests reach are candidates; the draw is reproducible
    reached = reached_functions(graph)
    assert sid(P, "total") in reached and reached[sid(P, "total")][0] == "tests/test_pricing.py"
    assert sid(M, "AuditedLedger.add") not in reached
    first = [(m.path, m.line, m.after) for m, _ in draw(graph, TREE, seed=3, count=3)]
    assert first == [(m.path, m.line, m.after) for m, _ in draw(graph, TREE, seed=3, count=3)]
    assert len({path for path, _, _ in first}) == len(first)  # one per file


def test_localization_combines_mentions_traceback_and_test_reach():
    graph = build(TREE)
    loc = Localizer(graph, TREE)
    assert subwords("ContextTooLarge") == ["context", "too", "large"]
    assert "subtotal" in terms("Ledger.subtotal() returns the wrong total")
    trace = ('Traceback (most recent call last):\n'
             '  File "/workspace/tests/test_pricing.py", line 12, in test_total\n'
             '  File "/workspace/src/shop/pricing.py", line 14, in total\n'
             '  File "/workspace/src/shop/models.py", line 19, in subtotal\n'
             'TypeError: unsupported operand\n')
    assert trace_frames(trace, graph.facts) == [("tests/test_pricing.py", 12), (P, 14), (M, 19)]
    ranked = loc.rank("test_total fails with a TypeError", (
        "tests/test_pricing.py::PricingTests::test_total",), trace)
    ids = [x.id for x in ranked]
    # the two production frames lead: the innermost one and the tested function calling it
    assert set(ids[:2]) == {sid(M, "Ledger.subtotal"), sid(P, "total")}
    assert all("in the failure traceback" in x.reasons for x in ranked[:2])
    assert all(not i.startswith("tests/") for i in ids)
    # a request that names a symbol finds it without any failure evidence
    named = loc.rank("Report.line should show the tax rate as a percentage")
    assert named[0].id == sid(R, "Report.line") and "named in the request" in named[0].reasons
    assert loc.files_ranked(named)[0][0] == R
    assert sid(R, "Report.line") in loc.render(named)
    assert loc.rank("") == []


def test_driver_plans_dispatches_syncs_and_reports_from_durable_records(tmp_path, monkeypatch):
    import json

    from pipeline_agents.engineering import driver
    from pipeline_agents.engineering.taskgen import SENTINEL
    from pipeline_agents.engineering.testrun import require_header

    source = create_repository(tmp_path / "source", dict(TREE))
    root = tmp_path / "run"
    cfg = driver.init(root, source, "refs/heads/main",
                      {"profile": {"style": "unittest", "image": "unused"}})
    assert cfg["commit"] == git(root / "repo.git", "rev-parse", "refs/heads/main")
    with pytest.raises(FileExistsError):
        driver.init(root, source)
    failing = "tests/test_pricing.py::PricingTests::test_total"
    task = {"key": "repair-01", "objective": "fix it", "scope": [P], "rank": 1, "file_rank": 1,
            "checks": require_header([failing]) + SENTINEL, "fail_to_pass": [failing],
            "test_files": ["tests/test_pricing.py"],
            "record": {"failing_tests": [failing], "targets": ["tests/test_pricing.py"]},
            "mutation": {"path": P, "line": 14, "before": "+", "after": "-"}}
    (root / "tasks.json").write_text(json.dumps({"seed": 5, "tasks": [task]}))
    monkeypatch.setattr(driver, "factories", lambda root, cfg=None: (lambda *a: None,
                                                                     lambda: None))
    assert driver.submit(root) == ["repair-01"]
    assert driver.submit(root) == []  # already dispatched: nothing is created twice
    status = driver.sync(root)
    assert status["counts"] == {"submitted": 1} and status["key"] == "repair-seed-5"
    report = driver.report(root)
    assert report["tasks"] == 1 and report["rows"][0]["in_scope"] is True
    assert report["rows"][0]["state"] == "ready" and report["rows"][0]["symbol_rank"] == 1


def test_backlog_objective_is_adopted_with_its_dependencies_and_hidden_checks(tmp_path):
    from pipeline_agents.context_pack import HIDDEN_MARKER, visible_checks
    from pipeline_agents.engineering.backlog import OBJECTIVES, adopt

    obj = Objectives(tmp_path / "o.db")
    overlaps = adopt(obj, "edit-occurrence")
    assert adopt(obj, "edit-occurrence") == overlaps  # idempotent, decisions not duplicated
    status = obj.status("edit-occurrence")
    assert status["ready"] == ["occurrence-edits"]  # the chain starts at its first item
    assert [i["deps"] for i in status["items"]] == [[], ["occurrence-edits"],
                                                    ["occurrence-workspace"]]
    assert obj.brief("edit-occurrence").count("why:") == 2
    for item in OBJECTIVES["edit-occurrence"]["items"]:
        ast.parse(item["checks"])  # valid Python as a whole
        shown = visible_checks(item["checks"])
        assert HIDDEN_MARKER in item["checks"] and HIDDEN_MARKER not in shown
        assert shown.count("def test_") == 1  # one visible example; the rest is holdout
        assert item["checks"].count("def test_") >= 5
    obj.close()


def test_integrator_registry_reads_python_only_on_a_large_repository(tmp_path, monkeypatch):
    # Found live (run eng-1112-a): after main had moved, the integrator's symbol re-index
    # read every .json and .md file of a 93 MB repository and exceeded the orchestration
    # bound, leaving a prepared receipt. The registry needs Python files only.
    from pipeline_agents import repository
    from pipeline_agents.repository import main_tree

    files = dict(TREE)
    files["evidence/big.json"] = '{"x": "' + "y" * 6000 + '"}'
    repo = create_repository(tmp_path / "project", files)
    monkeypatch.setattr(repository, "ORCHESTRATION_BYTES", 5000)
    with pytest.raises(ValueError):
        main_tree(repo)
    python = main_tree(repo, suffixes=(".py",))
    assert set(python) == {p for p in TREE if p.endswith(".py")}


def test_repair_tier_follows_localization_confidence():
    from pipeline_agents.engineering.driver import repair_tier

    assert repair_tier({"rank": 1}) == "worker"
    # D128: Ornith first up to rank 3 by default; the run config's worker_max_rank overrides
    assert repair_tier({"rank": 3}) == "worker" and repair_tier({"rank": 4}) == "manager"
    assert repair_tier({"rank": None}) == "manager"
    assert repair_tier({"rank": 2}, "worker", 1) == "manager"
    assert repair_tier({"rank": 1}, "manager") == "manager"


def test_a_scope_includes_the_files_of_the_best_ranked_symbols():
    """Live 2026-11-15 (repair-04): the defective symbol ranked third but its small file
    fifth by summed score, so it was left out of the three-file scope."""
    from pipeline_agents.engineering.localize import Localizer, Location

    big = [Location(f"pkg/{f}.py::f{i}", 1.0) for f in ("storages", "database", "table")
           for i in range(5)]
    locations = sorted([Location("pkg/storages.py::JSON.read", 5.0),
                        Location("pkg/database.py::DB.insert", 4.5),
                        Location("pkg/operations.py::decrement", 4.0), *big],
                       key=lambda x: -x.score)  # fmt: skip
    loc = Localizer.__new__(Localizer)
    assert [p for p, _ in loc.files_ranked(locations)][:3] == [
        "pkg/storages.py", "pkg/database.py", "pkg/table.py"]
    scope = loc.scope_files(locations, 3)[:3]
    assert scope == ["pkg/storages.py", "pkg/database.py", "pkg/operations.py"]
    # nothing changes when the anchors are already among the top files
    assert loc.scope_files(locations[:2] + big, 3)[:3] == [p for p, _ in loc.files_ranked(
        locations[:2] + big)][:3]
