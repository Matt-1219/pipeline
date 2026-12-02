"""D144: work the platform applies whole to one item is owned by one item.

The shape reproduced here is the TinyDB replan 2 conflict (2026-11-16): two planned items
share one file, the inherited work (applied whole to the first) already implements the
second's methods, and the first item's text reserves those methods for the second."""

import ast
import re

from pipeline_agents.engineering.inheritance import (
    MERGE_NOTE,
    merge_inherited,
    merge_test_sources,
)
from pipeline_agents.engineering.testrun import TestReport

INHERITED = {"tinydb/transactions.py": "class _DeferredList(list): ...  # DEFERRED\n"
                                        "def _commit(): ...  # COMMIT\n"}


class MarkerTests:
    """A test run in which ``test_<marker>_...`` passes when the overlay contains the marker
    (upper case) and the base (empty overlay) passes nothing."""

    def __init__(self):
        self.runs = []

    def run(self, commit, overlay, files, checks=None, probe=None):
        self.runs.append(dict(overlay))
        source = next(iter((checks or {}).values()))
        text = "".join(t or "" for t in overlay.values())
        outcomes = {}
        for name in re.findall(r"^def (test_\w+)\(", source, re.M):
            marker = name.split("_")[1].upper()
            outcomes[f"checks/test_plan_item.py::{name}"] = (
                "pass" if overlay and marker in text else "fail")
        return TestReport(False, outcomes, reported=True)


def item(key, scope, tests, depends=(), objective="", provides=()):
    return {"key": key, "title": key.title(), "kind": "feature",
            "objective": objective or f"Do {key}.", "scope": list(scope), "claims": [],
            "depends_on": list(depends), "provides": list(provides), "uses": [],
            "tests": tests, "holdout": "", "tier": "manager", "indivisible": ""}


SHARED = ("import pytest\n\n\nclass CountingStorage:\n    writes = 0\n\n\n"
          "def make():\n    return CountingStorage()\n\n\n")


def tinydb_plan():
    first = item("tx-deferred-list", ["tinydb/transactions.py"],
                 SHARED + "def test_deferred_append():\n    assert make()\n",
                 objective="Implement _DeferredList. Do not modify _commit in this item; "
                           "it is implemented in a follow-up item.",
                 provides=["tinydb/transactions.py::_DeferredList"])
    second = item("tx-commit-restore", ["tinydb/transactions.py"],
                  "import pytest\n\n\nclass CountingStorage:\n    writes = 1\n\n\n"
                  "def test_commit_writes_once():\n    assert CountingStorage().writes\n\n\n"
                  "def test_deferred_kept():\n    s = 'CountingStorage'\n    assert s\n",
                  depends=["tx-deferred-list"],
                  objective="Replace _commit (uses _DeferredList from the prerequisite).",
                  provides=["tinydb/transactions.py::Transaction._commit"])
    later = item("tx-docs", ["docs/tx.md"], "def test_docs_x():\n    pass\n",
                 depends=["tx-commit-restore"])
    premises = [{"item": "tx-commit-restore", "test": "test_commit_writes_once",
                 "kind": "existing-code-raises", "evidence": "TypeError"}]
    return {"items": [first, second, later], "summary": "s", "report": ["r"],
            "premises": premises}


def test_inherited_work_spanning_two_items_makes_one_item():
    plan = tinydb_plan()
    merged = merge_inherited(plan, INHERITED, MarkerTests(), "base")
    keys = [i["key"] for i in merged["items"]]
    assert keys == ["tx-deferred-list", "tx-docs"]
    one = merged["items"][0]
    assert one["merged_from"] == ["tx-deferred-list", "tx-commit-restore"]
    # the reservation between the parts is lifted explicitly; both texts are kept
    assert one["objective"].startswith(MERGE_NOTE.split("{")[0])
    assert "Do not modify _commit in this item" in one["objective"]
    assert "Replace _commit" in one["objective"]
    assert "passes 2 of its 2 planned tests" in one["objective"]
    assert one["provides"] == ["tinydb/transactions.py::_DeferredList",
                               "tinydb/transactions.py::Transaction._commit"]
    assert one["scope"] == ["tinydb/transactions.py"] and one["depends_on"] == []
    # the item after the merged one now depends on the merged item
    assert merged["items"][1]["depends_on"] == ["tx-deferred-list"]
    # both parts' tests in one module; a colliding helper renamed, attributes/strings kept
    tree = ast.parse(one["tests"])
    names = [n.name for n in tree.body if hasattr(n, "name")]
    assert names.count("CountingStorage") == 1 and "CountingStorage_tx_commit_restore" in names
    assert names.count("make") == 1  # only the first part defines it
    assert {"test_deferred_append", "test_commit_writes_once", "test_deferred_kept"} <= set(names)
    assert "s = 'CountingStorage'" in one["tests"]
    assert merged["merges"][0]["applied"] and merged["merges"][0]["gain"] == 2
    assert any(line.startswith("D144: item tx-commit-restore merged") for line in merged["report"])
    # premise signals follow their test into the merged item
    assert merged["premises"][0]["item"] == "tx-deferred-list"
    # the planner's recorded plan is not changed
    assert [i["key"] for i in plan["items"]] == ["tx-deferred-list", "tx-commit-restore",
                                                 "tx-docs"]


def test_unrelated_work_in_a_shared_file_is_not_merged():
    """The inherited work does not advance the later item's tests: two items stay two."""
    plan = tinydb_plan()
    plan["items"][1]["tests"] = "def test_other_feature():\n    pass\n"
    tests = MarkerTests()
    assert merge_inherited(plan, INHERITED, tests, "base") is plan
    assert tests.runs  # it was measured, not assumed


def test_no_inherited_files_or_no_sandbox_changes_nothing():
    plan = tinydb_plan()
    assert merge_inherited(plan, {}, MarkerTests(), "base") is plan
    assert merge_inherited(plan, INHERITED, None, "base") is plan


def test_a_merge_that_would_close_a_dependency_cycle_is_not_made():
    plan = tinydb_plan()
    middle = item("tx-middle", ["tinydb/middle.py"], "def test_middle_x():\n    pass\n",
                  depends=["tx-deferred-list"])
    plan["items"][1]["depends_on"] = ["tx-middle"]
    plan["items"].insert(1, middle)
    merged = merge_inherited(plan, INHERITED, MarkerTests(), "base")
    assert [i["key"] for i in merged["items"]] == [
        "tx-deferred-list", "tx-middle", "tx-commit-restore", "tx-docs"]
    assert merged["merges"] == [{"merged": "tx-commit-restore", "into": "tx-deferred-list",
                                 "applied": False,
                                 "reason": "a merge would create a dependency cycle"}]


def test_merge_test_sources_dedupes_identical_and_renames_colliding_definitions():
    first = SHARED + "def test_a_one():\n    assert make()\n"
    second = SHARED.replace("writes = 0", "writes = 2") + (
        "def test_a_one():\n    x = make()\n    x.make = 1\n    assert x\n")
    source, renames = merge_test_sources(first, second, "b")
    # ``make`` is identical in both but uses the renamed class: renamed with it
    assert renames == {"CountingStorage": "CountingStorage_b", "make": "make_b",
                       "test_a_one": "test_a_one_b"}
    ast.parse(source)
    assert "return CountingStorage_b()" in source and "x = make_b()" in source
    assert "x.make = 1" in source  # an attribute is not a top-level name
    shared = "def helper():\n    return 1\n\n\n"
    source, renames = merge_test_sources(shared + first, shared + "def test_z():\n    pass\n",
                                         "b")
    assert renames == {} and source.count("def helper") == 1  # identical helper kept once
    assert merge_test_sources(first, "", "b") == (first, {})


def test_the_review_is_told_where_inherited_work_came_from():
    """D144: the review knows the platform applied the inherited work (not the implementer)."""
    from pipeline_agents.engineering.adapter import inheritance_evidence

    text = inheritance_evidence({"inherits": [{"item": "tx-events", "candidate": "9a7b"}]})
    assert text.startswith("INHERITED WORK: this item replaced blocked item(s) tx-events")
    assert "a defect in it is a defect" in text
    assert inheritance_evidence({}) == "" and inheritance_evidence({"inherits": []}) == ""


def test_a_merged_item_is_adopted_with_its_inheritance_and_both_parts_checks(tmp_path):
    """D144 end to end through adoption: one item, which inherits the shared work, carries
    both parts' tests and one contract test for both parts' symbols."""
    import json

    from pipeline_agents.engineering.objectives import Objectives
    from pipeline_agents.engineering.planner import Goal, adopt_plan

    merged = merge_inherited(tinydb_plan(), INHERITED, MarkerTests(), "base")
    outcome = {"approved": True, "round": 1, "items": merged["items"], "summary": "s"}
    preds = [{"item": "tx-events", "candidate": "9a7b", "base": "b" * 40,
              "paths": ["tinydb/transactions.py"]}]
    obj = Objectives(tmp_path / "objectives.db")
    goal = Goal("tx", "Transactions", "atomic blocks")
    keys = adopt_plan(obj, goal, outcome, "b" * 40, ("",), predecessors=preds)
    assert keys == ["tx-deferred-list", "tx-docs"]
    spec = json.loads(obj.item("tx-deferred-list")["spec"])
    assert [p["item"] for p in spec["record"]["inherits"]] == ["tx-events"]
    assert spec["tier"] == "manager"
    for name in ("def test_deferred_append", "def test_commit_writes_once",
                 "'_DeferredList'", "'Transaction._commit'"):
        assert name in spec["checks"], name
    assert "inherits" not in json.loads(obj.item("tx-docs")["spec"])["record"]
    assert obj.deps("tx-docs") == ["tx-deferred-list"]
