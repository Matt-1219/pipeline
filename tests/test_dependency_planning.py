"""Dependency-aware planning: value dependencies, contradictions, goal coverage, waves.

Regression for the live failure of 2026-12-01 (``unitconv-temperature``, examples/goals): the
approved plan split the goal into two items without an edge; one item's tests used the unit
symbol "C" that only the other item adds, so it could not pass its own tests within its scope,
both items blocked, and the replan (one item for ``parse_quantity`` only) left most of the
goal to nobody. The fixture holds those two plans exactly as the planner produced them.
"""

import json
from pathlib import Path

import pytest

from pipeline_agents.context_pack import visible_checks
from pipeline_agents.engineering import dependencies as dep
from pipeline_agents.engineering.planner import (
    Goal,
    repair_dependencies,
    undeclared_import_problems,
    value_and_goal_problems,
)
from pipeline_agents.engineering.planner import (
    test_dependency_problems as symbol_dependency_problems,
)
from pipeline_agents.engineering.prerequisites import find_prerequisites

ROOT = Path(__file__).resolve().parents[1]
LIVE = json.loads((Path(__file__).parent / "fixtures" / "unitconv_live_plans.json").read_text())
BASE = ROOT / "examples" / "projects" / "unitconv"
FILES = {str(p.relative_to(BASE)): p.read_text() for p in BASE.rglob("*.py")
         if "__pycache__" not in p.parts}
GOAL = Goal.from_dict(json.loads((ROOT / "examples" / "goals" /
                                  "unitconv-temperature.json").read_text()))


def items_of(plan):
    return {i["key"]: {**i, "depends_on": list(i.get("depends_on") or ())} for i in plan}


def test_the_symbol_checks_alone_do_not_see_the_value_dependency():
    """What the platform checked before: names only. The live plan passed them."""
    items = items_of(LIVE["first_plan"])
    assert symbol_dependency_problems(items, FILES) == []
    assert undeclared_import_problems(items, FILES) == []


def test_the_live_plan_is_refused_for_its_missing_value_edge_and_repaired():
    items = items_of(LIVE["first_plan"])
    problems = value_and_goal_problems(items, FILES, GOAL)
    assert any(p.startswith("parse-format-quantity uses 'C', which temperature-dimension "
                            "provides, but does not depend on temperature-dimension")
               for p in problems)
    # the missing edge is mechanical: it only orders the work (D103's repair)
    assert repair_dependencies(items, problems) == [
        "parse-format-quantity now depends on temperature-dimension"]
    assert value_and_goal_problems(items, FILES, GOAL) == []
    assert dep.waves(items) == [["temperature-dimension"], ["parse-format-quantity"]]


def test_the_corrected_plan_covers_every_goal_test():
    items = items_of(LIVE["first_plan"])
    items["parse-format-quantity"]["depends_on"] = ["temperature-dimension"]
    assert dep.coverage_problems(items, FILES, GOAL.visible,
                                 vocab=dep.vocabulary(GOAL.description)) == []
    analysis = dep.report(items, FILES, GOAL.visible, vocab=dep.vocabulary(GOAL.description))
    assert "wave 1 (may run in parallel): temperature-dimension" in analysis
    assert "introduces (edge declared)" in analysis


def test_the_live_replan_leaves_most_of_the_goal_to_nobody():
    """The replan's single item covered parse_quantity only; its review rejected it for the
    goal's requirements 1-3 and 6. The platform now finds that before any review."""
    items = items_of(LIVE["replan"])
    problems = value_and_goal_problems(items, FILES, GOAL)
    text = "\n".join(problems)
    for name in ("test_temperature_is_a_dimension_with_three_units", "test_affine_conversions",
                 "test_below_absolute_zero_is_refused"):
        assert f"the goal's test {name} calls" in text
    assert "the goal's tests use format_quantity" in text


def test_a_dispatch_time_check_orders_an_adopted_plan_without_the_edge():
    items = items_of(LIVE["first_plan"])
    consumer = items["parse-format-quantity"]
    siblings = {"temperature-dimension": items["temperature-dimension"]}
    found = find_prerequisites(consumer, siblings, FILES)
    assert [k for k, _ in found] == ["temperature-dimension"]
    assert "'C'" in found[0][1] or "'K'" in found[0][1]
    # and never the other way round
    assert find_prerequisites(siblings["temperature-dimension"],
                              {"parse-format-quantity": consumer}, FILES) == []


def test_a_value_introduced_by_an_item_that_depends_on_the_consumer_is_unpassable():
    items = items_of(LIVE["first_plan"])
    items["temperature-dimension"]["depends_on"] = ["parse-format-quantity"]
    problems = dep.value_dependency_problems(items, FILES,
                                             vocab=dep.vocabulary(GOAL.description))
    assert problems and "cannot pass its own tests within its scope" in problems[0]
    assert repair_dependencies(items, problems) == []  # an edge cannot fix it


def test_arbitrary_test_data_is_not_a_dependency():
    """A store key 'x' is test data, not vocabulary the goal is about: no edge, no coverage
    finding (only quoted values count)."""
    files = {"inv/__init__.py": "", "inv/store.py": (
        "class Store:\n    def __init__(self):\n        self.items = {}\n\n"
        "    def add(self, name, n):\n        self.items[name] = n\n")}
    items = {
        "a": {"key": "a", "depends_on": [], "tests": "def test_a():\n    s = Store()\n"
              "    s.add('apple', 1)\n"},
        "b": {"key": "b", "depends_on": [], "tests": "def test_b():\n    s = Store()\n"
              "    s.add('apple', 2)\n    assert s.items == {'apple': 2}\n"},
    }
    goal = "Stock can be removed, and a report lists the names that run low."
    vocab = dep.vocabulary(goal)
    assert dep.value_dependency_problems(items, files, vocab=vocab) == []
    tests = "def test_goal():\n    s = Store()\n    s.add('x', 1)\n"
    assert dep.coverage_problems(items, files, tests, vocab=vocab) == []


def test_contradictory_planned_tests_are_found():
    a = {"key": "a", "depends_on": [], "tests": (
        "def test_bare_number():\n    assert parse_quantity('3.5') == (3.5, '')\n")}
    b = {"key": "b", "depends_on": [], "tests": (
        "import pytest\n\ndef test_bare_number_refused():\n"
        "    with pytest.raises(UnitError):\n        parse_quantity('3.5')\n")}
    problems = dep.contradiction_problems({"a": a, "b": b})
    assert len(problems) == 1 and "no implementation can pass both" in problems[0]
    assert "a::test_bare_number" in problems[0] and "b::test_bare_number_refused" in problems[0]


def test_a_planned_test_contradicting_the_goal_is_found():
    a = {"key": "a", "depends_on": [], "tests": (
        "def test_fmt():\n    assert format_quantity(1, 'm') == '1.0 m'\n")}
    goal_tests = "def test_goal():\n    assert format_quantity(1, 'm') == '1.00 m'\n"
    problems = dep.contradiction_problems({"a": a}, goal_tests)
    assert problems and "the goal's tests::test_goal" in problems[0]


def test_agreeing_tests_are_not_contradictions():
    a = {"key": "a", "depends_on": [], "tests": "def test_x():\n    assert f(2) == 4\n"}
    b = {"key": "b", "depends_on": [], "tests": "def test_y():\n    assert f(2) == 4.0\n"}
    assert dep.contradiction_problems({"a": a, "b": b}) == []


def test_waves_and_shared_files():
    items = {"a": {"depends_on": [], "scope": ["m.py"]},
             "b": {"depends_on": [], "scope": ["m.py", "n.py"]},
             "c": {"depends_on": ["a", "b"], "scope": ["n.py"]}}
    assert dep.waves(items) == [["a", "b"], ["c"]]
    assert dep.shared_files(items) == [("a", "b", ["m.py"])]
    items["a"]["depends_on"] = ["c"]
    assert dep.waves(items) is None


def test_the_goal_quotes_the_unit_symbols():
    assert {"C", "F", "K"} <= dep.vocabulary(GOAL.description)
    assert visible_checks(GOAL.acceptance)  # the goal has visible tests to cover


# ---- a planning session (scripted model, Docker sandbox): the platform repairs the edge


@pytest.mark.docker
def test_a_planner_submitting_the_live_plan_gets_the_edge_added(tmp_path):
    """Scripted model: the planner adds the two live items without an edge and submits. The
    validation finds the value dependency, adds the edge (it only orders work) and the plan is
    submitted in dependency order with the repair reported."""
    from test_engineering_session import Scripted, _engineering_image

    from pipeline_agents.engineering.planner import PlanSession
    from pipeline_agents.engineering.testrun import Profile, TestService
    from pipeline_agents.engineering.workspace import Workspace
    from pipeline_agents.repository import create_repository, git

    image = _engineering_image()
    if image is None:
        pytest.skip("the engineering sandbox image is not built on this host")
    repo = create_repository(tmp_path / "unitconv", FILES)
    base = git(repo, "rev-parse", "refs/heads/main")
    tests = TestService(repo, Profile(style="pytest", image=image, timeout=120),
                        tmp_path / "tests")
    first, second = LIVE["first_plan"]
    # the second submit follows the premise signals shown once (as the live planner did)
    client = Scripted([[("add_item", first)], [("add_item", second)],
                       [("submit_plan", {"summary": "two items"})],
                       [("submit_plan", {"summary": "two items"})]])
    session = PlanSession(Workspace.from_repo(repo, base, scope=()), client, tmp_path / "plan",
                          GOAL, tests, commit=base)
    result = session.run()
    assert result["status"] == "submitted", result["outcome"]
    keys = [i["key"] for i in result["plan"]["items"]]
    assert keys == ["temperature-dimension", "parse-format-quantity"]
    consumer = result["plan"]["items"][1]
    assert consumer["depends_on"] == ["temperature-dimension"]
    assert any("dependency repaired by the platform: parse-format-quantity now depends on "
               "temperature-dimension" in line for line in result["plan"]["report"])


def test_pathological_test_source_never_crashes_the_analysis():
    deep = "x = " + "(" * 5000 + "1" + ")" * 5000 + "\n"
    items = {"a": {"key": "a", "depends_on": [], "tests": deep},
             "b": {"key": "b", "depends_on": [], "tests": "def test():\n    f('C')\n"}}
    assert dep.value_dependency_problems(items, FILES) == []
    assert dep.contradiction_problems(items, deep) == []
    assert dep.coverage_problems(items, FILES, deep) == []
