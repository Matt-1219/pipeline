"""Planned engineering objectives: architecture map, contracts, planner and review (D78)."""

import json
import subprocess
import sys

import pytest
from test_engineering_session import Scripted, _engineering_image

from pipeline_agents.context_pack import HIDDEN_MARKER
from pipeline_agents.engineering.architecture import (
    ArchitectureMap,
    check_contract,
    new_cycles,
    parse_provision,
    strongly_connected,
)
from pipeline_agents.engineering.codegraph import SOURCE_ROOTS, build
from pipeline_agents.engineering.objectives import Objectives
from pipeline_agents.engineering.planner import (
    Goal,
    PlanSession,
    adopt_plan,
    contract_test,
    item_checks,
    normalize_item,
    plan_goal,
    plan_problems,
    required_tier,
    verify_objective,
)
from pipeline_agents.engineering.testrun import Profile, TestService
from pipeline_agents.engineering.workspace import Workspace
from pipeline_agents.repository import create_repository, git

TREE = {
    "src/inv/__init__.py": "",
    "src/inv/store.py": (
        '"""Stock levels."""\n\n\nclass Store:\n    def __init__(self):\n'
        "        self.items = {}\n\n    def add(self, name, qty):\n"
        "        self.items[name] = self.items.get(name, 0) + qty\n\n"
        "    def get(self, name):\n        return self.items.get(name, 0)\n"),
    "src/inv/report.py": (
        '"""Reports."""\n\nfrom inv.store import Store\n\n\n'
        "def summary(store: Store):\n"
        "    return ', '.join(f'{k}={v}' for k, v in sorted(store.items.items()))\n"),
    "tests/test_store.py": (
        "from inv.store import Store\n\n\ndef test_add():\n    s = Store()\n"
        "    s.add('a', 2)\n    assert s.get('a') == 2\n"),
}

REMOVE_TESTS = (
    "from inv.store import Store\n\n\ndef test_remove():\n    s = Store()\n    s.add('a', 3)\n"
    "    assert s.remove('a') == 3\n    assert s.get('a') == 0\n")
LOW_TESTS = (
    "from inv.report import low_stock\nfrom inv.store import Store\n\n\ndef test_low():\n"
    "    s = Store()\n    s.add('a', 1)\n    s.add('b', 9)\n    s.add('c', 4)\n"
    "    s.remove('c')\n    assert low_stock(s, 5) == ['a']\n")

REMOVE = {"key": "remove-item", "title": "Store.remove", "kind": "feature",
          "objective": "In src/inv/store.py add Store.remove(self, name): delete the entry and "
                       "return its quantity (0 when absent).",
          "scope": ["src/inv/store.py", "tests/test_store.py"],
          "provides": ["src/inv/store.py::Store.remove(self, name)"],
          "tests": REMOVE_TESTS, "tier": "worker"}  # fmt: skip
LOW = {"key": "low-stock", "title": "low_stock report", "kind": "feature",
       "objective": "In src/inv/report.py add low_stock(store, threshold=5): names whose "
                    "quantity is below threshold, sorted.",
       "scope": ["src/inv/report.py"],
       "provides": ["src/inv/report.py::low_stock(store, threshold=...)"],
       "uses": ["src/inv/store.py::Store.remove(self, name)",
                "src/inv/store.py::Store.get(self, name)"],
       "tests": LOW_TESTS, "tier": "worker"}  # fmt: skip

GOAL = Goal("inv-goal", "Removal and a low-stock report",
            "Stock can be removed, and a report lists the names that run low.",
            "from inv.report import low_stock\nfrom inv.store import Store\n\n\n"
            "def test_goal_visible():\n    s = Store()\n    s.add('x', 1)\n"
            "    assert low_stock(s) == ['x']\n\n" + HIDDEN_MARKER + "\n"
            "def test_goal_hidden():\n    s = Store()\n    s.add('x', 7)\n"
            "    assert s.remove('x') == 7 and low_stock(s, 8) == []\n")  # fmt: skip


# A reviewer's check on the base tree (D105 requires one before approving planned tests).
CHECK = ("run_tests", {"test_source": "def test_base():\n    assert True\n"})

def files_graph(files=None):
    files = files or TREE
    return files, build(files)


# ---- architecture


def test_architecture_layers_cycles_tests_and_relevance():
    files, graph = files_graph()
    arch = ArchitectureMap(graph, files)
    assert arch.layer["src/inv/store.py"] < arch.layer["src/inv/report.py"]
    assert "tests/test_store.py" in arch.tests_of["src/inv/store.py"]
    assert arch.cycles() == []
    assert arch.relevant("remove stock from the store")[0][0] == "src/inv/store.py"
    text = arch.render(["src/inv/store.py"])
    assert "def remove" not in text and "def add(self, name, qty)" in text
    cyclic = dict(files, **{"src/inv/store.py": files["src/inv/store.py"]
                            + "\n\ndef render(s):\n    from inv.report import summary\n"
                            "    return summary(s)\n"})  # fmt: skip
    assert new_cycles(graph, build(cyclic)) == [
        ("src/inv/store.py", "src/inv/report.py", "src/inv/store.py")]


def test_strongly_connected_orders_dependencies_first():
    comps = strongly_connected(["a", "b", "c", "d"], {"a": {"b"}, "b": {"c"}, "c": {"b"}})
    assert comps.index(("b", "c")) < comps.index(("a",))
    assert ("d",) in comps


def test_contract_parsing_and_checking():
    _, graph = files_graph()
    p = parse_provision("src/inv/store.py::Store.add(self, name, qty=...)")
    assert p.params == (("self", False), ("name", False), ("qty", True))
    assert check_contract(graph, ["src/inv/store.py::Store.add(self, name, qty)"]) == []
    assert "must be optional" in check_contract(
        graph, ["src/inv/store.py::Store.add(self, name, qty=...)"])[0]
    assert "is not defined" in check_contract(graph, ["src/inv/store.py::Store.remove"])[0]
    assert "has parameters" in check_contract(graph, ["src/inv/store.py::Store.get(key)"])[0]
    with pytest.raises(ValueError):
        parse_provision("store.Store.add")


def test_generated_contract_test_checks_signatures_at_run_time(tmp_path):
    (tmp_path / "mod.py").write_text("class K:\n    def f(self, a, b=1, *rest):\n"
                                     "        return a\n")  # fmt: skip
    good = contract_test(["mod.py::K.f(self, a, b=..., *args)", "mod.py::K"], ("",))
    bad = contract_test(["mod.py::K.f(self, a, c)"], ("",))
    for name, source, expect in (("test_good.py", good, 0), ("test_bad.py", bad, 1)):
        (tmp_path / name).write_text(source)
        code = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                               name], cwd=tmp_path, capture_output=True).returncode
        assert code == expect, name


# ---- validation


def test_plan_problems_dependencies_contracts_and_tiers():
    files, graph = files_graph()
    items = {i["key"]: normalize_item(i) for i in (REMOVE, LOW)}
    problems = plan_problems(items, graph, files, GOAL)
    assert any("low-stock uses Store.remove" in p and "does not depend" in p for p in problems)
    items["low-stock"]["depends_on"] = ["remove-item"]
    assert plan_problems(items, graph, files, GOAL) == []
    items["remove-item"]["depends_on"] = ["low-stock"]
    assert "the dependencies form a cycle" in plan_problems(items, graph, files, GOAL)
    items["remove-item"]["depends_on"] = []
    items["low-stock"]["uses"].append("src/inv/store.py::Store.drop(self)")
    assert any("Store.drop" in p and "does not define" in p
               for p in plan_problems(items, graph, files, GOAL))  # fmt: skip
    wide = normalize_item({**REMOVE, "scope": ["src/inv/store.py", "src/inv/report.py",
                                               "src/inv/__init__.py"]})  # fmt: skip
    assert required_tier(wide)[0] == "manager"
    outside = normalize_item({**REMOVE, "scope": ["../x.py"], "provides": []})
    assert plan_problems({"remove-item": outside}, graph, files, GOAL)


def test_item_checks_carry_tests_contract_and_holdout():
    item = normalize_item({**REMOVE, "holdout": "def test_hidden():\n    assert True\n"})
    text = item_checks(item, SOURCE_ROOTS)
    head, _, hidden = text.partition(HIDDEN_MARKER)
    assert "def test_remove" in head and "_pipeline_contract('inv.store', 'Store.remove'" in head
    assert "def test_hidden" in hidden


# ---- sessions (scripted model; the sandbox runs the base-tree checks)


@pytest.fixture
def project(tmp_path):
    image = _engineering_image()
    if image is None:
        pytest.skip("the engineering sandbox image is not built on this host")
    repo = create_repository(tmp_path / "project", TREE)
    base = git(repo, "rev-parse", "refs/heads/main")
    tests = TestService(repo, Profile(style="pytest", image=image, timeout=120),
                        tmp_path / "tests")  # fmt: skip
    return repo, base, tests


def workspace_of(repo, base):
    return lambda: Workspace.from_repo(repo, base, scope=())


@pytest.mark.docker
def test_planner_session_validates_as_it_goes_and_submits_in_order(project, tmp_path):
    repo, base, tests = project
    trivial = {**REMOVE, "key": "trivial", "provides": [], "tests":
               "def test_nothing():\n    assert True\n"}  # fmt: skip
    client = Scripted([
        [("architecture", {"focus": "src/inv/store.py"})],
        [("add_item", LOW)],
        [("add_item", REMOVE)],
        [("check_plan", {})],
        [("add_item", {**LOW, "depends_on": ["remove-item"]}), ("add_item", trivial)],
        [("check_plan", {})],
        [("remove_item", {"key": "trivial"})],
        [("submit_plan", {"summary": "removal first, then the report"})],
    ])
    session = PlanSession(workspace_of(repo, base)(), client, tmp_path / "plan", GOAL, tests,
                          commit=base)  # fmt: skip
    result = session.run()
    assert result["status"] == "submitted"
    assert [i["key"] for i in result["plan"]["items"]] == ["remove-item", "low-stock"]
    shown = json.dumps(client.prompts[-1])
    assert "does not depend on remove-item" in shown  # the first check reported it
    assert "pass on the unchanged repository" in shown  # the trivial item was refused
    assert "inv.report import low_stock" in json.dumps(client.prompts[0])  # goal examples
    assert "test_goal_hidden" not in json.dumps(client.prompts[0])  # never the holdout


@pytest.mark.docker
def test_plan_review_rejection_drives_a_revision_and_the_outcome_is_durable(project, tmp_path):
    repo, base, tests = project
    planner = Scripted([
        [("add_item", REMOVE), ("add_item", {**LOW, "depends_on": ["remove-item"]})],
        [("submit_plan", {"summary": "two items"})],
        [("add_item", {**LOW, "depends_on": ["remove-item"], "objective":
                       LOW["objective"] + " Names with quantity 0 are not listed."})],
        [("submit_plan", {"summary": "two items, revised"})],
    ])  # fmt: skip
    reviewer = Scripted([
        [("submit_plan_review", {"approved": False, "findings": [
            {"item": "low-stock", "problem": "removed names (quantity 0) are unspecified",
             "change": "say they are not listed", "basis": "plan"}]})],
        [CHECK],  # D105: an approval of planned tests needs a run on the base
        [("submit_plan_review", {"approved": True})],
    ])  # fmt: skip
    outcome = plan_goal(GOAL, workspace_of(repo, base), planner, reviewer, tmp_path / "p",
                        tests, commit=base, rounds=2, log_fn=lambda _: None)  # fmt: skip
    assert outcome["approved"] and outcome["round"] == 2
    revised = json.dumps(planner.prompts[2])
    assert "removed names (quantity 0) are unspecified" in revised  # findings reached it
    assert "YOUR PREVIOUS PLAN" in revised
    assert "Names with quantity 0" in outcome["items"][1]["objective"]
    again = plan_goal(GOAL, workspace_of(repo, base), Scripted([]), Scripted([]),
                      tmp_path / "p", tests, commit=base)  # fmt: skip
    assert again == outcome  # durable: no model call the second time

    obj = Objectives(tmp_path / "objectives.db")
    keys = adopt_plan(obj, GOAL, outcome, base, SOURCE_ROOTS)
    assert keys == ["remove-item", "low-stock"]
    assert obj.deps("low-stock") == ["remove-item"]
    spec = json.loads(obj.item("low-stock")["spec"])
    assert spec["record"]["provenance"] == "planned" and spec["manager"] == "manager-research"
    assert spec["claims"] == ["src/inv/report.py"]  # the file its contract provides into
    assert json.loads(obj.item("remove-item")["spec"])["claims"] == ["src/inv/store.py"]
    assert "_pipeline_contract('inv.report', 'low_stock'" in spec["checks"]
    assert obj.acceptance("inv-goal")["base"] == base

    submitted = []

    class Sched:
        def submit_engineering(self, task, tier, manager, record, checks_provenance):
            submitted.append((task.key, checks_provenance))

    assert obj.dispatch("inv-goal", Sched()) == ["remove-item"]
    assert submitted == [("remove-item", "planned")]


@pytest.mark.docker
def test_objective_verification_runs_goal_tests_diagnostics_and_contracts(project, tmp_path):
    repo, base, tests = project
    obj = Objectives(tmp_path / "objectives.db")
    outcome = {"approved": True, "round": 1, "summary": "s",
               "items": [normalize_item(REMOVE),
                         normalize_item({**LOW, "depends_on": ["remove-item"]})]}  # fmt: skip
    adopt_plan(obj, GOAL, outcome, base, SOURCE_ROOTS)

    def integrate(files, message):
        work = tmp_path / f"w-{len(message)}"
        git(repo, "worktree", "add", "--detach", str(work), "refs/heads/main")
        for path, text in files.items():
            (work / path).write_text(text)
        git(work, "commit", "-qam", message)
        git(repo, "update-ref", "refs/heads/main", git(work, "rev-parse", "HEAD"))

    store = TREE["src/inv/store.py"] + ("\n    def remove(self, name):\n"
                                        "        return self.items.pop(name, 0)\n")  # fmt: skip
    integrate({"src/inv/store.py": store}, "remove")
    for key in ("remove-item", "low-stock"):
        obj._set(key, "integrated")

    def graph_of(commit):
        from pipeline_agents.engineering.workspace import load_tree

        return build(load_tree(repo, commit))

    partial = verify_objective(obj, "inv-goal", tests, repo, graph_of, SOURCE_ROOTS)
    assert not partial["verified"] and partial["contracts"]  # low_stock is missing
    assert not partial["tests_passed"]
    report = TREE["src/inv/report.py"] + (
        "\n\ndef low_stock(store, threshold=5):\n"
        "    return sorted(k for k, v in store.items.items() if 0 < v < threshold)\n")
    integrate({"src/inv/report.py": report}, "low stock")
    done = verify_objective(obj, "inv-goal", tests, repo, graph_of, SOURCE_ROOTS)
    assert done["verified"], done
    assert obj.verification("inv-goal")["verified"] == 1
    # 2026-11-16: an item a replan abandoned does not bind the objective with its contract
    obj.add_item("inv-goal", "old-api", "Old API", "feature",
                 {"objective": "x", "scope": ["src/inv/report.py"], "checks": "c",
                  "record": {"contract": ["src/inv/report.py::never_provided(x)"]}}, [])
    obj._set("old-api", "abandoned", {"reason": "replaced by replan 1: low-stock"})
    still = verify_objective(obj, "inv-goal", tests, repo, graph_of, SOURCE_ROOTS)
    assert still["verified"] and still["contracts"] == [], still
    from pipeline_agents.engineering.workspace import load_tree

    probed = verify_objective(obj, "inv-goal", tests, repo, graph_of, SOURCE_ROOTS,
                              lambda c: load_tree(repo, c))  # fmt: skip
    assert probed["verified"] and probed["probes"].startswith("Fault probes")


def test_replan_reserves_old_keys_and_accepts_integrated_provisions(tmp_path):
    from pipeline_agents.engineering.driver import replan_needed

    files, graph = files_graph()
    low = normalize_item({**LOW})
    existing = {"remove-item": ["src/inv/store.py::Store.remove(self, name)"]}
    assert plan_problems({"low-stock": low}, graph, files, GOAL, existing) == []
    assert any("already used" in p for p in plan_problems(
        {"low-stock": low}, graph, files, GOAL, existing, reserved=("low-stock",)))
    obj = Objectives(tmp_path / "o.db")
    outcome = {"approved": True, "round": 1, "summary": "s",
               "items": [normalize_item(REMOVE),
                         normalize_item({**LOW, "depends_on": ["remove-item"]})]}  # fmt: skip
    adopt_plan(obj, GOAL, outcome, "0" * 40, SOURCE_ROOTS)
    assert not replan_needed(obj, "inv-goal")  # work is still open
    obj._set("remove-item", "integrated")
    obj._set("low-stock", "blocked", {"reason": "three failed attempts"})
    assert replan_needed(obj, "inv-goal")
    obj.abandon("low-stock", "replaced by replan 1")
    assert not replan_needed(obj, "inv-goal")


def test_incomplete_implementations_are_new_findings_only():
    from pipeline_agents.engineering.impact import new_stubs, stubs

    text = ("import abc\nfrom typing import Protocol, overload\n\n\n"
            "def done():\n    return 1\n\n\ndef todo():\n    '''Later.'''\n    pass\n\n\n"
            "def later(x):\n    raise NotImplementedError('soon')\n\n\n"
            "class P(Protocol):\n    def m(self): ...\n\n\n"
            "class A(abc.ABC):\n    @abc.abstractmethod\n    def m(self):\n        pass\n\n\n"
            "class E(Exception):\n    pass\n")  # fmt: skip
    assert stubs(text) == {"todo": 9, "later": 14}
    found = new_stubs({"m.py": "def todo():\n    pass\n"}, {"m.py": text}, ["m.py"])
    assert [d.scope for d in found] == ["later"] and found[0].kind == "incomplete"
    assert new_stubs({}, {"tests/test_m.py": text}, ["tests/test_m.py"]) == []


def test_dispatch_tells_an_item_what_its_prerequisites_delivered(tmp_path):
    obj = Objectives(tmp_path / "o.db")
    outcome = {"approved": True, "round": 1, "summary": "s",
               "items": [normalize_item(REMOVE),
                         normalize_item({**LOW, "depends_on": ["remove-item"]})]}  # fmt: skip
    adopt_plan(obj, GOAL, outcome, "0" * 40, SOURCE_ROOTS)
    obj._set("remove-item", "integrated", {"changed": ["src/inv/store.py"]})
    records = []

    class Sched:
        def submit_engineering(self, task, tier, manager, record, checks_provenance):
            records.append(record)

    assert obj.dispatch("inv-goal", Sched()) == ["low-stock"]
    built_on = records[0]["prerequisites"]
    assert "remove-item: Store.remove" in built_on
    assert "provides src/inv/store.py::Store.remove(self, name)" in built_on
    assert "changed src/inv/store.py" in built_on
    assert "prerequisites" not in json.loads(obj.item("low-stock")["spec"])["record"]


@pytest.mark.docker
def test_a_valid_unsubmitted_plan_is_salvaged_for_review(project, tmp_path):
    from pipeline_agents.engineering.toolloop import Limits

    repo, base, tests = project
    # both parts of the goal (a draft leaving low_stock to nobody is not salvaged: the goal's
    # tests import it and no item plans it)
    client = Scripted([[("add_item", REMOVE)], [("add_item", {**LOW, "depends_on": [
        "remove-item"]})], [("show_plan", {})]])
    session = PlanSession(workspace_of(repo, base)(), client, tmp_path / "plan", GOAL, tests,
                          commit=base, limits=Limits(max_steps=3))  # fmt: skip
    result = session.run()
    assert result["status"] == "submitted" and result["salvaged"]
    assert [i["key"] for i in result["plan"]["items"]] == ["remove-item", "low-stock"]


@pytest.mark.docker
def test_a_review_without_a_verdict_is_retried_once(project, tmp_path):
    repo, base, tests = project
    planner = Scripted([[("add_item", REMOVE)],
                        [("add_item", {**LOW, "depends_on": ["remove-item"]})],
                        [("submit_plan", {"summary": "two items"})]])
    # the first review session answers in prose only and ends without a verdict
    reviewer = Scripted(["I think it is fine.", "Fine.", "Fine.", [CHECK],
                         [("submit_plan_review", {"approved": True})]])  # fmt: skip
    outcome = plan_goal(GOAL, workspace_of(repo, base), planner, reviewer, tmp_path / "p",
                        tests, commit=base, rounds=1, log_fn=lambda _: None)  # fmt: skip
    assert outcome["approved"] and (tmp_path / "p" / "round-1-review-retry").exists()


def test_a_method_matched_by_name_never_makes_a_cycle_finding():
    # Live 2026-11-13: restoring a file handle's truncate call in a storage module was refused
    # because the method matched `Table.truncate` (a module importing the storage) by name only.
    base = {"pkg/__init__.py": "",
            "pkg/store.py": "class FileStore:\n    def write(self, h):\n        h.seek(0)\n",
            "pkg/table.py": ("from pkg.store import FileStore\n\n\nclass Table:\n"
                             "    def truncate(self):\n        return FileStore()\n")}
    fixed = dict(base, **{"pkg/store.py": base["pkg/store.py"] + "        h.truncate()\n"})
    assert new_cycles(build(base), build(fixed)) == []
    imported = dict(base, **{"pkg/store.py": "from pkg.table import Table\n\n\n"
                                             + base["pkg/store.py"]})
    assert new_cycles(build(base), build(imported)) == [
        ("pkg/store.py", "pkg/table.py", "pkg/store.py")]  # a real import still counts


@pytest.mark.docker
def test_an_item_replaced_by_a_replan_does_not_fail_verification(project, tmp_path):
    repo, base, tests = project
    obj = Objectives(tmp_path / "objectives.db")
    outcome = {"approved": True, "round": 1, "summary": "s",
               "items": [normalize_item(REMOVE),
                         normalize_item({**LOW, "depends_on": ["remove-item"]})]}  # fmt: skip
    adopt_plan(obj, GOAL, outcome, base, SOURCE_ROOTS)
    work = tmp_path / "w"
    git(repo, "worktree", "add", "--detach", str(work), "refs/heads/main")
    (work / "src/inv/store.py").write_text(TREE["src/inv/store.py"] + (
        "\n    def remove(self, name):\n        return self.items.pop(name, 0)\n"))
    (work / "src/inv/report.py").write_text(TREE["src/inv/report.py"] + (
        "\n\ndef low_stock(store, threshold=5):\n"
        "    return sorted(k for k, v in store.items.items() if 0 < v < threshold)\n"))
    git(work, "commit", "-qam", "both")
    git(repo, "update-ref", "refs/heads/main", git(work, "rev-parse", "HEAD"))
    obj._set("remove-item", "abandoned", {"reason": "replaced by replan 1"})
    obj._set("low-stock", "integrated")

    def graph_of(commit):
        from pipeline_agents.engineering.workspace import load_tree

        return build(load_tree(repo, commit))

    assert verify_objective(obj, "inv-goal", tests, repo, graph_of, SOURCE_ROOTS)["verified"]
    obj._set("low-stock", "abandoned", {"reason": "x"})
    assert not verify_objective(obj, "inv-goal", tests, repo, graph_of, SOURCE_ROOTS)[
        "verified"]  # nothing integrated: not verified


# ---- plan freshness (D85)


def test_dispatch_settles_satisfied_items_and_tells_the_rest_what_changed(tmp_path):
    obj = Objectives(tmp_path / "objectives.db")
    outcome = {"approved": True, "round": 1, "summary": "s",
               "items": [normalize_item(REMOVE),
                         normalize_item({**LOW, "depends_on": ["remove-item"]})]}  # fmt: skip
    adopt_plan(obj, GOAL, outcome, "base0", SOURCE_ROOTS)
    assert json.loads(obj.item("low-stock")["spec"])["record"]["planned_at"] == "base0"
    asked = []

    def freshness(item, spec, base):
        asked.append((item["key"], base))
        if item["key"] == "remove-item":
            return {"head": "head1", "satisfied": True, "drift": "d",
                    "changed": ["src/inv/store.py"]}  # fmt: skip
        return {"head": "head1", "satisfied": False, "changed": ["src/inv/report.py"],
                "drift": "MAIN CHANGED IN YOUR SCOPE SINCE THIS ITEM WAS PLANNED"}

    submitted = []

    class Sched:
        def submit_engineering(self, task, tier, manager, record, checks_provenance):
            submitted.append((task.key, record))

    # remove-item is settled without a model, and low-stock (its dependent) is dispatched
    # in the same call, told what its prerequisite delivered and what changed under it
    assert obj.dispatch("inv-goal", Sched(), freshness=freshness) == ["low-stock"]
    assert asked == [("remove-item", "base0"), ("low-stock", "base0")]
    done = obj.item("remove-item")
    assert done["state"] == "integrated"
    assert json.loads(done["result"])["satisfied"] == "head1"
    assert any("remove-item settled without implementation" in d["text"]
               for d in obj.db.execute("SELECT text FROM decisions"))  # fmt: skip
    note = submitted[0][1]["prerequisites"]
    assert "remove-item: Store.remove" in note and "MAIN CHANGED IN YOUR SCOPE" in note
    # nothing in scope changed: no note, nothing run
    obj2 = Objectives(tmp_path / "o2.db")
    adopt_plan(obj2, GOAL, {**outcome, "items": [normalize_item(REMOVE)]}, "b", SOURCE_ROOTS)
    submitted.clear()
    assert obj2.dispatch("inv-goal", Sched(), freshness=lambda *a: None) == ["remove-item"]
    assert "prerequisites" not in submitted[0][1]


@pytest.mark.docker
def test_plan_freshness_finds_work_done_since_the_plan_and_describes_the_drift(project,
                                                                                tmp_path):
    from pipeline_agents.engineering import driver

    repo, base, tests = project
    image = _engineering_image()
    root = tmp_path / "root"
    driver.init(root, repo, base, {"profile": {"image": image, "timeout": 120, "args": []}})
    obj = driver.objectives(root)
    outcome = {"approved": True, "round": 1, "summary": "s",
               "items": [normalize_item(REMOVE),
                         normalize_item({**LOW, "depends_on": ["remove-item"]})]}  # fmt: skip
    adopt_plan(obj, GOAL, outcome, base, SOURCE_ROOTS)
    fresh = driver.plan_freshness(root)
    spec = json.loads(obj.item("remove-item")["spec"])
    assert fresh(obj.item("remove-item"), spec, base) is None  # main has not moved
    # another change implements Store.remove on main after the plan was made
    run_repo = root / "repo.git"
    work = tmp_path / "w"
    git(run_repo, "worktree", "add", "--detach", str(work), "refs/heads/main")
    (work / "src/inv/store.py").write_text(TREE["src/inv/store.py"] + (
        "\n    def remove(self, name):\n        return self.items.pop(name, 0)\n"))
    git(work, "commit", "-qam", "operator: Store.remove")
    git(run_repo, "update-ref", "refs/heads/main", git(work, "rev-parse", "HEAD"))
    result = fresh(obj.item("remove-item"), spec, base)
    assert result["satisfied"] and result["changed"] == ["src/inv/store.py"]
    assert "src/inv/store.py::Store.remove" in result["drift"]
    assert "operator: Store.remove" in result["drift"]
    low = json.loads(obj.item("low-stock")["spec"])
    assert fresh(obj.item("low-stock"), low, base) is None  # its scope did not change
    obj.close()


def test_a_package_re_export_meets_a_contract_on_the_package_module():
    # Found live (2026-11-13): a correct change was refused at submit for the contract entry
    # tinydb/__init__.py::Transaction although __init__.py had `from .transactions import
    # Transaction`.
    files = {"pkg/__init__.py": "from .tx import Transaction\n",
             "pkg/tx.py": "class Transaction:\n    def __init__(self, db):\n        self.db = db\n"
                          "\n    def go(self, a):\n        return a\n"}  # fmt: skip
    graph = build(files)
    assert check_contract(graph, ["pkg/__init__.py::Transaction",
                                  "pkg/__init__.py::Transaction(db)",
                                  "pkg/__init__.py::Transaction.go(self, a)"]) == []
    assert "is not defined" in check_contract(graph, ["pkg/__init__.py::Missing"])[0]
    assert "the contract states (x)" in check_contract(graph,
                                                       ["pkg/__init__.py::Transaction(x)"])[0]


def test_reserved_keys_are_aliased_not_refused(tmp_path):
    """D102: a replan's planner reused reserved keys twice live; the item is renamed."""
    repo = create_repository(tmp_path / "project", TREE)
    base = git(repo, "rev-parse", "refs/heads/main")
    session = PlanSession(workspace_of(repo, base)(), Scripted([]), tmp_path / "plan", GOAL,
                          None, commit=base, reserved=("low-stock", "remove-item"))  # fmt: skip
    text = session._add(**{**REMOVE})
    assert "recorded as remove-item-r1" in text
    session._add(**{**LOW, "depends_on": ["remove-item"]})
    items = session.state["items"]
    assert set(items) == {"remove-item-r1", "low-stock-r1"}
    assert items["low-stock-r1"]["depends_on"] == ["remove-item-r1"]
    assert "removed" in session._remove("low-stock")  # the old name still addresses it
    restored = PlanSession(workspace_of(repo, base)(), Scripted([]), tmp_path / "plan2", GOAL,
                           None, commit=base, reserved=("remove-item",),
                           previous=[normalize_item(REMOVE),
                                     normalize_item({**LOW, "depends_on": ["remove-item"]})])
    assert set(restored.state["items"]) == {"remove-item-r1", "low-stock"}
    assert restored.state["items"]["low-stock"]["depends_on"] == ["remove-item-r1"]


def test_missing_dependency_edges_are_repaired_when_acyclic(tmp_path):
    """D103: one missing edge lost a whole replan at its last call (2026-11-14)."""
    from pipeline_agents.engineering.driver import grant_replan
    from pipeline_agents.engineering.planner import repair_dependencies

    items = {"a": normalize_item({**REMOVE, "key": "a"}),
             "b": normalize_item({**LOW, "key": "b"}),
             "c": normalize_item({**LOW, "key": "c", "depends_on": ["b"]})}
    problems = ["b uses Store.remove, which a provides, but does not depend on a",
                "b uses X.y, which c provides, but does not depend on c",  # would be a cycle
                "a: something else"]
    assert repair_dependencies(items, problems) == ["b now depends on a"]
    assert items["b"]["depends_on"] == ["a"] and "c" not in items["b"]["depends_on"]

    root = tmp_path / "run"
    root.mkdir()
    obj = Objectives(root / "objectives.db")
    obj.create("inv-goal", "Goal")
    obj.close()
    with pytest.raises(ValueError):
        grant_replan(root, "inv-goal", "too short")
    reason = "both replans were lost to platform defects (D101, D102), not to the plan"
    assert grant_replan(root, "inv-goal", reason)["grants"] == 1
    assert grant_replan(root, "inv-goal", reason)["grants"] == 2
    with pytest.raises(PermissionError):
        grant_replan(root, "inv-goal", reason)


def test_the_plan_reviewer_can_check_existing_behaviour_on_the_base(tmp_path):
    """D104: two unsatisfiable planned tests passed a review that could not run anything."""
    from pipeline_agents.engineering.planner import PlanReviewSession
    from pipeline_agents.engineering.testrun import TestReport

    class Base:
        def __init__(self):
            self.calls = []

        def run(self, commit, overlay=None, files=None, checks=None, probe=None):
            self.calls.append((commit, overlay, dict(checks)))
            return TestReport(False, {"checks/test_plan_review.py::test_x": "fail"},
                              output="RuntimeError: Empty query was evaluated", reported=True)

    repo = create_repository(tmp_path / "project", TREE)
    base = git(repo, "rev-parse", "refs/heads/main")
    plan = {"summary": "s", "items": [normalize_item(REMOVE)], "report": []}
    tests = Base()
    verdict = {"approved": False, "findings": [
        {"item": "remove-item", "problem": "unsatisfiable", "change": "c", "basis": "plan"}]}
    client = Scripted([[("run_tests", {"test_source": f"def test_x():\n    assert {i}\n"})]
                       for i in range(4)] + [[("submit_plan_review", verdict)]])
    result = PlanReviewSession(workspace_of(repo, base)(), client, tmp_path / "r", GOAL, plan,
                               tests=tests, commit=base).run()  # fmt: skip
    assert result["review"]["approved"] is False
    assert len(tests.calls) == 3 and tests.calls[0][:2] == (base, {})  # bounded, on the base
    assert (tmp_path / "r" / "review-test-01.json").exists()
    plain = PlanReviewSession(workspace_of(repo, base)(), Scripted([]), tmp_path / "r2", GOAL,
                              plan)  # fmt: skip
    assert "run_tests" not in [t.name for t in plain.tools()]
    assert "run_tests" in [t.name for t in PlanReviewSession(
        workspace_of(repo, base)(), Scripted([]), tmp_path / "r3", GOAL, plan,
        tests=tests).tools()]


def test_an_approval_of_planned_tests_needs_a_run_on_the_base(tmp_path):
    """D105: the D104 reviewer approved without running anything; approval now needs a run."""
    from pipeline_agents.engineering.planner import PlanReviewSession
    from pipeline_agents.engineering.testrun import TestReport

    class Base:
        calls = 0

        def run(self, commit, overlay=None, files=None, checks=None, probe=None):
            Base.calls += 1
            return TestReport(True, {"checks/test_plan_review.py::test_x": "pass"},
                              output="", reported=True)

    repo = create_repository(tmp_path / "project", TREE)
    base = git(repo, "rev-parse", "refs/heads/main")
    plan = {"summary": "s", "items": [normalize_item(REMOVE)], "report": []}
    assert plan["items"][0]["tests"].strip()
    approve = ("submit_plan_review", {"approved": True})
    client = Scripted([[approve],
                       [("run_tests", {"test_source": "def test_x():\n    assert 1\n"})],
                       [approve]])
    result = PlanReviewSession(workspace_of(repo, base)(), client, tmp_path / "r", GOAL, plan,
                               tests=Base(), commit=base).run()  # fmt: skip
    assert result["review"]["approved"] is True and Base.calls == 1
    assert "needs evidence" in json.dumps(client.prompts[1])  # the refusal reached the model
    # Without a sandbox (no run_tests tool) the rule cannot apply, and a plan without planned
    # tests needs no run.
    plain = PlanReviewSession(workspace_of(repo, base)(), Scripted([[approve]]), tmp_path / "r2",
                              GOAL, plan).run()  # fmt: skip
    assert plain["review"]["approved"] is True
    bare = {**plan, "items": [{**plan["items"][0], "tests": ""}]}
    nottests = PlanReviewSession(workspace_of(repo, base)(), Scripted([[approve]]),
                                 tmp_path / "r3", GOAL, bare, tests=Base()).run()  # fmt: skip
    assert nottests["review"]["approved"] is True and Base.calls == 1


def test_a_planned_test_importing_an_undeclared_new_name_is_a_plan_problem():
    """2026-11-16 (tinydb-readonly): three items' tests imported a new ReadOnlyError that no
    item declared in its contract; nothing ordered them. Declared, D112 orders them."""
    from pipeline_agents.engineering.planner import undeclared_import_problems

    files = {"pkg/__init__.py": "from .core import Thing\nVERSION = 1\n",
             "pkg/core.py": "class Thing:\n    pass\n"}
    uses = normalize_item({"key": "use", "title": "t", "objective": "o",
                           "scope": ["pkg/core.py"], "tests": (
                               "from pkg import Thing, VERSION, core, NewError\n\n\n"
                               "def test_x():\n    assert NewError\n")})
    add = normalize_item({"key": "add", "title": "t", "objective": "o",
                          "scope": ["pkg/__init__.py"], "tests": "def test_y():\n    pass\n"})
    [problem] = undeclared_import_problems({"use": uses, "add": add}, files)
    assert problem.startswith("use: its planned tests import NewError from pkg")
    assert "pkg/__init__.py::NewError" in problem
    declared = {**add, "provides": ["pkg/__init__.py::NewError"]}
    assert undeclared_import_problems({"use": uses, "add": declared}, files) == []


def test_plan_reviews_set_the_numbered_requirements_against_the_planned_tests():
    """D168: live 2026-11-17 an approved plan's test asserted the opposite of requirement 5."""
    from pipeline_agents.engineering.planner import REQUIREMENT_CHECK, numbered_requirements

    text = ("Feature.\n\nRequirements:\n1. First thing.\n2. Second thing,\n   continued here.\n"
            "\n3. Third.\nNotes after.")
    assert numbered_requirements(text) == ["1. First thing.",
                                           "2. Second thing, continued here.",
                                           "3. Third. Notes after."]
    assert "asserts an outcome the requirement rules out" in REQUIREMENT_CHECK


def test_an_objective_whose_last_item_settles_at_dispatch_is_done_at_once(tmp_path):
    """Live 2026-11-17: tinydb-rename-table's second item was satisfied on main at dispatch;
    the objective stayed active and unverified until a later scheduler pass."""
    obj = Objectives(tmp_path / "objectives.db")
    adopt_plan(obj, GOAL, {"approved": True, "round": 1, "summary": "s",
                           "items": [normalize_item(REMOVE)]}, "base0", SOURCE_ROOTS)

    class Sched:
        def submit_engineering(self, *a, **k):
            raise AssertionError("nothing to dispatch")

    satisfied = {"head": "h", "satisfied": True, "drift": "d", "changed": []}
    assert obj.dispatch("inv-goal", Sched(), freshness=lambda *a: satisfied) == []
    assert obj.objective("inv-goal")["state"] == "done"


def test_a_property_setter_does_not_replace_the_property_in_the_contract_check():
    """D246 (live 11-22): hash-chain-log-v2 passed 19/19 acceptance tests and was refused
    verification because ChainLog.table was read from its setter, (self, value)."""
    files = {"tinydb/__init__.py": "", "tinydb/chainlog.py": (
        "class ChainLog:\n    def __init__(self, table):\n        self._table = table\n\n"
        "    @property\n    def table(self):\n        return self._table\n\n"
        "    @table.setter\n    def table(self, value):\n        raise AttributeError('ro')\n")}
    graph = build(files)
    assert check_contract(graph, ["tinydb/chainlog.py::ChainLog.table(self)"]) == []
    assert "tinydb/chainlog.py::ChainLog.table.setter" in graph.symbols
    assert graph.symbols["tinydb/chainlog.py::ChainLog.table"].kind == "method"


def test_a_property_bound_as_a_class_attribute_meets_a_receiver_only_contract():
    """D255 (live 11-23): `chainlog-contract-append` integrated with every test passing, then
    failed verification on `ChainLog.contract(self): the parameters cannot be determined`: the
    read-only property was bound as `contract = _ReadOnlyProperty(fget=..., fset=...)`."""
    files = {"pkg/log.py": (
        "class _RO(property):\n    pass\n\n\n"
        "class Log:\n"
        "    contract = _RO(fget=lambda self: self._c, fset=None)\n"
        "    size = property(lambda self: 1)\n"
        "    limit = 5\n"
        "    @property\n    def name(self):\n        return 'x'\n")}
    graph = build(files)
    assert check_contract(graph, ["pkg/log.py::Log.contract(self)",
                                  "pkg/log.py::Log.size(self)",
                                  "pkg/log.py::Log.name(self)"]) == []
    assert "cannot be determined" in check_contract(graph, ["pkg/log.py::Log.limit(self)"])[0]
    assert "cannot be determined" in check_contract(graph, ["pkg/log.py::Log.size(self, x)"])[0]


def test_the_planner_computes_expected_values_in_the_sandbox(tmp_path):
    """D258 (live 11-23, exercise E3 round 2, and E2 on 11-21): plans were rejected for the
    planner's own arithmetic (coefficient_of_variation([1, 3]) asserted 1.0, not sqrt(2)/2;
    geometric_mean([5.0]) asserted exactly 5.0). The planner now has `calculate`, an expression
    evaluated in the test sandbox, bounded per session."""
    from pipeline_agents.engineering.planner import PlanSession
    from pipeline_agents.engineering.testrun import TestReport

    class Sandbox:
        calls = 0

        def run(self, commit, overlay=None, files=None, checks=None, probe=None):
            Sandbox.calls += 1
            (name, source), = checks.items()
            scope = {}
            exec(compile(source, name, "exec"), scope)  # the sandbox runs the file
            try:
                scope["test_calculate"]()
            except Exception as exc:  # noqa: BLE001 - reported as pytest would
                echo = '>       raise AssertionError("CALC_VALUE=" + repr(value) + "=CALC_END")'
                return TestReport(False, {f"checks/{name}::test_calculate": "fail"},
                                  output=f"{echo}\nE   {type(exc).__name__}: {exc}",
                                  reported=True)  # fmt: skip
            return TestReport(True, {}, output="", reported=True)

    repo = create_repository(tmp_path / "project", TREE)
    base = git(repo, "rev-parse", "refs/heads/main")
    session = PlanSession(workspace_of(repo, base)(), Scripted([]), tmp_path / "p", GOAL,
                          tests=Sandbox(), commit=base)  # fmt: skip
    assert "calculate" in [t.name for t in session.tools()]
    out = session._calculate("statistics.stdev([1, 3]) / abs(statistics.fmean([1, 3]))")
    assert not out.error and "0.7071067811865476" in out.text
    out = session._calculate("exp(log(5.0))")
    assert "4.999999999999999" in out.text  # not 5.0: the planned test must use isclose
    program = ("def q(v, p):\n    v = sorted(v)\n    h = (len(v) - 1) * p\n    lo = floor(h)\n"
               "    hi = min(lo + 1, len(v) - 1)\n    return v[lo] + (h - lo) * (v[hi] - v[lo])\n"
               "def moors(xs):\n    e = [q(xs, k / 8) for k in range(8)]\n"
               "    return ((e[7] - e[5]) + (e[3] - e[1])) / (e[6] - e[2])\n"
               "moors([2.5, -1.0, 0.25, 3.75, 1.5, -0.5, 8.0, 0.0, 4.25, -2.0])")
    out = session._calculate(program)  # amendment 2: a program from the raw inputs
    assert not out.error and "0.8114754098360656" in out.text, out.text
    bad = session._calculate("1 / 0")
    assert bad.error and "ZeroDivisionError" in bad.text
    for _ in range(PlanSession.MAX_CALCULATIONS - 3):
        last = session._calculate("1 + 1")
    assert last.error and "used" in last.text
    assert Sandbox.calls == PlanSession.MAX_CALCULATIONS
    assert (tmp_path / "p" / "calculate-01.json").exists()
    plain = PlanSession(workspace_of(repo, base)(), Scripted([]), tmp_path / "q", GOAL)
    assert "calculate" not in [t.name for t in plain.tools()]


def test_adoption_renames_keys_other_objectives_use_and_is_all_or_nothing(tmp_path):
    """D261 (live 11-23, E3c): the approved six-item plan's item `mad` collided with the
    integrated `mad` of objective numkit-mad-dispute; adoption raised after four items were
    created and dispatched, and `mad` and `moors` were never created."""
    obj = Objectives(tmp_path / "objectives.db")
    try:
        obj.create("old", "an earlier objective")
        obj.add_item("old", "remove-item", "t", "feature",
                     {"objective": "x", "scope": ["a.py"], "checks": ["true"]})
        low = normalize_item({**LOW, "depends_on": ["remove-item"]})
        outcome = {"approved": True, "items": [normalize_item(REMOVE), low], "summary": "s",
                   "round": 1}
        keys = adopt_plan(obj, GOAL, outcome, "0" * 40, SOURCE_ROOTS)
        assert keys == ["remove-item-r1", "low-stock"]
        assert obj.deps("low-stock") == ["remove-item-r1"]
        assert obj.item("remove-item")["objective"] == "old"  # untouched
        assert adopt_plan(obj, GOAL, outcome, "0" * 40, SOURCE_ROOTS) == keys  # idempotent
        assert len(obj.items(GOAL.key)) == 2

        other = Goal("other-goal", "t", "d", GOAL.acceptance)
        calls = []
        real = obj.add_item

        def failing(*args, **kw):
            calls.append(args[1])
            if len(calls) == 2:
                raise ValueError("refused")
            return real(*args, **kw)

        obj.add_item = failing
        with pytest.raises(ValueError):
            adopt_plan(obj, other, {**outcome, "items": [
                normalize_item({**REMOVE, "key": "r2"}),
                normalize_item({**LOW, "key": "l2"})]}, "0" * 40, SOURCE_ROOTS)
        obj.add_item = real
        assert obj.objective("other-goal", missing_ok=True) is None  # nothing half-adopted
        assert obj.item("r2", missing_ok=True) is None
    finally:
        obj.close()


E6_GOAL = """Feature request: z-scores and a check for them, in two new modules.

1. New module `numkit/standardize.py` with `standardize(xs) -> list[float]`: returns z-scores.
2. The scale `s` of `standardize` is the sample standard deviation (divisor n - 1).
3. New module `numkit/standard_check.py` with `is_standardized(zs, tol=1e-9) -> bool`: the
   variance is the population variance (divisor n).
4. Jointly: `is_standardized(standardize(xs))` is True for every valid `xs`.
5. Neither module imports the other.
"""


def test_an_implementer_gets_the_operator_requirements_naming_its_item():
    """D270 (live 11-25, E6, A62): the plan carried neither the joint requirement 4 nor the
    dispute instruction into its two items, and implementers never see the operator's goal;
    each implemented its own convention and the verification failed on the conflict. Each
    item's implementer now gets the numbered requirements that name what it provides
    (whole words: `standardize` is not found inside `is_standardized`), minus the ones its
    task text already quotes."""
    from pipeline_agents.engineering.planner import ITEM_REQUIREMENTS_HEAD, item_requirements

    mine = item_requirements(E6_GOAL, ["numkit/standardize.py::standardize(xs)"])
    assert mine.startswith(ITEM_REQUIREMENTS_HEAD) and "dispute" in mine
    assert [line[:2] for line in mine.split("\n")[1:]] == ["1.", "2.", "4."]
    other = item_requirements(E6_GOAL, ["numkit/standard_check.py::is_standardized(zs, tol)"])
    assert [line[:2] for line in other.split("\n")[1:]] == ["3.", "4."]
    quoted = "The scale `s` of `standardize` is the sample standard deviation (divisor n - 1)."
    assert "\n2." not in item_requirements(E6_GOAL, ["numkit/standardize.py::standardize(xs)"],
                                           issue="Task: ... " + quoted)
    assert item_requirements(E6_GOAL, ["numkit/other.py::Thing.method(self)"]) == ""
    assert item_requirements(E6_GOAL, []) == "" and item_requirements("", ["a.py::f"]) == ""
    qualified = item_requirements("1. Export `numkit.standardize` from the package.\n",
                                  ["numkit/standardize.py::standardize(xs)"])
    assert "1. Export" in qualified



def test_every_implementer_gets_the_requirements_no_item_names(tmp_path):
    """D273 (A62): E6's requirements 5 and 6 named no item's function, so D270 gave them to
    neither implementer; a plan validation rejecting them was measured to reject nearly every
    multi-item plan (49 of 132 requirements). They go to every implementer of the plan."""
    from pipeline_agents.engineering.adapter import engineering_context
    from pipeline_agents.engineering.objectives import Objectives
    from pipeline_agents.engineering.planner import GOAL_WIDE_HEAD, goal_wide_requirements

    plan = ["numkit/standardize.py::standardize(xs)",
            "numkit/standard_check.py::is_standardized(zs, tol)"]
    wide = goal_wide_requirements(E6_GOAL, plan)
    assert wide.startswith(GOAL_WIDE_HEAD) and "dispute" in wide
    assert [line[:2] for line in wide.split("\n")[1:]] == ["5."]
    assert goal_wide_requirements(E6_GOAL, plan, issue="... Neither module imports the "
                                  "other. ...") == ""  # already in the task text
    assert goal_wide_requirements(E6_GOAL, []) == ""  # no symbols: nothing to tell apart
    import inspect

    assert '"plan_contracts"' in inspect.getsource(engineering_context)  # briefed
    obj = Objectives(tmp_path / "objectives.db")
    obj.create("o", "t")
    for key, entry in (("zs", plan[0]), ("zc", plan[1])):
        obj.add_item("o", key, key, "feature", {"objective": "x", "scope": ["numkit/m.py"],
                                                "checks": ["true"],
                                                "record": {"contract": [entry]}})
    obj.add_item("o", "doc", "doc", "feature", {"objective": "y", "scope": ["README"],
                                                "checks": ["true"]})
    assert obj.plan_contracts("o") == plan and obj.plan_contracts("missing") == []
    obj.close()


def test_dispute_decisions_reach_the_replan_and_its_review_as_binding(tmp_path):
    """D271 (live 11-26, E6b, A64): the replan after a failed verification never saw the
    manager's and Flash's decision (Bessel for both items) and chose the population convention
    itself. Decisions are now shown to the planner and the plan review, and a review finding
    may quote a decision's words with basis 'correctness'."""
    from pipeline_agents.engineering.planner import (
        DECISIONS_HEADING,
        PlanReviewSession,
        basis_problem,
    )

    repo = create_repository(tmp_path / "project", TREE)
    base = git(repo, "rev-parse", "refs/heads/main")
    decision = ("message 80 [item zscores]: requirements 2 and 4 conflict -- DECIDED by flash, "
                "message 82: the Bessel convention wins for both modules (divisor n-1)")
    planner = PlanSession(workspace_of(repo, base)(), Scripted([]), tmp_path / "plan", GOAL,
                          brief="OBJECTIVE x", decisions=[decision])  # fmt: skip
    text = planner.task_message()
    assert DECISIONS_HEADING.split("(")[0] in text and "Bessel convention wins" in text
    assert text.index("DISPUTE DECISIONS") < text.index("PROGRESS SO FAR")  # never cut first
    plain = PlanSession(workspace_of(repo, base)(), Scripted([]), tmp_path / "plan2", GOAL)
    assert "DISPUTE DECISIONS" not in plain.task_message()
    plan = {"summary": "s", "items": [normalize_item(REMOVE)], "report": []}
    review = PlanReviewSession(workspace_of(repo, base)(), Scripted([]), tmp_path / "r", GOAL,
                               plan, decisions=[decision])  # fmt: skip
    assert "Bessel convention wins" in review.request()
    assert "correctness finding" in review.request()
    finding = {"item": "remove-item", "problem": "uses divisor n", "change": "use n-1",
               "basis": "correctness", "quote": "the Bessel convention wins for both modules",
               "scenario": "zscores([1,2,3,4,5]) has population variance 1, contradicting it"}
    assert basis_problem(finding, GOAL, plan) != ""  # not in the goal's own words
    assert basis_problem(finding, GOAL, plan, extra=decision) == ""
    assert "Bessel" not in PlanReviewSession(workspace_of(repo, base)(), Scripted([]),
                                             tmp_path / "r2", GOAL, plan).request()
