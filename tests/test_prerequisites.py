"""D155: prerequisites found at dispatch (engineering/prerequisites.py)."""

from types import SimpleNamespace

from pipeline_agents.engineering.prerequisites import find_prerequisites, module_files, packages

FILES = {
    "pkg/__init__.py": "from .table import Table\n",
    "pkg/table.py": "class Table:\n    pass\n",
    "pkg/database.py": "class DB:\n    def __init__(self, *args, **kwargs):\n        pass\n",
}
ERROR_ITEM = {"key": "error", "scope": ["pkg/table.py", "pkg/__init__.py"],
              "objective": "Add `NewError` and export it.", "provides": []}
FLAG_ITEM = {"key": "flag", "scope": ["pkg/database.py"], "provides": [],
             "objective": "Add a `read_only` keyword argument to `DB`."}


def guard(tests, scope=("pkg/table.py",)):
    return {"key": "guard", "scope": list(scope), "objective": "guard writes", "tests": tests,
            "provides": []}


def report(*causes):
    return SimpleNamespace(
        outcomes={f"checks/t.py::test_{i}": "fail" for i in range(len(causes))},
        causes={f"checks/t.py::test_{i}": c for i, c in enumerate(causes)})


def test_an_import_of_a_name_a_sibling_adds_is_a_prerequisite():
    item = guard("from pkg import NewError\n\ndef test_x():\n    pass\n")
    found = find_prerequisites(item, {"error": ERROR_ITEM, "flag": FLAG_ITEM}, FILES)
    assert [k for k, _ in found] == ["error"]
    assert "NewError" in found[0][1]


def test_a_declared_provider_wins_and_existing_or_own_names_are_not_prerequisites():
    declared = {**FLAG_ITEM, "provides": ["pkg/database.py::NewError"]}
    item = guard("from pkg import NewError\n")
    assert [k for k, _ in find_prerequisites(item, {"flag": declared}, FILES)] == ["flag"]
    assert find_prerequisites(guard("from pkg import Table\n"), {"error": ERROR_ITEM}, FILES) == []
    own = guard("from pkg import NewError\n", scope=("pkg/table.py", "pkg/__init__.py"))
    assert find_prerequisites(own, {"error": ERROR_ITEM}, FILES) == []
    assert find_prerequisites(guard("from other import Thing\n"), {"error": ERROR_ITEM},
                              FILES) == []  # fmt: skip


def test_a_failure_inside_a_siblings_file_about_its_new_name_is_a_prerequisite():
    item = guard("from pkg.database import DB\n\ndef test_x():\n    DB(read_only=True)\n")
    run = report({"message": "TypeError: Storage.__init__() got an unexpected keyword argument "
                             "'read_only'", "path": "pkg/database.py", "line": 3})
    found = find_prerequisites(item, {"flag": FLAG_ITEM, "error": ERROR_ITEM}, FILES,
                               run=lambda src: run)  # fmt: skip
    assert [k for k, _ in found] == ["flag"] and "pkg/database.py:3" in found[0][1]


def test_failures_the_item_owns_or_that_name_nothing_a_sibling_adds_are_not_prerequisites():
    item = guard("def test_x():\n    pass\n")
    own = report({"message": "AttributeError: 'Table' has no attribute 'read_only'",
                  "path": "pkg/table.py", "line": 1})
    other = report({"message": "TypeError: unsupported operand type(s) for +: 'int' and 'str'",
                    "path": "pkg/database.py", "line": 3})
    assertion = report({"message": "assert 1 == 2", "path": "pkg/database.py", "line": 3})
    for r in (own, other, assertion):
        assert find_prerequisites(item, {"flag": FLAG_ITEM}, FILES, run=lambda src, r=r: r) == []


def test_layout_helpers():
    assert packages({"pkg/__init__.py": "", "src/lib/__init__.py": "", "a/b/__init__.py": ""}
                    ) == {"pkg", "lib"}  # fmt: skip
    assert "pkg/table.py" in module_files("pkg.table")
    assert "src/pkg/__init__.py" in module_files("pkg")


def test_missing_imported_names_are_stubbed_so_the_tests_reach_existing_code():
    from pipeline_agents.engineering.prerequisites import stub_missing_imports

    src = "import pytest\nfrom pkg import Table, NewError\nfrom pkg.extra import Gone\n"
    out = stub_missing_imports(src, FILES)
    assert "from pkg import Table\n" in out
    assert "class NewError(Exception)" in out and "class Gone(Exception)" in out
    assert "from pkg.extra" not in out
    assert stub_missing_imports("from pkg import Table\n", FILES) == "from pkg import Table\n"
    namespace = {}
    exec(compile(out.replace("from pkg import Table", "Table = object"), "t", "exec"), namespace)
    assert issubclass(namespace["NewError"], Exception)


def test_plan_time_needs_run_the_stubbed_tests_and_name_the_provider():
    from pipeline_agents.engineering.prerequisites import plan_time_needs

    seen = []
    run = report({"message": "TypeError: got an unexpected keyword argument 'read_only'",
                  "path": "pkg/database.py", "line": 3})
    item = guard("from pkg import NewError\n\ndef test_x():\n    pass\n")
    found = plan_time_needs(item, {"flag": FLAG_ITEM}, FILES,
                            lambda src: seen.append(src) or run)  # fmt: skip
    assert [(k, n) for k, n, _ in found] == [("flag", "read_only")]
    assert "class NewError(Exception)" in seen[0] and "on the base" in found[0][2]


def test_d103_repairs_an_edge_reported_with_executed_evidence():
    from pipeline_agents.engineering.planner import repair_dependencies

    items = {"guard": {"depends_on": []}, "flag": {"depends_on": []}}
    problems = ["guard uses read_only, which flag provides, but does not depend on flag (its "
                "test t fails on the base inside pkg/database.py:3 (TypeError: x), ...)"]
    assert repair_dependencies(items, problems) == ["guard now depends on flag"]
    assert items["guard"]["depends_on"] == ["flag"]
