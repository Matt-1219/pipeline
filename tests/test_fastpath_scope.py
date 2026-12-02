"""D205: a direct plan's scope includes a new module the goal names (live 2026-11-20: both
direct-arm goals created a module and were scoped to unrelated existing files)."""

from pipeline_agents.engineering.fastpath import new_modules, scope_for

SOURCES = {
    "numkit/__init__.py": "",
    "numkit/bs.py": "def bs_mean(x):\n    return x\n\ndef t_stat(x):\n    return 0\n",
    "numkit/effective_n.py": "def effective_n(n, h):\n    return n / h\n",
    "numkit/serial.py": "def autocorr(x, k):\n    return 0\n",
}

# the opening of two recorded goals of a statistics library
T_TAIL = ("Feature request: a standard-library-only module numkit/student_t.py giving the exact "
          "Student-t tail probability at real (possibly fractional) degrees of freedom, so the "
          "spanning verdict can turn a t-statistic into a p-value without scipy.\n\nRequirements:"
          "\n1. Public functions in module numkit.student_t: t_cdf(x, nu) -> float, t_sf(x, nu)")
INCR = ("Feature request: module numkit/spanning_infer.py exposing the significance half of the "
        "spanning verdict: the overlap-corrected t-statistic of a residualized candidate signal "
        "and its effective degrees of freedom, both built on the ALREADY VERIFIED "
        "numkit.effective_n.effective_n.\n\nRequirements:\n1. incremental_t(residual, h) -> float.")


def test_the_new_module_of_t_tail_exact_is_its_scope():
    scope = scope_for(SOURCES, T_TAIL, "Exact Student-t CDF/survival/two-sided p at real "
                      "(fractional) degrees of freedom")
    assert scope == ["numkit/student_t.py"]


def test_the_new_module_of_incr_t_dof_comes_first_with_the_module_it_builds_on():
    scope = scope_for(SOURCES, INCR, "Overlap-corrected incremental-alpha t-statistic and "
                      "degrees of freedom")
    assert scope == ["numkit/spanning_infer.py", "numkit/effective_n.py"]


def test_dotted_names_resolve_to_the_module_not_its_members():
    found = new_modules(SOURCES, "add numkit.robust_cov.ledoit_wolf(x) and use numkit.bs.t_stat")
    assert found == ["numkit/robust_cov.py"]


def test_no_new_module_outside_an_existing_package_and_never_a_test_file():
    text = ("see e.g. numpy.linalg and tests/test_new.py, numkit/test_x.py, otherpkg/mod.py, "
            "i.e. nothing new; version 3.12")
    assert new_modules(SOURCES, text) == []


def test_existing_behaviour_is_unchanged_when_no_new_module_is_named():
    assert scope_for(SOURCES, "fix the bias of bs_mean for short samples", "bs bias") == [
        "numkit/bs.py"]
    assert scope_for(SOURCES, "change numkit/serial.py to accept tuples", "tuples") == [
        "numkit/serial.py"]


def test_a_test_file_the_goal_repairs_is_in_its_direct_scope(tmp_path):
    """D239 (live 11-21): `numkit-effective-n-tests-repair` was scoped to numkit/effective_n.py
    only (the sources exclude tests by design) and its implementer could not write the file it
    repairs; a named test file that exists on main now enters the scope first."""
    import json

    from pipeline_agents.engineering.fastpath import named_test_files
    from pipeline_agents.repository import create_repository, git

    root = tmp_path / "root"
    create_repository(root, {**SOURCES, "tests/test_effective_n.py": "def test_x():\n    pass\n"})
    (root / "engineering.json").write_text(json.dumps({}))
    base = git(root / "repo.git", "rev-parse", "refs/heads/main")
    text = ("Repair: tests/test_effective_n.py does not test numkit.effective_n; "
            "tests/test_missing.py is not there.")
    assert named_test_files(root, base, text) == ["tests/test_effective_n.py"]
    assert named_test_files(root, base, "fix numkit/bs.py") == []


TINY = {
    "tinydb/__init__.py": "",
    "tinydb/chainlog.py": "class ChainLog:\n    def append(self, payload):\n        pass\n",
    "tinydb/contract.py": ("class RecordContract:\n    pass\n\n"
                           "class RecordContractError(ValueError):\n    pass\n"),
    "tinydb/canonical.py": ("def canonical_json(obj):\n    pass\n\n"
                            "def content_digest(obj):\n    pass\n"),
    "tinydb/table.py": "class Table:\n    pass\n",
}

# the opening of the recorded Flash goal (runs/eng-1113-tinydb/goals/chainlog-contract-append.json)
APPEND = ("Feature request: `ChainLog` accepts an optional `RecordContract` and refuses to store a "
          "payload that violates it.\n\nRequirements:\n1. `ChainLog.__init__(self, table, "
          "contract=None)`: *contract* must be a `tinydb.contract.RecordContract` instance or "
          "`None`. `ChainLog.contract` is a read-only property.\n2. With a contract set, "
          "`append(payload)` validates: if `contract.check(payload)` is non-empty it raises "
          "`RecordContractError`; `table.all()` is unchanged.\n3. `digest == content_digest(record "
          "without 'digest')`.\n4. a non-JSON-compatible value still raises `TypeError` from "
          "`canonical_json`.")


def test_a_quoted_class_the_goal_changes_is_in_scope_even_when_another_module_is_named():
    """D251 (live 11-23): `chainlog-contract-append` names `tinydb.contract.RecordContract` by
    module, so the definition fallback never ran and the scope was tinydb/contract.py only; its
    implementer could not write tinydb/chainlog.py, where every change belongs (report_blocker)."""
    scope = scope_for(TINY, APPEND, "ChainLog record-contract enforcement on append")
    assert set(scope) == {"tinydb/chainlog.py", "tinydb/contract.py", "tinydb/canonical.py"}


def test_unquoted_prose_words_do_not_widen_a_named_scope():
    text = "change tinydb/contract.py so that a Table check reports every violation"
    assert scope_for(TINY, text, "contract check") == ["tinydb/contract.py"]


def test_named_modules_come_before_quoted_definitions_which_follow_first_mention():
    text = ("change tinydb/table.py: use `content_digest` in `ChainLog`, raise "
            "`RecordContractError`")
    assert scope_for(TINY, text, "x") == ["tinydb/table.py", "tinydb/canonical.py",
                                          "tinydb/chainlog.py", "tinydb/contract.py"]


def test_a_package_export_the_visible_tests_require_brings_in_the_init():
    """D268 (live 11-24, message 66): admission-cost-join's visible test asserts
    `numkit.admission_report is admission_report` and `"admission_report" in numkit.__all__`;
    the direct plan's scope came from the description (which never says "export") and lacked
    numkit/__init__.py, so the implementer could not pass its own visible test."""
    from pipeline_agents.engineering.fastpath import package_exports

    sources = {"numkit/__init__.py": "from .spanning_report import spanning_section\n"
                                     "__all__ = ['spanning_section']\n",
               "numkit/admission.py": "", "numkit/costs.py": "def net(x):\n    pass\n"}
    tests = ("import numkit\nfrom numkit import costs\n"
             "from numkit.admission import admission_report\n"
             "\n\ndef test_r7():\n    assert numkit.admission_report is admission_report\n"
             "    assert 'admission_report' in numkit.__all__\n"
             "    assert numkit.spanning_section\n")
    assert package_exports(sources, tests) == ["numkit/__init__.py"]
    # names the package already provides, or submodules, need no change to __init__
    already = ("import numkit\n\n\ndef test():\n"
               "    assert numkit.spanning_section and numkit.costs\n")
    assert package_exports(sources, already) == []
    assert package_exports(sources, "from numkit import admission_report\n") == [
        "numkit/__init__.py"]



def test_names_re_exported_by_a_star_import_need_no_init_change():
    from pipeline_agents.engineering.fastpath import package_exports

    sources = {"vol/__init__.py": "from vol.schema_builder import *\nfrom vol.error import *\n",
               "vol/schema_builder.py": "class Schema:\n    pass\n",
               "vol/error.py": "class Invalid(Exception):\n    pass\n"}
    tests = "from vol import Schema, Invalid\nfrom vol.luhn import luhn\n"
    assert package_exports(sources, tests) == []
    assert package_exports(sources, tests + "from vol import luhn\n") == ["vol/__init__.py"]
