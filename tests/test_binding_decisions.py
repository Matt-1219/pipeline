"""Binding decisions: authority, scope, supersession, contradiction, acknowledgement and
enforcement at the gate and at objective verification.

The gate tests use a real repository and run the decision checks with the local Python (a
stand-in for the sandboxed test service, which needs Docker): a later implementation that
passes its own acceptance tests but contradicts a binding decision is rejected.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from pipeline_agents.engineering.binding import (
    ContradictoryDecision,
    DecisionError,
    Decisions,
    brief,
    gate_violations,
    verification_violations,
)
from pipeline_agents.engineering.testrun import TestReport
from pipeline_agents.models import MANAGERS

MANAGER = MANAGERS[0]
ABSOLUTE_ZERO = ("import pytest\nfrom unitconv import UnitError, convert\n\n\n"
                 "def test_below_absolute_zero_is_refused():\n"
                 "    with pytest.raises(UnitError):\n        convert(-1, 'K', 'C')\n")


@pytest.fixture
def reg(tmp_path):
    r = Decisions(tmp_path / "decisions.db")
    yield r
    r.close()


# ---- authority and provenance


def test_coding_agents_and_reviewers_cannot_decide(reg):
    for author in ("worker-1", "reviewer", "peer"):
        with pytest.raises(PermissionError, match="suggestions, not decisions"):
            reg.record("Temperatures below absolute zero are refused.", "physics", author,
                       "manager")
    with pytest.raises(PermissionError):
        reg.record("Temperatures below absolute zero are refused.", "physics", "worker-1",
                   "operator")


def test_a_manager_decision_is_recorded_with_its_provenance(reg):
    d = reg.record("Temperatures below absolute zero are refused.", "physics", MANAGER,
                   "manager", objective="temp", paths=["unitconv/"], checks=ABSOLUTE_ZERO,
                   provenance={"dispute": "t-1"})
    assert d["status"] == "active" and d["authority"] == "manager" and d["author"] == MANAGER
    assert d["paths"] == ["unitconv"] and d["provenance"] == {"dispute": "t-1"}
    assert [h["action"] for h in reg.history(d["id"])] == ["recorded"]
    line = brief([d])[0]
    assert line.startswith(f"#{d['id']} [manager decision by {MANAGER}; preserve; scope: "
                           "unitconv]") and "compliance checks" in line


def test_invalid_decisions_are_refused(reg):
    with pytest.raises(DecisionError, match="do not parse"):
        reg.record("A precise decision text.", "why", "operator", "operator", checks="def (")
    with pytest.raises(DecisionError, match="no test function"):
        reg.record("A precise decision text.", "why", "operator", "operator", checks="X = 1\n")
    with pytest.raises(DecisionError, match="needs compliance checks"):
        reg.record("A precise decision text.", "why", "operator", "operator",
                   enforce="require")


# ---- scope, supersession, contradiction


def test_scope_by_objective_and_paths(reg):
    a = reg.record("Objective A keeps its public names.", "api", "operator", "operator",
                   objective="A")
    root_wide = reg.record("No module imports the network.", "sandbox", "operator", "operator")
    paths = reg.record("The core module stays dependency-free.", "packaging", "operator",
                       "operator", paths=["pkg/core.py"])

    def ids(ds):
        return [d["id"] for d in ds]

    assert ids(reg.active("A")) == [a["id"], root_wide["id"], paths["id"]]
    assert ids(reg.active("B")) == [root_wide["id"], paths["id"]]
    assert ids(reg.active("B", ["pkg/other.py"])) == [root_wide["id"]]
    assert ids(reg.active("B", ["pkg/core.py"])) == [root_wide["id"], paths["id"]]


def test_supersession_needs_equal_or_higher_authority(reg):
    op = reg.record("Absolute zero is allowed exactly.", "physics", "operator", "operator")
    with pytest.raises(PermissionError, match="cannot supersede"):
        reg.record("Absolute zero is refused too.", "simpler", MANAGER, "manager",
                   supersedes=op["id"])
    mgr = reg.record("Parse errors name the bad token.", "ux", MANAGER, "manager")
    new = reg.record("Parse errors name the bad token and its position.", "ux", "operator",
                     "operator", supersedes=mgr["id"])
    assert reg.decision(mgr["id"])["status"] == "superseded"
    assert reg.decision(mgr["id"])["superseded_by"] == new["id"]
    assert mgr["id"] not in [d["id"] for d in reg.active()]  # a stale decision binds nothing


def test_a_contradicting_decision_is_refused_unless_it_supersedes(reg):
    first = reg.record("format_quantity uses two decimals by default.", "goal", MANAGER,
                       "manager", checks="def test_two():\n"
                       "    assert format_quantity(1, 'm') == '1.00 m'\n")
    contrary = "def test_one():\n    assert format_quantity(1, 'm') == '1.0 m'\n"
    with pytest.raises(ContradictoryDecision, match=f"contradicts active decision {first['id']}"):
        reg.record("format_quantity uses one decimal.", "shorter", MANAGER, "manager",
                   checks=contrary)
    second = reg.record("format_quantity uses one decimal.", "shorter", MANAGER, "manager",
                        checks=contrary, supersedes=first["id"])
    assert [d["id"] for d in reg.active()] == [second["id"]]


def test_revocation_needs_authority_and_a_reason(reg):
    d = reg.record("No module imports the network.", "sandbox", "operator", "operator")
    with pytest.raises(PermissionError):
        reg.revoke(d["id"], MANAGER, "manager", "not needed")
    with pytest.raises(DecisionError):
        reg.revoke(d["id"], "operator", "operator", " ")
    reg.revoke(d["id"], "operator", "operator", "the sandbox has no network anyway")
    assert reg.active() == []


def test_survives_a_restart(tmp_path):
    r = Decisions(tmp_path / "d.db")
    d = r.record("No module imports the network.", "sandbox", "operator", "operator")
    r.acknowledge([d["id"]], "engineering.x", 2, "worker-1")
    r.close()
    again = Decisions(tmp_path / "d.db")
    assert [x["id"] for x in again.active()] == [d["id"]]
    assert again.acknowledged("engineering.x") == [d["id"]]
    again.close()


# ---- enforcement: the gate and verification (real repository, local test runs)


def _commit(repo_dir: Path, files: dict, message: str) -> str:
    for path, text in files.items():
        target = repo_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", message],
                   cwd=repo_dir, check=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True,
                          capture_output=True, text=True).stdout.strip()


class LocalTests:
    """Runs check files against a commit with the local Python (trusted test code only)."""

    def __init__(self, repo: Path, scratch: Path):
        self.repo, self.scratch, self.work = repo, scratch, scratch

    def run(self, commit, overlay, files, checks=None, probe=None):
        d = Path(tempfile.mkdtemp(dir=self.scratch))
        archive = subprocess.run(["git", "archive", commit], cwd=self.repo, check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(d)], input=archive, check=True)
        (d / "checks").mkdir()
        for name, text in (checks or {}).items():
            (d / "checks" / name).write_text(text)
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "-p",
                              "no:cacheprovider", "checks"], cwd=d, capture_output=True,
                             text=True).stdout
        outcomes = {}
        for line in out.splitlines():
            for word, outcome in (("PASSED ", "pass"), ("FAILED ", "fail"), ("ERROR ", "error")):
                if line.startswith(word):
                    outcomes[line[len(word):].split(" ")[0]] = outcome
        return TestReport(False, outcomes, reported=True)


UNITCONV = Path(__file__).resolve().parents[1] / "examples" / "projects" / "unitconv"
KELVIN = ("\n\n_linear_convert = convert\n\n\ndef convert(value, src, dst):\n"
          "{guard}"
          "    if src == dst == 'K':\n        return float(value)\n"
          "    if {{src, dst}} == {{'K', 'C'}}:\n"
          "        return value - 273.15 if src == 'K' else value + 273.15\n"
          "    return _linear_convert(value, src, dst)\n")
GUARD = "    if src == 'K' and value < 0:\n        raise UnitError('below absolute zero')\n"


def _core(files, guarded: bool) -> str:
    return files["unitconv/core.py"] + KELVIN.format(guard=GUARD if guarded else "")


@pytest.fixture
def project(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    files = {str(p.relative_to(UNITCONV)): p.read_text() for p in UNITCONV.rglob("*.py")
             if "__pycache__" not in p.parts}
    # the base honours the decision: kelvin exists and negative kelvin is refused
    base = _commit(repo, {**files, "unitconv/core.py": _core(files, guarded=True)}, "base")
    return repo, base, files


def test_a_later_change_that_contradicts_a_binding_decision_is_rejected(project, tmp_path):
    repo, base, files = project
    tests = LocalTests(repo, tmp_path)
    # the candidate drops the guard: an ordinary suite that does not test it still passes
    candidate = _commit(repo, {"unitconv/core.py": _core(files, guarded=False)}, "simplify")
    reg = Decisions(tmp_path / "decisions.db")
    d = reg.record("Temperatures below absolute zero are refused with UnitError.", "physics",
                   MANAGER, "manager", checks=ABSOLUTE_ZERO)
    changed = ["unitconv/core.py"]
    violations = gate_violations(tests, base, candidate, reg.active(None, changed), changed)
    assert [v["decision"] for v in violations] == [d["id"]]
    assert violations[0]["tests"] == ["test_below_absolute_zero_is_refused"]
    assert violations[0]["why"] == "they pass on the base and fail on the change"
    # the operator supersedes it (negative kelvin allowed): the same change now complies
    reg.record("Negative kelvin is allowed (a deliberate extension).", "new requirement",
               "operator", "operator", supersedes=d["id"])
    assert gate_violations(tests, base, candidate, reg.active(None, changed), changed) == []
    reg.close()


def test_a_decision_the_base_does_not_meet_does_not_block_unrelated_work(project, tmp_path):
    """``preserve``: only a change that breaks it is rejected; ``require``: only work in its
    paths must meet it."""
    repo, base, files = project
    tests = LocalTests(repo, tmp_path)
    unrelated = _commit(repo, {"README.md": "docs\n"}, "docs")
    reg = Decisions(tmp_path / "decisions.db")
    reg.record("format_quantity exists and uses two decimals.", "goal", "operator", "operator",
               checks="from unitconv import format_quantity\n\n\ndef test_fmt():\n"
               "    assert format_quantity(1, 'm') == '1.00 m'\n", enforce="require",
               paths=["unitconv/core.py"])
    assert gate_violations(tests, base, unrelated, reg.active(), ["README.md"]) == []
    touching = _commit(repo, {"unitconv/core.py": _core(files, guarded=True) + "\n# touch\n"},
                       "touch core")
    found = gate_violations(tests, unrelated, touching, reg.active(), ["unitconv/core.py"])
    assert found and found[0]["why"] == "required in the paths this change touches"
    reg.close()


def test_verification_fails_while_a_decision_in_scope_fails_on_main(project, tmp_path):
    repo, base, files = project
    tests = LocalTests(repo, tmp_path)
    reg = Decisions(tmp_path / "decisions.db")
    reg.record("Temperatures below absolute zero are refused with UnitError.", "physics",
               MANAGER, "manager", checks=ABSOLUTE_ZERO, objective="temp")
    assert verification_violations(tests, base, reg.active("temp")) == []
    broken = _commit(repo, {"unitconv/core.py": _core(files, guarded=False)}, "drop the guard")
    found = verification_violations(tests, broken, reg.active("temp"))
    assert found and found[0]["why"] == "fails on main"
    reg.close()


def test_dispatch_delivers_and_acknowledges_the_decisions_in_scope(tmp_path):
    import json

    from pipeline_agents.engineering.objectives import Objectives
    from pipeline_agents.engineering.planner import Goal, adopt_plan, normalize_item

    obj = Objectives(tmp_path / "objectives.db")
    reg = Decisions(tmp_path / "decisions.db")
    d = reg.record("Removing stock never makes a count negative.", "invariant", MANAGER,
                   "manager", objective="g", paths=["src/inv"])
    reg.record("Another objective's rule, not this one's.", "other", "operator", "operator",
               objective="other")
    goal = Goal("g", "Goal", "1. Remove stock.", "def test_goal():\n    pass\n")
    item = normalize_item({"key": "remove-item", "title": "Remove", "kind": "feature",
                           "objective": "Add Store.remove.", "scope": ["src/inv/store.py"],
                           "provides": [], "uses": [], "depends_on": [],
                           "tests": "def test_r():\n    pass\n", "tier": "worker"})
    adopt_plan(obj, goal, {"approved": True, "items": [item], "summary": "s"}, "0" * 40,
               ("src",))
    records = []

    class Sched:
        def submit_engineering(self, task, tier, manager, record, checks_provenance):
            records.append(record)

    assert obj.dispatch("g", Sched()) == ["remove-item"]
    assert records[0]["binding_decisions"] == brief([reg.decision(d["id"])])
    assert reg.acknowledged("remove-item") == [d["id"]]
    assert "binding_decisions" not in json.loads(obj.item("remove-item")["spec"])["record"]
    reg.close()
    obj.close()


def test_the_implementer_task_text_shows_binding_decisions():
    from pipeline_agents.engineering.session import EngineeringTask

    assert "binding" in EngineeringTask.__dataclass_fields__


def test_the_gate_rejects_a_change_whose_acceptance_tests_pass_but_contradicts_a_decision(
        project, tmp_path):
    """The engineering gate: acceptance passes, the decision's checks decide on their own."""
    from types import SimpleNamespace

    from pipeline_agents.engineering.adapter import EngineeringGate
    from pipeline_agents.repository import worktree

    repo, base, files = project
    work = tmp_path / "w"
    worktree(repo, work, base)
    (work / "unitconv" / "core.py").write_text(_core(files, guarded=False))
    subprocess.run(["git", "add", "-A"], cwd=work, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"],
                   cwd=work, check=True)

    class Tests(LocalTests):
        def evaluate(self, commit, overlay, targets, checks, base=None):
            report = SimpleNamespace(counts={"pass": 3, "fail": 0, "error": 0, "skip": 0})
            return SimpleNamespace(passed=True, render=lambda n: "PASSED", report=report,
                                   required_missing=[], as_record=lambda: {},
                                   regression=SimpleNamespace(broken=[], fixed=[]))

    reg = Decisions(tmp_path / "decisions.db")
    d = reg.record("Temperatures below absolute zero are refused with UnitError.", "physics",
                   MANAGER, "manager", checks=ABSOLUTE_ZERO)
    recorded = []
    gate = EngineeringGate(Tests(repo, tmp_path), probes=False,
                           binding=lambda checks_dir, changed: (
                               reg.active(None, changed),
                               lambda ds, vs, c: recorded.append((len(ds), len(vs)))))
    checks = tmp_path / "checks" / "task-1"
    checks.mkdir(parents=True)
    (checks / "test_acceptance.py").write_text("def test_x():\n    pass\n")
    result = gate.check(work, checks)
    assert not result.passed
    assert f"BINDING DECISION VIOLATED: #{d['id']} (manager)" in result.output
    assert recorded == [(1, 1)]
    without = EngineeringGate(Tests(repo, tmp_path), probes=False)
    assert without.check(work, checks).passed  # the ordinary checks alone would accept it
    reg.close()
