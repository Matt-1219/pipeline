"""The shipped example goals are self-consistent: their tests fail on the example projects, pass
on the reference solutions, and their hidden holdouts are excluded from what models may see.
(Simulated: no model is involved.)"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline_agents.context_pack import HIDDEN_MARKER, visible_checks
from pipeline_agents.engineering.planner import Goal

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# (project, goal key, reference directory under examples/goals/reference)
CASES = [("unitconv", "unitconv-temperature", "unitconv"), ("slugkit", "slugkit-slugs", "slugkit"),
         ("slugkit", "slugkit-word-tools", "slugkit-word-tools")]


def _goal(key) -> Goal:
    return Goal.from_dict(json.loads((EXAMPLES / "goals" / f"{key}.json").read_text()))


def _pytest(folder: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "-o", "addopts=", "tests"], cwd=folder, capture_output=True,
                          text=True, timeout=120)  # fmt: skip


def _project(tmp_path, project, key, reference=None) -> Path:
    work = tmp_path / ("ref" if reference else "base")
    shutil.copytree(EXAMPLES / "projects" / project, work)
    if reference:
        for f in (EXAMPLES / "goals" / "reference" / reference).glob("*.py"):
            shutil.copy(f, work / project / f.name)
    (work / "tests" / "test_goal.py").write_text(_goal(key).acceptance)
    return work


@pytest.mark.parametrize("project, key, ref", CASES)
def test_the_goal_is_recorded_with_a_hidden_holdout(project, key, ref):
    goal = _goal(key)
    assert HIDDEN_MARKER in goal.acceptance
    visible = visible_checks(goal.acceptance)
    assert "test_holdout_" not in visible and "def test_" in visible
    assert goal.visible == visible and goal.max_items == 2


@pytest.mark.parametrize("project, key, ref", CASES)
def test_the_goal_fails_on_the_project_and_passes_on_the_reference(tmp_path, project, key,
                                                                  ref):
    base = _pytest(_project(tmp_path, project, key))
    assert base.returncode != 0  # failing or not importable on the base project
    ref = _pytest(_project(tmp_path, project, key, reference=ref))
    assert ref.returncode == 0, ref.stdout[-2000:]
