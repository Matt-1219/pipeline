"""D215: the degeneracy probe in the real sandbox (skipped without Docker and the image)."""

import shutil
import subprocess

import pytest

from pipeline_agents.engineering import rejectability as rj
from pipeline_agents.repository import create_repository, git

REF = '''
def _mean(v):
    return sum(v) / len(v)


def residualize(y, x):
    mx, my = _mean(x), _mean(y)
    beta = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    return [b - (my - beta * mx) - beta * a for a, b in zip(x, y)]


def residual_mean(y, x):
    return _mean(residualize(y, x))


def slope(y, x):
    mx, my = _mean(x), _mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


def eff_n(xs, h):
    n = len(xs)
    if h == 1:
        return float(n)
    return n / (1.0 + sum(xs) ** 2 / (1.0 + sum(v * v for v in xs)))
'''

TESTS = '''
from pkg.stats import residual_mean, slope, eff_n

X = [0.1, -0.2, 0.3, 0.05, -0.15, 0.22, -0.08]


def test_r1_the_residual_mean_is_zero():
    assert abs(residual_mean([2 * v + 0.01 * (-1) ** i for i, v in enumerate(X)], X)) < 1e-9


def test_r2_slope():
    assert abs(slope([2 * v for v in X], X) - 2.0) < 1e-12


def test_r3_effective_n_at_h_one_is_n():
    assert eff_n([1.0, 5.0, 2.0], 1) == 3.0
'''


def _image():
    from pipeline_agents.engineering.testrun import ENGINEERING_IMAGE

    if not shutil.which("docker"):
        return None
    found = subprocess.run(["docker", "image", "inspect", ENGINEERING_IMAGE],
                           capture_output=True).returncode == 0  # fmt: skip
    return ENGINEERING_IMAGE if found else None


@pytest.mark.skipif(_image() is None, reason="needs Docker and the engineering sandbox image")
def test_a_value_invariant_statistic_is_found_and_a_conditional_one_is_not(tmp_path):
    from pipeline_agents.engineering.testrun import Profile, TestService

    repo = create_repository(tmp_path / "project", {"pkg/__init__.py": "", "README.md": "x"})
    base = git(repo, "rev-parse", "HEAD")
    tests = TestService(repo, Profile(style="pytest", image=_image(), timeout=120),
                        tmp_path / "work")  # fmt: skip
    result = rj.check(tests, base, {"pkg/stats.py": REF}, TESTS)
    assert result["ran"], result
    assert [i["function"] for i in result["invariant"]] == ["pkg.stats.residual_mean"]
    assert [i["function"] for i in result["size_only"]] == ["pkg.stats.eff_n"]  # h = 1 identity
    assert "pkg.stats.slope" in result["recorded"]
    assert len(rj.describe(result)) == 1 and "residual_mean" in rj.describe(result)[0]


def test_modules_of_a_reference():
    files = {"src/pkg/a.py": "", "pkg/b.py": "", "tests/test_x.py": "", "pkg/test_y.py": "",
             "pkg/__init__.py": "", "README.md": ""}
    assert sorted(rj.modules_of(files)) == ["pkg", "pkg.a", "pkg.b"]
