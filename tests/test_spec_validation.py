from pathlib import Path

from pipeline_agents.spec_validation import (
    literal_contradictions,
)

ROOT = Path(__file__).resolve().parents[1]

CONTRADICTORY = '''
import unittest
from m import f, g

class T(unittest.TestCase):
    def test_a(self):
        self.assertEqual(f([1, 2]), 3)
    def test_b(self):
        r = f([1, 2])
        self.assertEqual(r, 4)
    def test_c(self):
        self.assertAlmostEqual(g(2.0)[0], 1.0, delta=1e-12)
        out = g(2.0)
        self.assertAlmostEqual(out[0], 2.0, delta=1e-12)
    def test_d(self):
        with self.assertRaises(ValueError):
            f([])
        self.assertEqual(f([]), 0)
'''

CONSISTENT = '''
import unittest
from m import f

class T(unittest.TestCase):
    def test_a(self):
        self.assertEqual(f([1, 2]), 3)
        self.assertAlmostEqual(f([1, 2]), 3.0000000001, places=6)
        self.assertEqual(len(f([5])), 1)
    def test_b(self):
        with self.assertRaises(ArithmeticError):
            f([0])
        with self.assertRaises(ZeroDivisionError):
            f([0])
        x = [1]
        self.assertEqual(f(x), 1)  # non-literal argument: not keyed
        self.assertEqual(f(x), 2)
'''


def test_literal_contradictions_found():
    errors = literal_contradictions(CONTRADICTORY)
    joined = "\n".join(errors)
    assert "f([1, 2])" in joined and "4" in joined and "3" in joined
    assert "g(2.0)[0]" in joined
    assert "raise ValueError" in joined
    assert len(errors) == 3


def test_consistent_checks_not_flagged():
    # assertAlmostEqual tolerance, subclass-compatible exceptions and non-literal
    # arguments are not contradictions.
    assert literal_contradictions(CONSISTENT) == []






def test_scheduler_refuses_unverified_checks(tmp_path):
    import pytest

    from pipeline_agents.contracts import TaskSpec
    from pipeline_agents.repository import create_repository
    from pipeline_agents.scheduler import Scheduler

    repo = create_repository(tmp_path / "repo.git", {"m.py": "x = 1\n"})
    sched = Scheduler(tmp_path / "rt", repo, lambda *a: None, lambda: None)
    spec = TaskSpec("t/1", "objective", ("m.py",), "cap", "import unittest\n", (), 2)
    with pytest.raises(PermissionError):
        sched.submit(spec, "complex", "manager-research", checks_provenance="unverified")
    assert sched.store.db.execute("SELECT COUNT(*) AS n FROM tasks").fetchone()["n"] == 0
    sched.submit(spec, "complex", "manager-research", checks_provenance="verified")
    ev = sched.store.db.execute("SELECT * FROM events WHERE kind='routed'").fetchone()
    assert "verified" in str(dict(ev))
    sched.close()
