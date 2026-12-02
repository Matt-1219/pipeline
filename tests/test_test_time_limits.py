"""D161: per-test time limits in the sandboxed test harness.

Live 2026-11-17: one hanging cancellation test made every test run of cachetools' repair
sessions take the full 305 s and report nothing ("the run did not report (crash or forged
marker)"); two implementation attempts were spent waiting. A hanging test now fails alone,
with its cause, and the rest of the run reports.
"""

import subprocess
from pathlib import Path

import pytest

from pipeline_agents.engineering.testrun import ENGINEERING_IMAGE, Profile, TestReport, TestSandbox


def _image():
    found = subprocess.run(["docker", "image", "inspect", ENGINEERING_IMAGE],
                           capture_output=True).returncode == 0  # fmt: skip
    if not found:
        pytest.skip("the engineering sandbox image is not built on this host")
    return ENGINEERING_IMAGE


def _workspace(tmp_path, name, source):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / name).write_text(source)
    return ws


ASYNC_HANG = '''import asyncio, time


def test_cancelled_waiter_hangs():
    async def main():
        future = asyncio.get_running_loop().create_future()
        await future  # never resolved: the shape of the cachetools hang
    asyncio.run(main())


def test_busy_loop():
    while True:
        try:
            time.sleep(0.01)
        except Exception:  # a broad handler does not swallow the limit
            pass


def test_after_the_hangs():
    assert 1 + 1 == 2
'''


@pytest.mark.docker
def test_hanging_pytest_tests_fail_alone_and_the_run_reports(tmp_path):
    ws = _workspace(tmp_path, "test_hang.py", ASYNC_HANG)
    profile = Profile(style="pytest", image=_image(), timeout=120, test_timeout=3)
    report = TestSandbox(profile).run(ws, ["tests"])
    assert report.reported and not report.timed_out and report.stopped is None, report.output
    assert report.outcomes == {"tests/test_hang.py::test_cancelled_waiter_hangs": "fail",
                               "tests/test_hang.py::test_busy_loop": "fail",
                               "tests/test_hang.py::test_after_the_hangs": "pass"}
    assert report.timed_out_tests == ["tests/test_hang.py::test_busy_loop",
                                      "tests/test_hang.py::test_cancelled_waiter_hangs"]
    cause = report.causes["tests/test_hang.py::test_cancelled_waiter_hangs"]["message"]
    assert "did not finish within 3 s" in cause
    assert report.elapsed < 60
    assert "2 test(s) did not finish within the per-test time limit" in report.summary()


UNITTEST_HANG = '''import threading, unittest


class Waits(unittest.TestCase):
    def test_waits_forever(self):
        threading.Event().wait()

    def test_fine(self):
        self.assertTrue(True)
'''


@pytest.mark.docker
def test_hanging_unittest_tests_fail_alone(tmp_path):
    ws = _workspace(tmp_path, "test_wait.py", UNITTEST_HANG)
    profile = Profile(style="unittest", image=_image(), timeout=120, test_timeout=3)
    report = TestSandbox(profile).run(ws, ["tests"])
    assert report.reported and report.stopped is None, report.output
    assert report.outcomes == {"tests/test_wait.py::Waits::test_waits_forever": "error",
                               "tests/test_wait.py::Waits::test_fine": "pass"}
    assert report.timed_out_tests == ["tests/test_wait.py::Waits::test_waits_forever"]


UNINTERRUPTIBLE = '''import signal, time


def test_first():
    assert True


def test_blocks_the_alarm():
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
    time.sleep(600)


def test_never_runs():
    assert True
'''


@pytest.mark.docker
def test_a_test_the_limit_cannot_interrupt_stops_the_run_with_a_report(tmp_path):
    ws = _workspace(tmp_path, "test_block.py", UNINTERRUPTIBLE)
    profile = Profile(style="pytest", image=_image(), timeout=120, test_timeout=2)
    report = TestSandbox(profile).run(ws, ["tests"])
    assert report.reported and report.stopped == "hang", report.output
    assert report.outcomes == {"tests/test_block.py::test_first": "pass",
                               "tests/test_block.py::test_blocks_the_alarm": "fail"}
    assert report.timed_out_tests == ["tests/test_block.py::test_blocks_the_alarm"]
    assert not report.ok and report.elapsed < 60
    assert "could not be interrupted" in report.summary()


SLOW_SUITE = '''import time
import pytest


@pytest.mark.parametrize("i", range(30))
def test_slow(i):
    time.sleep(1)
'''


@pytest.mark.docker
def test_the_run_budget_reports_what_ran_before_the_container_is_killed(tmp_path):
    ws = _workspace(tmp_path, "test_slow.py", SLOW_SUITE)
    profile = Profile(style="pytest", image=_image(), timeout=20, test_timeout=10)
    report = TestSandbox(profile).run(ws, ["tests"])
    assert report.reported and report.stopped == "budget" and not report.timed_out, report.output
    assert 5 <= report.counts["pass"] < 30
    assert not report.ok
    assert "reached its time limit" in report.summary()


def test_a_killed_container_is_reported_as_timed_out_not_as_a_crash():
    def runner(args, timeout, name):
        return 137, "no marker"

    report = TestSandbox(Profile(timeout=0), runner=runner).run(Path("/nonexistent"), ["tests"])
    assert report.timed_out and "TIMED OUT" in report.summary()
    assert "crash" not in report.summary()


def test_a_passing_report_mentions_no_time_limit():
    report = TestReport(True, outcomes={"a": "pass"}, reported=True)
    assert report.timed_out_tests == [] and "time limit" not in report.summary()
