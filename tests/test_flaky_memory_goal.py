"""Persistent flaky-test memory of the regression gate (TestService.known_flaky) and its
display in ``driver status``. Scripted test reports: no container and no model is used."""

import json

import pytest

from pipeline_agents.engineering.driver import status
from pipeline_agents.engineering.testrun import Profile, Regression, TestReport, TestService


class Reruns:
    """A TestService whose confirmation reruns return scripted outcomes, in order."""

    def __init__(self, work, scripted):
        self.service = TestService(work / "repo", Profile(), work / "state")
        queue = list(scripted)
        self.service.run = lambda commit, overlay, files, checks: TestReport(
            True, outcomes=queue.pop(0), reported=True)

    def fail_once(self, test_id) -> Regression:
        """One gate run in which ``test_id`` failed; the service confirms it by reruns."""
        regression = Regression(broken=[test_id])
        report = TestReport(False, outcomes={test_id: "fail"}, reported=True)
        self.service.confirm_broken("deadbeef", None, report, regression)
        return regression


def test_a_failure_that_passes_its_reruns_is_flaky_and_persisted(tmp_path):
    gate = Reruns(tmp_path, [{"suite/test_io.py::test_read": "pass"}] * 2)
    assert gate.service.known_flaky() == {}
    outcome = gate.fail_once("suite/test_io.py::test_read")
    assert outcome.flaky == ["suite/test_io.py::test_read"] and not outcome.broken
    stored = json.loads((tmp_path / "state" / "flaky.json").read_text())
    assert stored == gate.service.known_flaky()
    assert stored["suite/test_io.py::test_read"]["count"] == 1


def test_sightings_accumulate_per_test_across_service_instances(tmp_path):
    gate = Reruns(tmp_path, [{"m.py::slow": "pass"}] * 6 + [{"m.py::net": "pass"}] * 2)
    for _ in range(3):
        gate.fail_once("m.py::slow")
    gate.fail_once("m.py::net")
    fresh = TestService(tmp_path / "repo", Profile(), tmp_path / "state").known_flaky()
    assert {k: v["count"] for k, v in fresh.items()} == {"m.py::slow": 3, "m.py::net": 1}
    assert all(v["last"] > 0 for v in fresh.values())


def test_a_failure_confirmed_by_its_rerun_is_broken_not_flaky(tmp_path):
    gate = Reruns(tmp_path, [{"m.py::real_bug": "fail"}])
    assert gate.fail_once("m.py::real_bug").broken == ["m.py::real_bug"]
    assert gate.service.known_flaky() == {}


@pytest.mark.parametrize("content", ["", "[1, 2", "null"])
def test_a_damaged_record_reads_as_no_flaky_tests(tmp_path, content):
    service = TestService(tmp_path / "repo", Profile(), tmp_path / "state")
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "state" / "flaky.json").write_text(content)
    assert service.known_flaky() == {}


def test_status_reports_the_most_frequent_flaky_tests(tmp_path):
    root = tmp_path / "root"
    record = root / "tests" / "flaky.json"
    record.parent.mkdir(parents=True)
    assert not [x for x in status(root).splitlines() if "flaky" in x]
    counts = {"a.py::t_low": 1, "a.py::t_mid": 3, "b.py::t_top": 9, "b.py::t_two": 8,
              "c.py::t_three": 6, "c.py::t_four": 5, "c.py::t_five": 4}
    record.write_text(json.dumps(
        {k: {"count": n, "last": 2.0} for k, n in counts.items()}))
    shown = [x.strip() for x in status(root).splitlines() if "flaky" in x]
    assert shown[0] == "known flaky tests: 7"
    assert shown[1:] == [f"flaky: {k} (seen {n} times)" for k, n in
                         sorted(counts.items(), key=lambda kv: -kv[1])[:5]]
