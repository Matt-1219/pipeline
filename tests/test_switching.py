"""Pool <-> General switching order and failure handling (fixtures; no models)."""

import json

import pytest

from pipeline_agents.switching import SwitchError, strategic_window


class Fake:
    def __init__(self, log, name, fail_start=False, reclaimed=True):
        self.log, self.name, self.fail_start, self.reclaimed = log, name, fail_start, reclaimed

    def start(self):
        self.log.append(f"{self.name}.start")
        if self.fail_start:
            raise RuntimeError("load failed")

    def stop(self):
        self.log.append(f"{self.name}.stop")
        return {"state": "stopped", "reclaimed": self.reclaimed}


def window(
    tmp_path, log, work=lambda rt: "plan", runtime_fails=False, drained=True, reclaimed=True
):
    return strategic_window(
        Fake(log, "pool", reclaimed=reclaimed), ["topology"], work,
        lambda timeout: log.append("quiesce") or drained, tmp_path / "ledger.jsonl",
        lambda topology: Fake(log, "pool2"), lambda: Fake(log, "flash", fail_start=runtime_fails),
    )  # fmt: skip


def test_normal_window_order_and_ledger(tmp_path):
    log = []
    result, pool = window(tmp_path, log)
    assert result == "plan" and pool.name == "pool2"
    assert log == ["quiesce", "pool.stop", "flash.start", "flash.stop", "pool2.start"]
    phases = [json.loads(x)["phase"] for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert phases[-1] == "pool_restored" and "strategic_ready" in phases


def test_failed_load_or_work_still_restores_pool(tmp_path):
    for kwargs in ({"runtime_fails": True}, {"work": lambda rt: 1 / 0}):
        log = []
        with pytest.raises(SwitchError, match="pool restored"):
            window(tmp_path, log, **kwargs)
        assert log[-2:] == ["flash.stop", "pool2.start"]


def test_refuses_when_not_drained_or_not_reclaimed(tmp_path):
    log = []
    with pytest.raises(SwitchError, match="drain"):
        window(tmp_path, log, drained=False)
    assert "pool.stop" not in log
    log = []
    with pytest.raises(SwitchError, match="reclaimed"):
        window(tmp_path, log, reclaimed=False)
    assert "flash.start" not in log
