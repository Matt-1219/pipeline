"""D212: the benchmark registry, intervals and the smoke's refusals (no model is loaded here)."""

import json

import pytest

from pipeline_agents.bench import core
from pipeline_agents.campaign import governor as gv
from pipeline_agents.context_pack import HIDDEN_MARKER
from pipeline_agents.engineering.objectives import Objectives


def test_the_registry_keeps_verified_goals_with_hidden_tests_and_at_most_two_items(tmp_path):
    root = tmp_path / "runs" / "eng-x"
    (root / "goals").mkdir(parents=True)
    acc = "def test_a():\n    pass\n" + HIDDEN_MARKER + "\ndef test_b():\n    pass\n"
    for key, items, hidden in (("ok", 1, True), ("big", 3, True), ("open", 1, False),
                               ("unverified", 2, True)):
        (root / "goals" / f"{key}.json").write_text(json.dumps(
            {"key": key, "max_items": items, "description": key,
             "acceptance": acc if hidden else "def test_a():\n    pass\n"}))
        (root / "goals" / f"{key}.base").write_text("b" * 40)
    obj = Objectives(root / "objectives.db")
    for key in ("ok", "big", "open", "unverified"):
        obj.create(key, key)
        if key != "unverified":
            obj.db.execute("UPDATE objectives SET state='done' WHERE key=?", (key,))
    obj.close()
    tasks = core.collect(tmp_path, roots=("eng-x",))
    assert [t["key"] for t in tasks] == ["ok"]
    t = tasks[0]
    assert t["split"] in ("dev", "holdout") and t["base"] == "b" * 40
    assert "acceptance" not in t and len(t["acceptance_sha256"]) == 64  # hashes, never tests


def test_wilson_interval():
    assert core.wilson(0, 0) == (0.0, 1.0)
    lo, hi = core.wilson(7, 10)
    assert 0.39 < lo < 0.40 and 0.89 < hi < 0.90


@pytest.mark.usefixtures("extra_worker_models")
def test_smoke_refuses_quarantined_and_unaffordable_models_before_loading(tmp_path, monkeypatch):
    (tmp_path / "runs" / "campaign").mkdir(parents=True)
    started = []
    monkeypatch.setattr(core, "start_pool", lambda *a, **k: started.append(a))
    monkeypatch.setattr(core.time, "sleep", lambda s: None)
    gv.quarantine(tmp_path / "runs" / "campaign", "gemma-4:12b-it-q8:p1:c32768", "test")
    out = core.smoke(tmp_path, "gemma-4:12b-it-q8")
    assert out["refused"] == "quarantined" and not started
    monkeypatch.setattr(gv, "read_sample", lambda: {"t": 0.0, "available": 30 * gv.GIB,
                                                    "swap_used": 0, "oom_kill": 0})
    monkeypatch.setattr(gv.Governor.__init__, "__defaults__", (gv.read_sample, gv.time.time))
    out = core.smoke(tmp_path, "gemma-4:26b-a4b-qat-q4")
    assert "refused" in out and not started


def test_the_comparison_excludes_infrastructure_and_applies_d223(tmp_path):
    from pipeline_agents.bench import compare as cmp

    def write(name, rows):
        d = tmp_path / name
        d.mkdir()
        (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        return d

    inc = write("inc", [{"task": "a", "trial": 0, "verified": True, "seconds": 100},
                        {"task": "b", "trial": 0, "verified": False, "seconds": 50},
                        {"task": "c", "trial": 0, "status": "error", "verified": False,
                         "error": "InfrastructureFailure: model server unreachable"}])
    cand = write("cand", [{"task": "a", "trial": 0, "verified": True, "seconds": 40},
                          {"task": "b", "trial": 0, "verified": True, "seconds": 60}])
    out = cmp.compare(inc, cand)
    assert out["incumbent"]["attempts"] == 2 and out["incumbent"]["infrastructure_excluded"] == [
        "c#t0"]
    assert out["candidate"]["rate"] == 1.0 and out["d223_checks_on_this_split"] == {
        "1_rate_not_worse": True, "3_throughput": True}
