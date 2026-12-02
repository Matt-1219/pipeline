"""D220: the model of each coding agent (models.WORKER_ASSIGNMENT) decides the pool topology
(one shared server per worker model) and which server a worker's sessions use."""

from pipeline_agents import agents, models
from pipeline_agents.engineering import driver


def test_the_default_assignment_keeps_the_qualified_topology():
    topo = driver.engineering_topology()
    assert [s["name"] for s in topo] == ["manager", "ornith"]
    assert topo[1]["parallel"] == 6 and topo[1]["ctx_per_slot"] == 32768  # six concurrent
    assert all(m == "ornith-1.5:9b" for n, r, _, m in agents.ROSTER if r == "worker")


def test_a_mixture_shares_one_server_per_model_with_a_slot_per_agent(monkeypatch,
                                                                    extra_worker_models):
    from pipeline_agents import topology

    mix = dict(models.WORKER_ASSIGNMENT)
    mix.update({"worker-1": "gemma-4:26b-a4b-qat-q4", "worker-2": "gemma-4:26b-a4b-qat-q4",
                "worker-3": "gemma-4:26b-a4b-qat-q4"})
    monkeypatch.setattr(models, "WORKER_ASSIGNMENT", mix)
    monkeypatch.setattr(topology, "WORKER_SLOTS", 6)
    topo = {s["name"]: s for s in driver.engineering_topology()}
    assert topo["gemma26b"]["parallel"] == 3 and topo["gemma26b"]["model"] == \
        "gemma-4:26b-a4b-qat-q4"
    assert topo["ornith"]["parallel"] == 3 and topo["ornith"]["reasoning_budget"] == 2048
    from pipeline_agents.pool_runtime import ServerSpec

    for spec in topo.values():  # every server is a valid, pinned pool server
        ServerSpec(**spec).validate()
    assert models.worker_server("gemma-4:26b-a4b-qat-q4") == "gemma26b"
