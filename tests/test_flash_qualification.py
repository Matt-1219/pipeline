"""Flash qualification guard logic (pure; no runtime load, not inference evidence)."""

import json

from pipeline_agents import flash_qualification as fq

GIB = 2**30
BASE = {"available": 118 * GIB, "swap_used": 14 * 2**20, "oom_kill": 5}


def sample(**overrides):
    return {**BASE, **overrides}


def test_abort_criteria_match_adr_008():
    assert fq.FLOOR == 20 * GIB and fq.SWAP_GROWTH == 2 * GIB and fq.LOAD_DEADLINE == 600
    assert fq.breach(sample(), BASE, ready=False, elapsed=10) is None
    assert fq.breach(sample(available=19 * GIB), BASE, True, 10) == "memory_floor"
    swap = BASE["swap_used"] + 2 * GIB + 1
    assert fq.breach(sample(swap_used=swap), BASE, True, 10) == "swap_growth"
    assert fq.breach(sample(oom_kill=6), BASE, True, 10) == "kernel_oom"
    assert fq.breach(sample(), BASE, ready=False, elapsed=601) == "load_deadline"
    assert fq.breach(sample(), BASE, ready=True, elapsed=601) is None
    assert fq.breach(sample(), BASE, ready=True, elapsed=fq.MAX_WALL + 1) == "max_wall"


def test_server_binds_loopback_only():
    import inspect

    source = inspect.getsource(fq.watch)
    assert '"--host", "127.0.0.1"' in source and "0.0.0.0" not in source


def plan(tasks):
    return json.dumps({"tasks": tasks, "rationale": "r"})


def task(i, deps=(), acceptance=("check",)):
    return {"id": i, "title": i, "depends_on": list(deps), "acceptance": list(acceptance)}


def test_plan_checks_are_structural_and_fail_closed():
    good = plan([task("T1"), task("T2", ["T1"]), task("T3", ["T1", "T2"])])
    assert fq.check_plan("```json\n" + good + "\n```")["passed"]
    cyclic = plan([task("T1", ["T3"]), task("T2", ["T1"]), task("T3", ["T2"])])
    assert fq.check_plan(cyclic)["acyclic"] is False
    unknown = plan([task("T1"), task("T2", ["T9"]), task("T3")])
    assert fq.check_plan(unknown)["dependencies_known"] is False
    assert not fq.check_plan(plan([task("T1"), task("T2")]))["passed"]
    assert not fq.check_plan(plan([task("T1"), task("T2", acceptance=()), task("T3")]))["passed"]
    assert fq.check_plan("not json")["valid_json"] is False


def test_mapped_residency_counts_own_mapping(tmp_path):
    import mmap

    page = 4096
    path = tmp_path / "blob"
    path.write_bytes(b"x" * (64 * page))
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        assert fq.mapped_resident("self", path, 0, 64 * page) == (0, 0)
        m[40 * page]  # one fault; the kernel may map up to 16 surrounding pages
        total, touched = fq.mapped_resident("self", path, 32 * page, 32 * page)
        _, untouched = fq.mapped_resident("self", path, 0, 16 * page)
    assert 0 < touched <= 16 * page and total >= touched and untouched == 0
