"""Merge-based integration and exclusive claims (D76, D77).

Two tasks that change different functions of one shared file run concurrently (each holds
only its own primary file exclusively); the second to finish integrates through a three-way
merge that the integrator recomputes. When both change the same function the merge is
refused, the task is rejected with its claims released, and its retry on the new main
integrates.
"""

import threading

import pytest
from test_scheduler import ASSIGN, LocalChecks, events

from pipeline_agents.contracts import Candidate, Review, TaskSpec
from pipeline_agents.engineering.impact import changed_units, overlapping_changes
from pipeline_agents.integration import merge_preserves, merged_tree
from pipeline_agents.repository import create_repository, git
from pipeline_agents.scheduler import Scheduler, merged_commit
from pipeline_agents.storage import Store, encode_spec

SHARED = (
    "def a():\n    x = 0\n    y = 0\n    z = 0\n    return (x, z)\n\n\n"
    "def b():\n    return 0\n"
)


def check(expr, value):
    return (
        "import unittest\nimport shared\n"
        f"class T(unittest.TestCase):\n def test(self): self.assertEqual({expr}, {value!r})\n"
    )


class EditFleet:
    """Adapters that apply a textual edit to shared.py as it is at the attempt's base."""

    def __init__(self, repo, edits, together=2):
        self.repo, self.edits = repo, edits  # task key -> (old, new)
        self.barrier = threading.Barrier(together, timeout=20)
        self.first = set()
        self.lock = threading.Lock()
        self.bases = []

    def __call__(self, agent, model, role):
        fleet = self

        class Adapter:
            identity = f"fixture/{agent}"

            def implement(self, context):
                key = context.paths[0][:-3]
                with fleet.lock:
                    first = key not in fleet.first
                    fleet.first.add(key)
                    fleet.bases.append((key, context.base_commit))
                if first:
                    fleet.barrier.wait()  # both first attempts start from the same main
                text = git(fleet.repo, "show", f"{context.base_commit}:shared.py") + "\n"
                old, new = fleet.edits[key]
                assert old in text
                return Candidate({"shared.py": text.replace(old, new, 1),
                                  context.paths[0]: f"DONE = {key!r}\n"},
                                 "fixture", f"{agent} edit")  # fmt: skip

            def review(self, context, candidate):
                return Review(True)

        return Adapter()


def run(tmp_path, edits, checks):
    repo = create_repository(tmp_path / "project", {"shared.py": SHARED, "ta.py": "",
                                                    "tb.py": ""})  # fmt: skip
    fleet = EditFleet(repo, edits)
    s = Scheduler(tmp_path / "runtime", repo, fleet, LocalChecks, poll=0.02,
                  health=lambda: (True, "fixture"))  # fmt: skip
    for key in ("ta", "tb"):
        spec = TaskSpec(key, f"edit shared.py for {key}", (f"{key}.py", "shared.py"),
                        f"{key}.cap", checks[key], (), 3, claims=(f"{key}.py",))  # fmt: skip
        s.submit(spec, "bounded", "manager-research", ASSIGN)
    summary = s.run(max_seconds=120)
    return repo, s, summary, fleet


def test_disjoint_functions_of_a_shared_file_integrate_concurrently_through_a_merge(tmp_path):
    edits = {"ta": ("    x = 0\n", "    x = 1\n"), "tb": ("    return 0\n", "    return 2\n")}
    checks = {"ta": check("shared.a()[0]", 1), "tb": check("shared.b()", 2)}
    repo, s, summary, fleet = run(tmp_path, edits, checks)
    assert summary["states"] == {"integrated": 2}
    text = git(repo, "show", "refs/heads/main:shared.py")
    assert "x = 1" in text and "return 2" in text  # neither change lost
    merged = [e for e in events(s.store, "rebased") if '"merge"' in e["data"]]
    assert len(merged) == 1
    assert {s.store.task(k)["attempts"] for k in ("ta", "tb")} == {1}  # no retry needed
    assert len({b for _, b in fleet.bases}) == 1  # both implemented from the same main


def test_same_function_is_refused_then_retried_on_the_new_main(tmp_path):
    edits = {"ta": ("    x = 0\n", "    x = 1\n"), "tb": ("    z = 0\n", "    z = 5\n")}
    checks = {"ta": check("shared.a()[0]", 1), "tb": check("shared.a()[1]", 5)}
    repo, s, summary, fleet = run(tmp_path, edits, checks)
    assert summary["states"] == {"integrated": 2}
    attempts = sorted(s.store.task(k)["attempts"] for k in ("ta", "tb"))
    assert attempts == [1, 2]  # the loser retried once, from the moved main
    rejected = [e["data"] for e in events(s.store, "rejected")]
    assert any("both changed a" in d for d in rejected)  # Git alone would have merged it
    assert "x = 1" in git(repo, "show", "refs/heads/main:shared.py")
    assert "z = 5" in git(repo, "show", "refs/heads/main:shared.py")


def _commit(repo, parent, files, message):
    """A commit on ``parent`` with ``files`` (path -> text) replaced, via a scratch worktree."""
    import tempfile

    from pipeline_agents.repository import worktree

    with tempfile.TemporaryDirectory() as d:
        work = worktree(repo, __import__("pathlib").Path(d) / "w", parent) or (
            __import__("pathlib").Path(d) / "w")  # fmt: skip
        for path, text in files.items():
            (work / path).write_text(text)
        git(work, "add", "-A")
        git(work, "commit", "-qm", message)
        return git(work, "rev-parse", "HEAD")


def test_integrator_recomputes_the_merge_and_rejects_a_tampered_tree(tmp_path):
    repo = create_repository(tmp_path / "p", {"shared.py": SHARED, "other.py": "X = 0\n"})
    base = git(repo, "rev-parse", "refs/heads/main")
    head = _commit(repo, base, {"shared.py": SHARED.replace("    x = 0", "    x = 1")}, "main")
    reviewed = _commit(repo, base, {"shared.py": SHARED.replace("return 0", "return 2")}, "rev")
    good, reason = merged_commit(repo, reviewed, base, head, ["shared.py"])
    assert reason is None and merge_preserves(repo, reviewed, base, good, head)
    assert not merge_preserves(repo, reviewed, base, good, base)  # wrong parent
    tampered = _commit(repo, good, {"other.py": "X = 1\n"}, "extra")  # changes an unreviewed path
    assert not merge_preserves(repo, reviewed, base, tampered, good)
    text = git(repo, "show", f"{good}:shared.py")
    assert "x = 1" in text and "return 2" in text


def test_textual_conflict_is_refused_before_any_check(tmp_path):
    repo = create_repository(tmp_path / "p", {"shared.py": SHARED})
    base = git(repo, "rev-parse", "refs/heads/main")
    head = _commit(repo, base, {"shared.py": SHARED.replace("x = 0", "x = 1")}, "main")
    reviewed = _commit(repo, base, {"shared.py": SHARED.replace("x = 0", "x = 2")}, "rev")
    assert merged_tree(repo, base, head, reviewed) is None
    commit, reason = merged_commit(repo, reviewed, base, head, ["shared.py"])
    assert commit is None and "conflict" in reason


def test_the_same_fix_on_both_sides_merges_to_main_unchanged(tmp_path):
    """D124: live 2026-11-15, an Ornith repair also fixed another task's defect line for line;
    the other task's approved candidate is now merged as a no-op instead of refused."""
    repo = create_repository(tmp_path / "p", {"shared.py": SHARED})
    base = git(repo, "rev-parse", "refs/heads/main")
    fixed = SHARED.replace("x = 0", "x = 1")
    head = _commit(repo, base, {"shared.py": fixed}, "main")
    reviewed = _commit(repo, base, {"shared.py": fixed}, "rev")
    commit, reason = merged_commit(repo, reviewed, base, head, ["shared.py"])
    assert reason is None
    assert git(repo, "rev-parse", commit + "^{tree}") == git(repo, "rev-parse", head + "^{tree}")


def test_overlap_rules_module_code_containers_and_non_python():
    base = "import os\n\nclass C:\n    K = 1\n\n    def f(self):\n        return 1\n"
    member = base.replace("return 1", "return 2")
    container = base.replace("class C:", "class C(object):")
    attribute = base.replace("K = 1", "K = 2")
    module = base.replace("import os", "import os\nimport sys")
    assert changed_units("m.py", base, member) == {"m.py::C.f"}
    assert "m.py::<module>" in changed_units("m.py", base, module)
    assert overlapping_changes({"m.py": base}, {"m.py": member}, {"m.py": container})
    assert not overlapping_changes({"m.py": base}, {"m.py": member}, {"m.py": attribute})
    other_module = base.replace("import os", "import os\nimport re")
    assert overlapping_changes({"m.py": base}, {"m.py": module}, {"m.py": other_module})
    # D124: the same change made on both sides is one change, not an overlap
    assert not overlapping_changes({"m.py": base}, {"m.py": module}, {"m.py": module})
    assert not overlapping_changes({"m.py": base}, {"m.py": member}, {"m.py": member})
    both = member.replace("K = 1", "K = 2")  # theirs: the same fix plus another unit
    assert not overlapping_changes({"m.py": base}, {"m.py": member}, {"m.py": both})
    assert overlapping_changes({"m.py": base}, {"m.py": member},
                               {"m.py": base.replace("return 1", "return 3")})
    assert not overlapping_changes({"m.py": base}, {"m.py": member}, {"m.py": module})
    assert overlapping_changes({"r.md": "a"}, {"r.md": "b"}, {"r.md": "c"})
    assert overlapping_changes({"m.py": base}, {}, {"m.py": member})  # deleted by one side


def test_claims_are_a_subset_and_released_on_rejection_and_block(tmp_path):
    store = Store(tmp_path / "state.db")
    checks = "import unittest\n"
    with pytest.raises(ValueError):
        store.create(TaskSpec("bad", "o", ("a.py",), "c", checks, claims=("b.py",)))
    a = store.create(TaskSpec("a", "o", ("a.py", "shared.py"), "ca", checks, claims=("a.py",)))
    b = store.create(TaskSpec("b", "o", ("b.py", "shared.py"), "cb", checks, claims=("b.py",)))
    c = store.create(TaskSpec("c", "o", ("a.py",), "cc", checks))
    assert store.claim(a, "w1") and store.claim(b, "w2")  # shared.py is not exclusive
    assert store.claim_blocked(c) and store.claim(c, "w3") is None
    store.reject(a, ["retry"], store.task(a)["generation"])
    assert store.task(a)["state"] == "ready" and not store.claim_blocked(c)
    gen = store.claim(c, "w3")
    assert gen and store.claim_blocked(a)
    store.reject(c, ["retry"], gen)
    assert store.block(c, store.task(c)["generation"], "deterministic failure")
    assert not store.claim_blocked(a)


def test_specs_without_claims_keep_their_encoding():
    spec = TaskSpec("k", "o", ("a.py",), "c", "x")
    assert "claims" not in encode_spec(spec)
    assert '"claims": ["a.py"]' in encode_spec(TaskSpec("k", "o", ("a.py",), "c", "x",
                                                        claims=("a.py",)))  # fmt: skip


class Injected(BaseException):
    pass


def test_crash_after_the_ref_transaction_of_a_merged_candidate_recovers(tmp_path):
    repo = create_repository(tmp_path / "project", {"shared.py": SHARED, "ta.py": "",
                                                    "tb.py": ""})  # fmt: skip
    edits = {"ta": ("    x = 0\n", "    x = 1\n"), "tb": ("    return 0\n", "    return 2\n")}
    checks = {"ta": check("shared.a()[0]", 1), "tb": check("shared.b()", 2)}
    calls = {"n": 0}

    def crash(point):
        if point == "after_ref_transaction":
            calls["n"] += 1
            if calls["n"] == 2:  # the second integration is the merged one
                raise Injected(point)

    fleet = EditFleet(repo, edits)
    s = Scheduler(tmp_path / "runtime", repo, fleet, LocalChecks, poll=0.02,
                  health=lambda: (True, "fixture"), crash=crash)  # fmt: skip
    for key in ("ta", "tb"):
        spec = TaskSpec(key, f"edit shared.py for {key}", (f"{key}.py", "shared.py"),
                        f"{key}.cap", checks[key], (), 3, claims=(f"{key}.py",))  # fmt: skip
        s.submit(spec, "bounded", "manager-research", ASSIGN)
    with pytest.raises(Injected):
        s.run(max_seconds=120)
    s.close()
    states = {Store(tmp_path / "runtime" / "state.db").task(k)["state"] for k in ("ta", "tb")}
    assert states == {"integrated", "integrating"}  # main moved, completion not recorded
    again = Scheduler(tmp_path / "runtime", repo, EditFleet(repo, edits), LocalChecks,
                      poll=0.02, health=lambda: (True, "fixture"))  # fmt: skip
    summary = again.run(max_seconds=60)
    assert summary["states"] == {"integrated": 2}
    text = git(repo, "show", "refs/heads/main:shared.py")
    assert "x = 1" in text and "return 2" in text
    assert git(repo, "rev-parse", "refs/heads/main") in {
        git(repo, "rev-parse", f"refs/pipeline/integrated/{again.store.task(k)['id']}")
        for k in ("ta", "tb")}  # fmt: skip


def test_dispatch_claim_policy_by_item_kind():
    from pipeline_agents.engineering.objectives import exclusive_claims

    scope = ["src/m.py", "src/n.py", "src/o.py"]
    assert exclusive_claims("repair", {"scope": scope}) == ("src/m.py",)
    assert exclusive_claims("feature", {"scope": scope}) == ()  # whole scope, as before
    assert exclusive_claims("feature", {"scope": scope, "claims": ["src/n.py"]}) == ("src/n.py",)


def test_a_ready_pool_record_of_a_dead_host_is_not_ready(tmp_path, monkeypatch):
    import json as _json
    import os
    import subprocess
    import sys

    from pipeline_agents import pool_host

    key = tmp_path / "api-key"
    key.write_text("k")
    monkeypatch.setattr(pool_host, "KEY_FILE", key)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (tmp_path / "pool.json").write_text(_json.dumps({"state": "ready", "pid": dead.pid,
                                                     "ports": {}}))  # fmt: skip
    assert pool_host.read(tmp_path) is None
    (tmp_path / "pool.json").write_text(_json.dumps({"state": "ready", "pid": os.getpid(),
                                                     "ports": {}}))  # fmt: skip
    assert pool_host.read(tmp_path)["key"] == "k"
