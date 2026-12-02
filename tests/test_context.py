"""ADR-025 hierarchical context: correctness of selection, not only prompt length.

The central property: a worker package must be *sufficient*. Every module that the
manager-selected entry points execute (transitively, through any import style) must be in
the package, so the reference solution passes its acceptance checks in a workspace built
only from the package. A naive filter fails that property.
"""

import json
import os
import random
import subprocess
import sys
import time

import pytest

from pipeline_agents.context_pack import (
    BUDGETS,
    ContextTooLarge,
    build_package,
    pack_files,
    planning_brief,
    render_model_context,
)
from pipeline_agents.contracts import Candidate, Context
from pipeline_agents.repo_access import RepoReader
from pipeline_agents.repomap import RepoMap, analyze
from pipeline_agents.repository import create_repository, git
from pipeline_agents.storage import Store

IMPORT_STYLES = ("absolute_alias", "from_package", "relative", "function_level", "importlib")


def snapshot_of(tmp_path, files, name="repo"):
    repo = create_repository(tmp_path / name, files)
    return RepoMap(tmp_path / f"{name}-map.db").build(repo, "main"), repo


def imported_modules(files, solution, tmp_path):
    """Ground truth: repository files Python actually imports when the solution runs
    against the full tree (independent of the static resolver under test)."""
    root = tmp_path / f"ws-{time.monotonic_ns()}"
    for path, text in {**files, "app/solution.py": solution}.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    probe = ("import json, sys\nfrom app.solution import answer\nanswer()\n"
             f"root = {str(root)!r}\n"
             "mods = list(sys.modules.values())\n"
             "print(json.dumps(sorted(m.__file__[len(root) + 1:] for m in mods"
             " if getattr(m, '__file__', None) and m.__file__.startswith(root))))")  # fmt: skip
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(root))
    proc = subprocess.run([sys.executable, "-c", probe], cwd=root, env=env,
                          capture_output=True, text=True, timeout=60)  # fmt: skip
    assert proc.returncode == 0, proc.stderr[-800:]
    return set(json.loads(proc.stdout)) - {"app/solution.py"}


def import_line(importer_pkg, target_pkg, name, style):
    """Statement making module ``name`` of ``target_pkg`` available as ``m_<name>``."""
    dotted = ".".join(target_pkg + [name])
    if style == "absolute_alias":
        return f"import {dotted} as m_{name}", ""
    if style == "from_package":
        return f"from {'.'.join(target_pkg)} import {name} as m_{name}", ""
    if style == "relative" and importer_pkg[0] != target_pkg[0]:
        style = "absolute_alias"  # relative imports cannot cross top-level packages
    if style == "absolute_alias":
        return f"import {dotted} as m_{name}", ""
    if style == "relative":
        common = 0
        while (common < min(len(importer_pkg), len(target_pkg))
               and importer_pkg[common] == target_pkg[common]):  # fmt: skip
            common += 1
        level = len(importer_pkg) - common + 1
        module = ".".join(target_pkg[common:])
        return f"from {'.' * level}{module} import {name} as m_{name}", ""
    if style == "function_level":
        return "", f"import {dotted} as m_{name}"
    return f"import importlib\nm_{name} = importlib.import_module({dotted!r})", ""


def random_repo(seed, n=14):
    """A DAG of modules across nested packages, each value depending on its imports."""
    rng = random.Random(seed)
    packages = [["core"], ["core", "num"], ["core", "num", "deep"], ["svc"], ["svc", "io"]]
    mods, files, value = [], {}, {}
    for i in range(n):
        mods.append((rng.choice(packages), f"m{i}"))
    for pkg in packages:
        for k in range(1, len(pkg) + 1):
            files["/".join(pkg[:k]) + "/__init__.py"] = ""
    for i, (pkg, name) in enumerate(mods):
        deps = rng.sample(range(i), k=min(i, rng.randint(0, 3)))
        tops, inner, terms = [], [], []
        for j in deps:
            tpkg, tname = mods[j]
            top, local = import_line(pkg, tpkg, tname, rng.choice(IMPORT_STYLES))
            tops.append(top)
            inner.append(local)
            terms.append(f"m_{tname}.val()")
        body = "\n".join(f"    {x}" for x in inner if x)
        files["/".join(pkg) + f"/{name}.py"] = (
            "\n".join(t for t in tops if t) + f"\n\n\ndef val():\n{body}\n"
            f"    return {i + 1}" + "".join(f" + {t}" for t in terms) + "\n"
        )
        value[i] = i + 1 + sum(value[j] for j in deps)
    roots = rng.sample(range(n // 2, n), k=2)
    solution = "\n".join(f"import {'.'.join(mods[r][0] + [mods[r][1]])} as r{r}" for r in roots)
    solution += "\n\n\ndef answer():\n    return " + " + ".join(f"r{r}.val()" for r in roots)
    expected = sum(value[r] for r in roots)
    checks = ("import unittest\n\nfrom app.solution import answer\n\n\n"
              "class T(unittest.TestCase):\n    def test_answer(self):\n"
              f"        self.assertEqual(answer(), {expected})\n")  # fmt: skip
    selected = ["/".join(mods[r][0]) + f"/{mods[r][1]}.py" for r in roots]
    return files, solution + "\n", checks, selected


@pytest.mark.parametrize("seed", range(8))
def test_worker_package_covers_every_module_the_solution_executes(tmp_path, seed):
    files, solution, checks, selected = random_repo(seed)
    files["noise/unrelated.py"] = "def unrelated():\n    return 0\n"
    snap, _ = snapshot_of(tmp_path, files)
    ctx, manifest, _ = build_package(
        snap, role="worker", task_id="t", objective="sum the selected values",
        paths=("app/solution.py",), checks=checks,
        selection={"files": selected, "interfaces": [], "examples": []},
    )  # fmt: skip
    actual = imported_modules(files, solution, tmp_path)
    covered = {i["path"]: i for i in manifest["items"]}
    assert actual <= set(covered), sorted(actual - set(covered))  # nothing executed is omitted
    assert "noise/unrelated.py" not in covered  # unrelated code excluded
    for item in covered.values():  # direct dependencies always as full source
        if item["depth"] == 1:
            assert item["mode"] == "full" and item["path"] in ctx.files
    assert not manifest["omitted"] and not manifest["degradations"]


def test_naive_direct_only_filter_would_omit_executed_modules(tmp_path):
    """Control: the coverage oracle detects omissions (selection + direct imports misses)."""
    misses = 0
    for seed in range(8):
        files, solution, _, selected = random_repo(seed)
        snap, _ = snapshot_of(tmp_path, files, name=f"r{seed}")
        naive = set(selected) | {d for p in selected for d in snap.deps(p)}
        misses += not imported_modules(files, solution, tmp_path) <= naive
    assert misses >= 3


def test_analyzer_records_function_level_and_importlib_imports():
    a = analyze("import importlib\n\ndef f():\n    import x.y as z\n    return z\n"
                "M = importlib.import_module('p.q')\n")  # fmt: skip
    assert {"x.y", "p.q", "importlib"} <= {i["module"] for i in a["imports"]}
    assert {s["name"] for s in a["symbols"]} == {"f", "M"}


def test_check_imports_and_dependency_tasks_are_included(tmp_path):
    files = {
        "lib/__init__.py": "",
        "lib/base.py": "SCALE = 3\n\n\ndef base(x):\n    return SCALE * x\n",
        "lib/fixtures.py": "from lib.base import base\n\n\ndef expected(x):\n    return base(x)\n",
        "lib/dep_task.py": "def helper():\n    return 1\n",
        "other/big.py": "x = 1\n" * 2000,
    }
    snap, _ = snapshot_of(tmp_path, files)
    checks = "import unittest\nfrom lib.fixtures import expected\nimport feature\n"
    ctx, manifest, _ = build_package(
        snap, role="worker", task_id="t", objective="feature", paths=("feature.py",),
        checks=checks, dependency_paths=["lib/dep_task.py"],
    )  # fmt: skip
    reasons = {i["path"]: i["reason"] for i in manifest["items"]}
    assert reasons["lib/fixtures.py"] == "check_import"
    assert reasons["lib/dep_task.py"] == "dependency_task"
    assert reasons["lib/base.py"] == "transitive"
    assert "other/big.py" not in ctx.files and "other/big.py" not in json.dumps(manifest)


def test_package_size_does_not_scale_with_repository_size(tmp_path):
    core = {
        "rv/__init__.py": "",
        "rv/design.py": "WINDOW = 5\n\n\ndef design(x):\n    return [x] * WINDOW\n",
        "rv/fit.py": "from rv.design import design\n\n\ndef fit(x):\n    return sum(design(x))\n",
    }
    noise = {
        f"zz/q{i // 100}/noise_{i}.py": "".join(
            f"def noise_{i}_{k}(a, b):\n    c = a * {k} + b\n    return c - {i}\n\n\n"
            for k in range(12))  # fmt: skip
        for i in range(2_000)
    }
    small, _ = snapshot_of(tmp_path, core, "small")
    started = time.monotonic()
    large, repo = snapshot_of(tmp_path, {**core, **noise}, "large")
    build_seconds = time.monotonic() - started
    assert large.stats["lines"] > 90_000
    kw = {"role": "worker", "task_id": "t", "objective": "forecast from the fitted design",
          "paths": ("rv/forecast.py",), "checks": "import rv.fit\n",
          "selection": {"files": ["rv/fit.py"], "interfaces": [], "examples": []}}  # fmt: skip
    _, m_small, r_small = build_package(small, **kw)
    _, m_large, r_large = build_package(large, **kw)
    assert [i["path"] for i in m_small["items"]] == [i["path"] for i in m_large["items"]]
    assert abs(len(r_large) - len(r_small)) < 16  # only the file count in the note differs
    assert "noise_" not in r_large
    # Incremental: a new commit re-analyzes only the changed blob.
    work = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(repo), str(work))
    (work / "rv" / "design.py").write_text("WINDOW = 22\n\n\ndef design(x):\n    return [x]\n")
    git(work, "commit", "-qam", "change one file")
    git(work, "push", "-q", "origin", "main")
    started = time.monotonic()
    again = RepoMap(tmp_path / "large-map.db").build(repo, "main")
    assert again.stats["analyzed"] == 1
    assert time.monotonic() - started < max(5.0, build_seconds)


def test_budget_degrades_explicitly_and_never_cuts_a_file(tmp_path):
    big = "".join(f"def g{k}(x):\n    return x + {k}\n\n\n" for k in range(500))
    files = {
        "a.py": "import c\n\n\ndef a():\n    return c.g1(1)\n",
        "c.py": big,  # depth 2: full source by default, too big for the worker budget
        "owned.py": "import a\n",
    }
    snap, _ = snapshot_of(tmp_path, files)
    ctx, manifest, rendered = build_package(
        snap, role="worker", task_id="t", objective="x", paths=("owned.py",),
        checks="import owned\n")  # fmt: skip
    assert "transitive_to_interface:c.py" in manifest["degradations"]
    assert "c.py" not in ctx.files and any(x.startswith("c.py:def g1") for x in ctx.interfaces)
    blobs = snap.read(list(ctx.files))
    assert all(ctx.files[p] == blobs[p] for p in ctx.files)  # whole files only
    assert len(rendered.encode()) <= BUDGETS["worker"].package_bytes


def test_required_core_over_budget_is_refused_not_truncated(tmp_path):
    snap, _ = snapshot_of(tmp_path, {"owned.py": "x = 1\n" * 5_000})
    with pytest.raises(ContextTooLarge, match="worker budget"):
        build_package(snap, role="worker", task_id="t", objective="x", paths=("owned.py",))


def test_feedback_is_bounded_with_explicit_markers(tmp_path):
    snap, _ = snapshot_of(tmp_path, {"README.md": "r"})
    feedback = [f"attempt {i}" for i in range(9)] + ["y" * 5_000]
    ctx, manifest, _ = build_package(snap, role="worker", task_id="t", objective="x",
                                     paths=("new.py",), feedback=feedback)  # fmt: skip
    assert ctx.feedback[0] == "[7 earlier feedback items omitted; see task history]"
    assert "truncated" in ctx.feedback[-1] and len(ctx.feedback) == 4
    assert manifest["feedback"] == {"included": 3, "omitted": 7, "truncated": 1}


def test_reviewer_is_goldfish_and_sees_candidate_imports(tmp_path):
    files = {"helper.py": "def helper():\n    return 1\n", "unrelated.py": "u = 1\n"}
    snap, _ = snapshot_of(tmp_path, files)
    candidate = Candidate({"feature.py": "import helper\n"}, "d", "s")
    ctx, manifest, _ = build_package(
        snap, role="reviewer", task_id="t", objective="x", paths=("feature.py",),
        feedback=["implementer history"], memory={"version": 3, "content": {"a": [1]}},
        candidate=candidate, kind="review",
    )  # fmt: skip
    assert ctx.feedback == () and "curated_memory" not in ctx.briefing
    assert "helper.py" in ctx.files and "unrelated.py" not in ctx.files
    assert manifest["candidate_bytes"] > 0 and ctx.access == "reviewer"


def test_manager_package_has_outline_memory_and_tools(tmp_path):
    snap, _ = snapshot_of(tmp_path, {"pkg/a.py": "def a():\n    return 1\n"})
    memory = {"version": 2, "content": {"failed_attempts": [{"task": "x"}] * 200}}
    ctx, manifest, _ = build_package(snap, role="manager", task_id="t", objective="x",
                                     paths=("pkg/b.py",), memory=memory)  # fmt: skip
    brief = json.loads(ctx.briefing)
    assert "repository_outline" in brief and "read_file" in brief["tools"]
    assert brief["curated_memory"]["version"] == 2
    assert any(d.startswith("memory_trimmed") for d in manifest["degradations"])
    assert ctx.access == "manager"


def test_rendered_context_never_contains_execution_data(tmp_path):
    source = "def a(x):\n    y = x + 1\n    z = y * 2\n    return z - 3 + y * x\n"
    snap, repo = snapshot_of(tmp_path, {"a.py": source})
    ctx, _, rendered = build_package(snap, role="worker", task_id="t", objective="x",
                                     paths=("b.py",))  # fmt: skip
    assert ctx.execution["duplicate_index"] and ctx.execution["repo"] == str(repo)
    assert str(repo) not in rendered and "duplicate_index" not in rendered
    assert rendered == render_model_context(ctx)


def test_pack_files_and_planning_brief_are_bounded(tmp_path):
    files = {f"m{i}.py": f"def realized_variance_{i}(x):\n    return x\n" + "#" * 3000
             for i in range(20)}  # fmt: skip
    snap, _ = snapshot_of(tmp_path, files)
    got, _, omitted = pack_files(snap, sorted(files), 10_000)
    assert len(got) == 3 and omitted and all(got[p] == files[p] for p in got)
    brief = planning_brief(snap, "realized variance estimators", budget_bytes=1_500)
    assert len(json.dumps(brief)) < 2_500 and "other python modules" in brief["not_shown"]


def test_repo_reader_is_read_only_budgeted_and_logged(tmp_path):
    _, repo = snapshot_of(tmp_path, {"pkg/a.py": "\n".join(f"line {i}" for i in range(1000))})
    head = git(repo, "rev-parse", "main")
    log = tmp_path / "retrievals.jsonl"
    r = RepoReader(repo, head, 9_000, log)
    assert "No such file" in r.read_file("../etc/passwd")
    assert "No such file" in r.read_file(".git/config")
    text = r.read_file("pkg/a.py", 10, 12)
    assert "   10| line 9" in text and "of 1000" in text
    assert "truncated" in r.read_file("pkg/a.py")  # per-call cap, explicit marker
    assert "pkg/a.py:" in r.search("line 99")
    assert "truncated" in r.read_file("pkg/a.py")  # remaining budget, explicit marker
    assert "budget exhausted" in r.read_file("pkg/a.py", 1, 2)
    entries = [json.loads(x) for x in log.read_text().splitlines()]
    assert entries[-1]["truncated"] == "budget_exhausted" and r.used <= 9_000 + 200


def test_memory_versions_append_only_on_change(tmp_path):
    s = Store(tmp_path / "state.db")
    assert s.record_memory("manager-research", {"a": [1]}) == 1
    assert s.record_memory("manager-research", {"a": [1]}) == 1
    assert s.record_memory("manager-research", {"a": [1, 2]}) == 2
    assert s.latest_memory("manager-research")["content"] == {"a": [1, 2]}
    s.close()


@pytest.mark.docker
def test_draft_checks_execute_the_full_tree_not_the_prompt(tmp_path):
    from pipeline_agents.worker_checks import DraftChecks

    _, repo = snapshot_of(tmp_path, {"hidden_dep.py": "def k():\n    return 7\n"})
    head = git(repo, "rev-parse", "main")
    checks = ("import unittest\nimport feature\n\n\nclass T(unittest.TestCase):\n"
              "    def test_k(self):\n        self.assertEqual(feature.f(), 7)\n")  # fmt: skip
    ctx = Context("t", "x", ("feature.py",), head, {}, {}, (), checks, (), "", "package",
                  {"repo": str(repo), "commit": head, "duplicate_index": []})  # fmt: skip
    result = DraftChecks(tmp_path / "s", ctx).run(
        {"feature.py": "import hidden_dep\n\n\ndef f():\n    return hidden_dep.k()\n"})
    assert result["passed"], result


def _captured_prompt(context, kind="implement"):
    from pipeline_agents.adapters.openhands import OpenHandsAdapter

    seen = {}

    class Capture(OpenHandsAdapter):
        def __init__(self):
            self.identity = "capture"

        def _call(self, prompt, kind, context=None, candidate=None):
            seen["prompt"] = prompt
            if kind == "review":
                return {"approved": True, "findings": []}
            return {"files": {}, "discovery": "d", "summary": "s"}

    a = Capture()
    if kind == "review":
        a.review(context, Candidate({"b.py": "x = 1\n"}, "d", "s"))
    else:
        a.implement(context)
    return seen["prompt"]


def test_model_prompt_is_built_from_the_package_only(tmp_path):
    files = {"used.py": "def used():\n    return 1\n", "secret_unrelated.py": "TOKEN = 'zz'\n"}
    snap, repo = snapshot_of(tmp_path, files)
    ctx, _, rendered = build_package(snap, role="worker", task_id="t", objective="x",
                                     paths=("b.py",), checks="import used\n")  # fmt: skip
    prompt = _captured_prompt(ctx)
    assert rendered in prompt and "secret_unrelated" not in prompt
    assert str(repo) not in prompt and "request_context" in prompt
    review = _captured_prompt(replace_feedback(ctx, ("history",)), kind="review")
    assert "history" not in review and "read_file" in review


def replace_feedback(ctx, feedback):
    from dataclasses import replace

    return replace(ctx, feedback=feedback, access="reviewer")


def test_benchmark_contexts_keep_their_exact_prompt(tmp_path):
    """Legacy fixtures (no execution repository) get the pre-ADR-025 prompt unchanged."""
    ctx = Context("id", "return 42", ("value.py",), "base", {"a.py": "x"}, {}, (), "CHECKS")
    prompt = _captured_prompt(ctx)
    assert "avoid duplicate implementations. Return complete changed files only" in prompt
    assert "request_context" not in prompt and "curated" not in prompt


def test_redundant_context_requests_are_classified(tmp_path):
    from pipeline_agents.context_pack import classify_request, redundant_request_reply

    files = {"lib/a.py": "def a():\n    return 1\n", "lib/b.py": "def b():\n    return 2\n",
             "lib/c.py": "def c():\n    return 3\n"}  # fmt: skip
    snap, _ = snapshot_of(tmp_path, files)
    ctx, _, _ = build_package(snap, role="worker", task_id="t", objective="use a",
                              paths=("lib/new.py",), checks="import lib.a\n")  # fmt: skip
    split = classify_request(ctx, ["lib/a.py", "lib/new.py", "lib/c.py"])
    assert split == {"own": ["lib/new.py"], "already": ["lib/a.py"], "missing": ["lib/c.py"],
                     "listed": [], "absent": []}  # fmt: skip
    reply = redundant_request_reply(classify_request(ctx, ["lib/a.py", "lib/new.py"]))
    assert "Already in your package" in reply and "you must create" in reply


def test_worker_package_lists_the_owned_directory_and_answers_directory_requests(tmp_path):
    """D50: workers have no repository tools. On the recorded runs they asked for 'numkit'
    and ['numkit', 'tests'] or guessed module names that did not exist; each request ended
    the session and escalated the task to the 27B. The package lists the owned directories'
    modules, and such requests are answered in-session."""
    import json

    from pipeline_agents.context_pack import classify_request, redundant_request_reply

    files = {"lib/a.py": "def alpha():\n    return 1\n", "lib/b.py": "def beta():\n    return 2\n",
             "lib/c.py": "class Gamma:\n    pass\n\ndef _hidden():\n    pass\n",
             "tests/test_a.py": "def test_alpha():\n    pass\n",
             "other/z.py": "def z():\n    pass\n"}  # fmt: skip
    snap, _ = snapshot_of(tmp_path, files)
    ctx, _, _ = build_package(snap, role="worker", task_id="t",
                              objective="implement beta2 near beta",
                              paths=("lib/new.py", "tests/test_new.py"),
                              checks="import lib.a\n")  # fmt: skip
    rows = json.loads(ctx.briefing)["package_listing"]
    assert rows[0] == "lib/b.py: beta"  # the module relevant to the objective leads
    assert {"lib/a.py: alpha", "lib/c.py: Gamma", "tests/test_a.py: test_alpha"} <= set(rows)
    assert not any("other/" in r or "_hidden" in r for r in rows)  # owned directories only
    split = classify_request(ctx, ["lib", "tests/", "other", "lib/zzz.py", "lib/c.py",
                                   "other/q.py"])  # fmt: skip
    # a directory is never grantable, listed or not (cycle 13: ['numkit', 'tests'])
    assert split["listed"] == ["lib", "tests/", "other"] and split["absent"] == ["lib/zzz.py"]
    assert split["missing"] == ["lib/c.py", "other/q.py"]  # real files are still grantable
    reply = redundant_request_reply(classify_request(ctx, ["lib", "lib/zzz.py"]))
    assert "Directories are not granted" in reply and "Not on the base commit" in reply
    mctx, _, _ = build_package(snap, role="manager", task_id="t", objective="x",
                               paths=("lib/new.py",))  # fmt: skip
    # D56: 27B implementers get it too (their first turn was often list_paths)
    assert "lib/a.py: alpha" in json.loads(mctx.briefing)["package_listing"]
    rctx, _, _ = build_package(snap, role="reviewer", task_id="t", objective="x",
                               paths=("lib/new.py",))  # fmt: skip
    assert "package_listing" not in json.loads(rctx.briefing)  # reviewers judge, not explore


def test_a_truncated_listing_never_declares_a_module_absent_and_is_dropped_first(tmp_path,
                                                                                  monkeypatch):
    import dataclasses
    import json

    from pipeline_agents import context_pack
    from pipeline_agents.context_pack import classify_request

    files = {f"lib/m{i:03d}.py": f"def function_number_{i}_{'x' * 120}():\n    return {i}\n"
             for i in range(150)}  # about 23 KB of listing: over the 18 KB package budget
    snap, _ = snapshot_of(tmp_path, files)
    ctx, _, _ = build_package(snap, role="worker", task_id="t", objective="x",
                              paths=("lib/new.py",))  # fmt: skip
    rows = json.loads(ctx.briefing)["package_listing"]
    assert rows[-1].startswith("... ") and "more modules in lib/ not listed" in rows[-1]
    assert classify_request(ctx, ["lib/m149.py"])["missing"] == ["lib/m149.py"]  # maybe exists
    big = dataclasses.replace(context_pack.BUDGETS["worker"], listing_bytes=60_000)
    monkeypatch.setitem(context_pack.BUDGETS, "worker", big)
    ctx, manifest, _ = build_package(snap, role="worker", task_id="t", objective="x",
                                     paths=("lib/new.py",))  # no ContextTooLarge
    assert "package_listing" not in json.loads(ctx.briefing)
    assert "listing_dropped" in json.dumps(manifest)


@pytest.mark.docker
def test_sandbox_memory_blowup_is_a_memoryerror_not_a_kernel_oom(tmp_path):
    from pipeline_agents.sandbox import DockerSandbox

    def oom_kills():
        line = [x for x in open("/proc/vmstat") if x.startswith("oom_kill ")]
        return int(line[0].split()[1]) if line else 0

    ws, checks = tmp_path / "ws", tmp_path / "checks"
    ws.mkdir()
    checks.mkdir()
    (checks / "test_acceptance.py").write_text(
        "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_big(self):\n"
        "        with self.assertRaises(MemoryError):\n"
        "            bytearray(600 * 1024 * 1024)\n")  # fmt: skip
    before = oom_kills()
    result = DockerSandbox().check(ws, checks)
    assert result.passed, result.output[-500:]
    assert oom_kills() == before


def test_twin_review_prompt_says_similarity_to_its_parent_is_required():
    """D37: cycle 1's reviewer rejected a twin as a duplicate of the module it re-implements."""
    from pipeline_agents.adapters.openhands import twin_note

    note = twin_note(("numkit/multitest_stepup_independent.py",))
    assert "re-implementation of numkit/multitest_stepup.py" in note
    assert "not a duplicate defect" in note and "re-exports" in note
    assert twin_note(("numkit/multitest_stepup.py", "tests/test_x.py")) == ""
    context = Context("t", "objective", ("numkit/m_independent.py",), "base", {}, {})
    assert "re-implementation of numkit/m.py" in _captured_prompt(context, kind="review")


def test_twin_note_names_the_module_not_the_twin_test_file():
    """D43: twins now own tests/test_<module>_independent.py as well."""
    from pipeline_agents.adapters.openhands import twin_note

    note = twin_note(("numkit/core_independent.py", "tests/test_core_independent.py"))
    assert "numkit/core_independent.py is the designated independent re-implementation of " \
        "numkit/core.py" in note
    assert "tests/test_core" not in note


def test_modules_the_objective_names_are_packaged_as_source(tmp_path):
    """D47: cycle 20's 27B implementer packages held only numkit/__init__.py although the
    objective said "Use numkit.moments.sample_moments"; the 27B spent 4-10 minute turns
    reading them (Nov 4-7: 51 of 175 27B reads, in 36 of 81 sessions)."""
    files = {"numkit/__init__.py": "",
             "numkit/moments.py": "def sample_moments(x):\n    return x\n",
             "numkit/psr_stats.py": "def psr(x):\n    return x\n",
             "numkit/sharpe_ci.py": "def sharpe_confidence_interval(r):\n    return r\n",
             "numkit/unrelated.py": "def other():\n    return 0\n"}
    snap, _ = snapshot_of(tmp_path, files)
    objective = ("Implement numkit/bonferroni.py. Use numkit.moments.sample_moments and the "
                 "standard error from numkit/psr_stats.py. Independent re-implementation: do "
                 "not import numkit.sharpe_ci.")
    ctx, manifest, _ = build_package(snap, role="manager", task_id="t", objective=objective,
                                     paths=("numkit/bonferroni.py",))  # fmt: skip
    items = {i["path"]: i for i in manifest["items"]}
    for p in ("numkit/moments.py", "numkit/psr_stats.py"):
        assert items[p]["reason"] == "objective_reference" and items[p]["mode"] == "full"
        assert p in ctx.files
    assert "numkit/sharpe_ci.py" not in ctx.files  # a twin never gets the module it re-implements
    assert "numkit/unrelated.py" not in ctx.files


def test_objective_references_degrade_before_real_dependencies(tmp_path):
    big = "def huge():\n" + "    x = 1\n" * 4000 + "    return x\n"
    files = {"pkg/__init__.py": "", "pkg/dep.py": "def dep():\n    return 1\n",
             "pkg/big.py": big}
    snap, _ = snapshot_of(tmp_path, files)
    checks = "import unittest\nfrom pkg.dep import dep\nfrom pkg.new import f\n"
    ctx, manifest, _ = build_package(snap, role="worker", task_id="t",
                                     objective="Write pkg/new.py; see pkg.big.huge for style.",
                                     paths=("pkg/new.py",), checks=checks)  # fmt: skip
    items = {i["path"]: i for i in manifest["items"]}
    assert items["pkg/dep.py"]["mode"] == "full"  # the real dependency keeps its source
    assert "pkg/big.py" not in ctx.files  # the oversized reference gave way first
    assert any("pkg/big.py" in d for d in manifest["degradations"]) or \
        any(o["path"] == "pkg/big.py" for o in manifest["omitted"])


def test_request_paths_in_interface_notation_are_normalized():
    from pipeline_agents.context_pack import request_path

    assert request_path("numkit/a.py:def f(p)") == "numkit/a.py"
    assert request_path(" numkit/a.py ") == "numkit/a.py"
    assert request_path("numkit") == "numkit"
    assert request_path("note: something") == "note: something"  # not a path:symbol form
