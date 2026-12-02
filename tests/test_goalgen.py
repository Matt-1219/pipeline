"""D167 prototype: generated goals with an isolated evaluation. Model stages are fakes; the
validation runs in the real sandbox where the image exists."""

import json
import subprocess
import textwrap

import pytest

from pipeline_agents.context_pack import HIDDEN_MARKER
from pipeline_agents.engineering import goalgen
from pipeline_agents.engineering.testrun import (
    ENGINEERING_IMAGE,
    Profile,
    TestReport,
    TestService,
)

DESCRIPTION = """Feature request: a clamp helper.

Requirements:
1. clamp(x, lo, hi) returns x when lo <= x <= hi.
2. clamp returns lo when x < lo and hi when x > hi.
3. clamp raises ValueError when lo > hi."""

PROPOSAL = {"key": "clamp-helper", "root": "r", "title": "Add a clamp helper to mathx",
            "description": DESCRIPTION, "max_items": 1, "protected": []}

TESTS = textwrap.dedent('''\
    import pytest

    import mathx


    def _between(a):
        return a


    def test_r1_inside():
        assert mathx.clamp(5, 1, 9) == 5


    def test_r1_bounds_inclusive():
        assert mathx.clamp(1, 1, 9) == 1 and mathx.clamp(9, 1, 9) == 9


    def test_r2_below():
        assert mathx.clamp(-3, 1, 9) == 1


    def test_r2_above():
        assert mathx.clamp(30, 1, 9) == 9


    @pytest.mark.parametrize("lo,hi", [(5, 1)])
    def test_r3_bad_bounds(lo, hi):
        with pytest.raises(ValueError):
            mathx.clamp(0, lo, hi)


    def test_r3_module_exists():
        assert mathx is not None
    ''')
KEPT = ["test_r1_inside", "test_r1_bounds_inclusive", "test_r2_below", "test_r2_above",
        "test_r3_bad_bounds"]


def _root(tmp_path, name="r", goals=()):
    root = tmp_path / name
    (root / "goals").mkdir(parents=True)
    (root / "engineering.json").write_text("{}")
    for key, title in goals:
        (root / "goals" / f"{key}.json").write_text(json.dumps({"key": key, "title": title}))
    return root


def test_proposals_are_parsed_from_a_fenced_json_array_and_capped():
    answer = "Some thoughts.\n```json\n" + json.dumps([PROPOSAL] * 7) + "\n```"
    seen = []

    def chat(messages):
        seen.append(messages)
        return answer

    out = goalgen.propose(chat, "digest", n=9)
    assert len(out) == goalgen.MAX_PROPOSALS and out[0]["key"] == "clamp-helper"
    assert "Propose at most 5 objectives" in seen[0][1]["content"]


def test_scheduler_initiated_proposals_stay_disabled():
    with pytest.raises(PermissionError, match="not authorized"):
        goalgen.flash_chat("scheduler")


def test_screen_catches_bad_keys_sizes_unsafe_behaviour_and_duplicates(tmp_path):
    root = _root(tmp_path, goals=[("old", "Add a clamp helper function to mathx")])
    assert goalgen.screen(PROPOSAL | {"title": "Saturating arithmetic for mathx"}, [root]) == []
    bad = PROPOSAL | {"key": "Bad Key", "root": "nope", "max_items": 7,
                      "description": "1. download the data over http\n2. two"}
    problems = " | ".join(goalgen.screen(bad, [root]))
    for word in ("lowercase", "unknown run root", "max_items", "3-7 requirements",
                 "outside the sandbox"):
        assert word in problems
    assert any("overlaps the recorded goal old" in p for p in goalgen.screen(PROPOSAL, [root]))
    assert any("key exists" in p for p in goalgen.screen(PROPOSAL | {"key": "old"}, [root]))


def test_review_accepts_rejects_and_treats_no_verdict_as_rejection():
    def answer(text):
        return lambda messages: text

    ok = goalgen.review(answer('```json\n{"verdict": "accept", "reasons": []}\n```'), PROPOSAL)
    assert ok == {"verdict": "accept", "reasons": []}
    no = goalgen.review(answer('{"verdict": "reject", "reasons": ["ambiguous"]}'), PROPOSAL)
    assert no["verdict"] == "reject" and no["reasons"] == ["ambiguous"]
    assert goalgen.review(answer("I think it is fine"), PROPOSAL)["verdict"] == "reject"


def test_the_split_keeps_the_header_visible_and_hides_about_half_per_requirement():
    visible, hidden, side = goalgen.split(TESTS, KEPT)
    # per requirement in name order: the first test of an odd requirement is visible
    assert side == {"test_r1_bounds_inclusive": "visible", "test_r1_inside": "hidden",
                    "test_r2_above": "hidden", "test_r2_below": "visible",
                    "test_r3_bad_bounds": "visible"}
    assert "import mathx" in visible and "def _between" in visible
    assert "@pytest.mark.parametrize" in visible  # decorators travel with their test
    assert "def test_r1_inside" in hidden and "def test_r1_inside" not in visible
    assert "test_r3_module_exists" not in visible + hidden  # not kept: left out
    compile(visible + "\n" + hidden, "goal", "exec")


class FakeTests:
    def __init__(self, base, ref, broken=()):
        self.base, self.ref, self.broken = base, ref, list(broken)

    def run(self, commit, overlay, files, checks):
        outcomes = self.ref if overlay else self.base
        return TestReport(True, {f"checks/test_goal.py::{k}": v for k, v in outcomes.items()},
                          reported=True)

    def evaluate(self, commit, overlay, targets, checks):
        return type("E", (), {"regression": type("R", (), {"broken": self.broken})()})()


def _package(status="submitted"):
    return {"status": status, "files": {"mathx.py": "def clamp(): ..."}, "tests": TESTS,
            "base": "b" * 40}


def test_validation_keeps_only_tests_that_tell_the_reference_from_the_base():
    names = KEPT + ["test_r3_module_exists"]
    base = dict.fromkeys(names, "error") | {"test_r3_module_exists": "pass"}
    ref = dict.fromkeys(names, "pass")
    report = goalgen.validate(None, PROPOSAL, _package(), FakeTests(base, ref))
    assert report["ok"], report["problems"]
    assert "test_r3_module_exists" in report["dropped"] and len(report["kept"]) == 5
    assert report["coverage"] == "3 of 3 requirements"
    flaky = FakeTests(base, ref | {"test_r2_below": "fail"})
    assert "test_r2_below" in goalgen.validate(None, PROPOSAL, _package(), flaky)["dropped"]
    bad = goalgen.validate(None, PROPOSAL, _package("error"), FakeTests(base, ref, ["t"]))
    assert not bad["ok"] and any("did not submit" in p for p in bad["problems"])
    assert any("breaks repository tests" in p for p in bad["problems"])
    few = goalgen.validate(None, PROPOSAL, _package(),
                           FakeTests(dict.fromkeys(names, "pass"), ref))
    assert not few["ok"] and any("distinguish" in p for p in few["problems"])


def test_admission_is_bounded_deduplicated_and_writes_the_holdout_format(tmp_path):
    root = _root(tmp_path)
    run = tmp_path / "run"
    report = {"kept": ["a"] * 5, "coverage": "3 of 3 requirements",
              "visible": "def test_r1_a():\n    pass\n", "hidden": "def test_r2_b():\n    pass\n"}
    goal = goalgen.goal_record(PROPOSAL, report, "run")
    (run / "admitted").mkdir(parents=True)
    (run / "admitted" / "clamp-helper.json").write_text(json.dumps(goal))
    target = goalgen.admit(run, "clamp-helper", root)
    stored = json.loads(target.read_text())
    assert stored["acceptance"].index("test_r1_a") < stored["acceptance"].index(HIDDEN_MARKER)
    assert stored["generated"]["proposer"].startswith("flash")
    with pytest.raises(FileExistsError):
        goalgen.admit(run, "clamp-helper", root)
    for i in range(3):
        (root / "goals" / f"q{i}.json").write_text(json.dumps({"key": f"q{i}", "title": f"t{i}"}))
    (run / "admitted" / "other-helper.json").write_text(json.dumps(
        goal | {"key": "other-helper", "title": "A different thing entirely"}))
    with pytest.raises(PermissionError, match="queued goals"):
        goalgen.admit(run, "other-helper", root)


def test_the_pipeline_stages_only_validated_goals(tmp_path, monkeypatch):
    root = _root(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    proposals = [PROPOSAL | {"screen": []},
                 PROPOSAL | {"key": "rejected-one", "title": "Another helper", "screen": []},
                 PROPOSAL | {"key": "bad", "screen": ["key exists"]}]
    (run / "proposals.json").write_text(json.dumps(proposals))

    def complete(messages):
        verdict = "reject" if "rejected-one" in messages[1]["content"] else "accept"
        return json.dumps({"verdict": verdict, "reasons": ["r"]})

    monkeypatch.setattr(goalgen, "author", lambda root, p, client, folder: _package())
    fake = FakeTests(dict.fromkeys(KEPT, "fail"), dict.fromkeys(KEPT, "pass"))
    real = goalgen.validate
    monkeypatch.setattr(goalgen, "validate", lambda r, p, pkg: real(r, p, pkg, fake))
    monkeypatch.setattr(goalgen, "degeneracy_check", lambda root, pkg: {"ran": False,
                                                                        "invariant": []})
    out = goalgen.stage_evaluate(run, [root], complete, client=None)
    assert out == {"clamp-helper": {"stage": "staged", "kept": 5,
                                    "coverage": "3 of 3 requirements"},
                   "rejected-one": {"stage": "review", "reasons": ["r"], "revisions": 0},
                   "bad": {"stage": "screen", "problems": ["key exists"]}}
    staged = json.loads((run / "admitted" / "clamp-helper.json").read_text())
    assert HIDDEN_MARKER in staged["acceptance"]
    public = json.loads((run / "validation" / "clamp-helper.json").read_text())
    assert "hidden" not in public and "visible" not in public  # the parts stay protected
    assert goalgen.stage_evaluate(run, [root], complete, client=None) == out  # resumable


@pytest.mark.docker
def test_validation_in_the_sandbox_on_a_real_repository(tmp_path):
    found = subprocess.run(["docker", "image", "inspect", ENGINEERING_IMAGE],
                           capture_output=True).returncode == 0  # fmt: skip
    if not found:
        pytest.skip("the engineering sandbox image is not built on this host")
    from pipeline_agents.repository import create_repository, git

    repo = create_repository(tmp_path / "repo", {
        "mathx.py": "def double(x):\n    return 2 * x\n",
        "tests/test_old.py": "from mathx import double\n\n\ndef test_double():\n"
                             "    assert double(2) == 4\n"})  # fmt: skip
    base = git(repo, "rev-parse", "HEAD")
    reference = {"mathx.py": "def double(x):\n    return 2 * x\n\n\ndef clamp(x, lo, hi):\n"
                             "    if lo > hi:\n        raise ValueError('lo > hi')\n"
                             "    return max(lo, min(x, hi))\n"}
    service = TestService(repo, Profile(style="pytest", image=ENGINEERING_IMAGE, timeout=120,
                                        args=("-o", "addopts=")), tmp_path / "work")
    package = {"status": "submitted", "files": reference, "tests": TESTS, "base": base}
    report = goalgen.validate(None, PROPOSAL, package, service)
    assert report["ok"], report["problems"]
    assert report["dropped"] == {
        "test_r3_module_exists": "passes on the base (does not distinguish)"}
    assert sorted(report["kept"]) == sorted(KEPT)


def test_the_raw_answer_is_recorded_before_parsing(tmp_path):
    def chat(messages):
        return "I ran out of room before the JSON"

    with pytest.raises(ValueError):
        goalgen.propose(chat, "digest", record=tmp_path / "answer.json")
    assert "ran out of room" in json.loads((tmp_path / "answer.json").read_text())["content"]


def test_the_public_api_shows_what_exists_to_proposer_and_reviewer(tmp_path, monkeypatch):
    from pipeline_agents.engineering import driver as drv

    files = {"pkg/table.py": "class Table:\n    def upsert(self, doc, cond=None):\n        pass\n"
             "    def _hidden(self):\n        pass\n",
             "pkg/_wrap.py": "class _Base:\n    def cache_clear(self):\n        pass\n",
             "tests/test_x.py": "def test_y():\n    pass\n"}
    monkeypatch.setattr(drv, "config", lambda root: {})
    monkeypatch.setattr(drv, "git", lambda *a: "c" * 40)
    monkeypatch.setattr("pipeline_agents.engineering.workspace.load_tree", lambda *a: files)
    api = goalgen.public_api(tmp_path)
    assert "class Table: upsert(doc, cond)" in api and "cache_clear()" in api
    assert "_hidden" not in api and "test_y" not in api
    seen = []
    goalgen.review(lambda m: (seen.append(m), '{"verdict": "reject", "reasons": []}')[1],
                   PROPOSAL, api)
    assert "PUBLIC API OF THE TARGET TODAY" in seen[0][1]["content"]


def test_tests_relying_on_a_repository_conftest_fixture_are_a_problem():
    # live 2026-11-17: every authored test of tinydb-count-by took the repository's `db`
    # fixture; where the goal's tests run it does not exist, and all 9 tests errored
    from pipeline_agents.engineering.goalgen import undefined_fixtures

    source = ("import pytest\n\n\n@pytest.fixture\ndef table():\n    return 1\n\n\n"
              "def test_r1_a(db, tmp_path):\n    pass\n\n\n"
              "def test_r1_b(table, monkeypatch):\n    pass\n\n\n"
              "@pytest.mark.parametrize('x, y', [(1, 2)])\ndef test_r2_c(x, y):\n    pass\n")
    assert undefined_fixtures(source) == ["db"]
    assert undefined_fixtures(TESTS) == []


def test_goalgen_without_a_stage_prints_its_usage():
    import pytest

    from pipeline_agents.engineering.driver import goalgen_command

    for args in ([], ["proposals"]):
        with pytest.raises(SystemExit, match="usage: ``goalgen propose"):
            goalgen_command(args)


def test_evaluation_screens_a_proposal_again_whatever_its_stored_screen_says(tmp_path):
    """A seeded proposal written with "screen": [] is screened before any model time."""
    root = _root(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    unsafe = PROPOSAL | {"description": PROPOSAL["description"] + "\nIt sends an email.",
                         "screen": []}
    (run / "proposals.json").write_text(json.dumps([unsafe]))

    def complete(messages):
        raise AssertionError("no review for a proposal the screen refuses")

    out = goalgen.stage_evaluate(run, [root], complete, client=None)
    assert out[unsafe["key"]]["stage"] == "screen"
    assert "behaviour outside the sandbox: email" in out[unsafe["key"]]["problems"]


def test_the_review_sees_the_source_of_what_the_proposal_names(tmp_path, monkeypatch):
    from pipeline_agents.engineering import driver as drv

    big = "class Table:\n    '''doc'''\n" + "".join(
        f"    def m{i}(self):\n        return {i}\n\n" for i in range(400)) + \
        "    def distinct(self, field):\n        return 'DISTINCT-BODY'\n"
    files = {"pkg/cache.py": "class FIFOCache:\n    def popitem(self):\n        return 'FIFO'\n\n"
             "class Other:\n    pass\n\ndef get(x):\n    return x\n",
             "pkg/table.py": big}
    monkeypatch.setattr(drv, "config", lambda root: {})
    monkeypatch.setattr(drv, "git", lambda *a: "c" * 40)
    monkeypatch.setattr("pipeline_agents.engineering.workspace.load_tree", lambda *a: files)
    proposal = PROPOSAL | {"title": "FIFOCache order and Table counts",
                           "description": "1. like Table.distinct\n2. get the order\n3. x"}
    source = goalgen.named_source(tmp_path, proposal)
    assert "return 'FIFO'" in source            # a short class: whole
    assert "DISTINCT-BODY" in source            # a long class: the methods the text names
    assert "return 7\n" not in source           # ... and not the others
    assert "class Other" not in source and "def get" not in source  # not named
    seen = []
    goalgen.review(lambda m: (seen.append(m), '{"verdict": "accept", "reasons": []}')[1],
                   PROPOSAL, "", source)
    assert "SOURCE ON MAIN OF WHAT THE PROPOSAL NAMES" in seen[0][1]["content"]


def test_named_source_degrades_parts_that_do_not_fit_to_signatures(monkeypatch):
    """D174: every named part is represented; one that does not fit shows its signatures."""
    big = "class BigCache:\n" + "".join(f"    def m{i}(self):\n        return {'x' * 60!r}\n"
                                   for i in range(80))
    files = {"pkg/a.py": big + "\n\nclass Small_Thing:\n    def ok(self):\n        return 1\n"}
    monkeypatch.setattr(goalgen, "_main_sources", lambda root, commit=None: files)
    proposal = {"title": "Change BigCache and Small_Thing",
                "description": "BigCache.m3() and Small_Thing"}
    out = goalgen.named_source("r", proposal, limit=2500, whole=10**6)
    assert "# pkg/a.py: BigCache (signatures only" in out and "    def m79(self):" in out
    assert "# pkg/a.py: Small_Thing\nclass Small_Thing:" in out and "return 1" in out
    assert len(out) <= 2900


def test_a_research_informed_proposal_carries_its_verified_quotations_to_the_goal():
    """D172: the background reaches review, author and goal; requirements stay countable."""
    source = {"doc_id": "d1", "page": 4, "title": "A paper", "path": "x.pdf", "passage_id": 7,
              "quote": "the estimator is the mean of the absolute daily return over volume"}
    p = goalgen.with_background(PROPOSAL | {"sources": [source]})
    assert p["description"].startswith(DESCRIPTION) and "[S1] A paper, p.4" in p["description"]
    assert goalgen.screen(p, []) == ["unknown run root 'r'"]  # still 3 numbered requirements
    assert goalgen.with_background(p) == p  # idempotent
    report = {"visible": "v\n", "hidden": "h\n", "kept": ["a"], "coverage": "3 of 3"}
    record = goalgen.goal_record(p, report, "run1")
    assert record["generated"]["sources"][0]["doc_id"] == "d1"
    assert goalgen.with_background(PROPOSAL) is PROPOSAL


def test_evaluation_screens_against_the_reserve_before_any_model_time(tmp_path):
    root = _root(tmp_path)
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "proposals.json").write_text(json.dumps([PROPOSAL]))
    calls = []
    out = goalgen.stage_evaluate(folder, [root], lambda m: calls.append(m), None,
                                 also_recorded=[{"root": "r", "key": "other",
                                                 "title": "Add a clamp helper to mathx"}])
    assert out["clamp-helper"]["stage"] == "screen" and not calls
    assert "overlaps" in out["clamp-helper"]["problems"][0]


def test_a_rejected_specification_is_revised_and_must_still_be_accepted(tmp_path, monkeypatch):
    """D178: review -> revision against the findings -> fresh review (bounded)."""
    root = _root(tmp_path)
    folder = tmp_path / "run"
    folder.mkdir()
    source = {"doc_id": "d", "page": 1, "title": "T", "quote": "a verified quotation of text"}
    (folder / "proposals.json").write_text(json.dumps([PROPOSAL | {"sources": [source]}]))
    revised = DESCRIPTION.replace("3. clamp raises ValueError when lo > hi.",
                                  "3. clamp raises ValueError when lo > hi, checked first.")
    answers = iter([
        '```json\n{"verdict": "reject", "reasons": ["which check comes first?"]}\n```',
        '```json\n' + json.dumps({"description": revised, "changes": ["order"]}) + '\n```',
        '```json\n{"verdict": "accept", "reasons": []}\n```'])
    seen = []

    def complete(messages):
        seen.append(messages)
        return next(answers)

    monkeypatch.setattr(goalgen, "author", lambda *a: {"status": "x"})
    monkeypatch.setattr(goalgen, "validate", lambda r, p, pkg: {"ok": False, "problems": ["v"]})
    out = goalgen.stage_evaluate(folder, [root], complete, None)
    assert out["clamp-helper"]["stage"] == "validation"  # reached authoring after the revision
    revision = json.loads((folder / "review" / "clamp-helper.revision-1.json").read_text())
    assert "checked first" in revision["description"] and revision["changes"] == ["order"]
    assert "[S1] T, p.1" in revision["description"]  # the verified background is kept
    assert "which check comes first?" in seen[1][1]["content"]


def test_revision_is_bounded_and_off_when_disabled(tmp_path):
    root = _root(tmp_path)
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "proposals.json").write_text(json.dumps([PROPOSAL]))
    reject = '```json\n{"verdict": "reject", "reasons": ["vague"]}\n```'
    revise = '```json\n' + json.dumps({"description": DESCRIPTION, "changes": []}) + '\n```'
    calls = []

    def complete(messages):
        calls.append(messages[0]["content"][:20])
        return revise if messages[0]["content"] == goalgen.REVISE_SYSTEM else reject

    out = goalgen.stage_evaluate(folder, [root], complete, None)
    assert out["clamp-helper"] == {"stage": "review", "reasons": ["vague"], "revisions": 2}
    assert len(calls) == 1 + 2 * goalgen.MAX_REVISIONS
    folder2 = tmp_path / "run2"
    folder2.mkdir()
    (folder2 / "proposals.json").write_text(json.dumps([PROPOSAL]))
    calls.clear()
    goalgen.stage_evaluate(folder2, [root], complete, None, revisions=False)
    assert len(calls) == 1


def test_an_operator_goal_gets_an_advisory_review_that_changes_nothing(tmp_path, monkeypatch):
    """D179: the goal review for a recorded goal: written next to its plans, shown in the
    queue, never applied."""
    from pipeline_agents.engineering import driver as drv
    from pipeline_agents.engineering import parking

    root = _root(tmp_path)
    goal = {"key": "op-goal", "title": "An operator goal for mathx", "description": DESCRIPTION,
            "acceptance": "def test_r1_x():\n    assert True\n"}
    (root / "goals" / "op-goal.json").write_text(json.dumps(goal))
    monkeypatch.setattr(goalgen, "public_api", lambda root, commit=None: "")
    monkeypatch.setattr(goalgen, "named_source", lambda root, p, commit=None: "")
    seen = []

    def complete(messages):
        seen.append(messages[1]["content"])
        return '```json\n{"verdict": "reject", "reasons": ["which caller?"]}\n```'

    out = drv.goal_review(root, "op-goal", complete)
    assert out["verdict"] == "reject" and out["advisory"]
    assert "def test_r1_x" not in seen[0]  # only the description is reviewed
    assert json.loads((root / "goals" / "op-goal.json").read_text()) == goal
    monkeypatch.setattr(drv, "objectives", lambda root: None)
    monkeypatch.setattr(parking, "queue_view", parking.queue_view)
    (root / "engineering.json").write_text("{}")
    views = parking.queue_view(root)
    assert "goal review (advisory): reject, 1 finding(s)" in views[0]["detail"]


def test_no_revision_for_a_duplicate_or_when_the_reviser_gives_up():
    calls = []

    def complete(messages):
        calls.append(1)
        return '```json\n{"abandon": "it exists"}\n```'

    p = PROPOSAL
    assert goalgen.revise(complete, p, ["The public API already includes clamp()"]) is None
    assert calls == []  # not even asked
    assert goalgen.revise(complete, p, ["requirement 2 is vague"]) is None and calls == [1]


def test_generated_goals_carry_the_conventions_once_and_revisions_keep_them(tmp_path):
    """D180: one conventions block, after the requirements, before the research background."""
    p = goalgen.with_conventions(PROPOSAL)
    assert goalgen.with_conventions(p) == p and p["description"].count("Conventions (") == 1
    assert goalgen.REQ_RE.findall(p["description"]) == ["1", "2", "3"]
    source = {"doc_id": "d", "page": 1, "title": "T", "quote": "a verified quotation of text"}
    both = goalgen.with_background(p | {"sources": [source]})
    assert both["description"].index("Conventions (") < both["description"].index("[S1]")

    def complete(messages):
        spec = messages[1]["content"].split("REVIEW FINDINGS")[0]
        assert goalgen.CONVENTIONS not in spec and "CONVENTIONS (part of" in messages[1]["content"]
        return '```json\n' + json.dumps({"description": DESCRIPTION, "changes": ["x"]}) + '\n```'

    revised = goalgen.revise(complete, both, ["requirement 2 is vague"])
    d = revised["description"]
    assert d.count("Conventions (") == 1 and d.index("Conventions (") < d.index("[S1]")
    assert "Test only what the specification states" in goalgen.AUTHOR_TASK


def test_a_staged_goal_is_handed_on_at_once(tmp_path, monkeypatch):
    """D177: on_staged runs as soon as a goal validates (before later proposals)."""
    root = _root(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "proposals.json").write_text(json.dumps([PROPOSAL | {"screen": []}]))
    monkeypatch.setattr(goalgen, "author", lambda root, p, client, folder: _package())
    fake = FakeTests(dict.fromkeys(KEPT, "fail"), dict.fromkeys(KEPT, "pass"))
    real = goalgen.validate
    monkeypatch.setattr(goalgen, "validate", lambda r, p, pkg: real(r, p, pkg, fake))
    monkeypatch.setattr(goalgen, "degeneracy_check", lambda root, pkg: {"ran": False,
                                                                        "invariant": []})
    seen = []

    def on_staged(key, p):
        seen.append(key)
        assert (run / "admitted" / f"{key}.json").exists()
        return f"reserve/{key}"

    out = goalgen.stage_evaluate(run, [root], lambda m: '{"verdict": "accept"}', None,
                                 on_staged=on_staged)
    assert seen == ["clamp-helper"] and out["clamp-helper"]["reserved"] == "reserve/clamp-helper"


def test_evaluation_authors_get_a_larger_budget_than_implementers():
    """D181: never smaller than the base limits, at least AUTHOR_SECONDS and AUTHOR_STEPS."""
    from pipeline_agents.engineering.adapter import MANAGER_LIMITS

    limits = goalgen.AUTHOR_LIMITS(MANAGER_LIMITS)
    assert limits.max_seconds == max(MANAGER_LIMITS.max_seconds, goalgen.AUTHOR_SECONDS)
    assert limits.max_steps >= goalgen.AUTHOR_STEPS and limits.final_tool == "submit"


def test_d192_conventions_settle_non_finite_floats_and_replace_the_earlier_block():
    assert "NaN and positive or negative infinity" in goalgen.CONVENTIONS
    old = {"description": "Req\n\n" + goalgen.CONVENTIONS_V1}
    new = goalgen.with_conventions(old)["description"]
    assert new.count("Conventions (") == 1 and goalgen.CONVENTIONS in new
    assert goalgen.with_conventions({"description": new})["description"] == new


def test_a_timed_out_or_stuck_author_is_judged_by_validation_not_by_its_submit_call():
    # D210: live 2026-11-20 spanning-incremental-t was "stuck" after its own tests passed
    names = KEPT + ["test_r3_module_exists"]
    base = dict.fromkeys(names, "error") | {"test_r3_module_exists": "pass"}
    ref = dict.fromkeys(names, "pass")
    for status in ("timeout", "stuck"):
        report = goalgen.validate(None, PROPOSAL, _package(status), FakeTests(base, ref))
        assert report["ok"] and report["salvaged"] == status, report["problems"]
    empty = _package("timeout") | {"files": {}}
    report = goalgen.validate(None, PROPOSAL, empty, FakeTests(base, ref))
    assert not report["ok"] and any("did not submit" in p for p in report["problems"])


REF_DESCRIPTION = (
    "Feature request: numkit/student_t.py ...\n\nReference implementation (written by Flash Next "
    "and run against main in the sandbox: {'pass': 3}; context for the implementer, not a "
    "requirement; the numbered requirements are binding):\n# numkit/student_t.py\nimport math\n"
    "\n# a comment\ndef t_cdf(x, nu):\n    return 0.5\n# tests/test_student_t.py\ndef test_x():"
    "\n    pass\n# numkit/broken.py\ndef cut(")


def test_flash_reference_files_are_seeded_only_as_new_compiling_library_modules(tmp_path):
    proposal = {"key": "k", "description": REF_DESCRIPTION}
    files = goalgen.reference_files(proposal, {"numkit/__init__.py": ""})
    assert list(files) == ["numkit/student_t.py"]  # the test file and the cut file are not
    assert "# a comment" in files["numkit/student_t.py"]  # comments are not file headers
    assert goalgen.reference_files(proposal, {"numkit/student_t.py": "x"}) == {}  # never rewrite
    window = tmp_path / "w1"
    window.mkdir()
    (window / "try-abc.json").write_text(json.dumps({"files": {
        "numkit/new_mod.py": "X = 1\n", "tests/test_new_mod.py": "def test_a(): pass\n"}}))
    seeded = goalgen.reference_files({"key": "k", "description": "no block", "reference":
                                      {"window": "w1", "try": "abc"}}, {}, windows=tmp_path)
    assert seeded == {"numkit/new_mod.py": "X = 1\n"}


def test_a_degenerate_statistic_fails_validation_with_the_evidence(tmp_path, monkeypatch):
    # D215: the 2026-11-20 message-8 defect (a residual mean that is zero for every input)
    root = _root(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "proposals.json").write_text(json.dumps([PROPOSAL | {"screen": []}]))
    monkeypatch.setattr(goalgen, "author", lambda root, p, client, folder: _package())
    fake = FakeTests(dict.fromkeys(KEPT, "fail"), dict.fromkeys(KEPT, "pass"))
    real = goalgen.validate
    monkeypatch.setattr(goalgen, "validate", lambda r, p, pkg: real(r, p, pkg, fake))
    finding = {"function": "mathx.mean_residual", "output": "result", "value": 1e-18,
               "variants": ["noise", "scale", "shuffle"], "call": 0}
    monkeypatch.setattr(goalgen, "degeneracy_check", lambda root, pkg: {
        "ran": True, "invariant": [finding], "size_only": [], "edge": []})
    out = goalgen.stage_evaluate(run, [root], lambda m: json.dumps(
        {"verdict": "accept", "reasons": []}), client=None)
    entry = out["clamp-helper"]
    assert entry["stage"] == "validation" and "cannot vary" in entry["problems"][0]
    assert "mathx.mean_residual" in entry["problems"][0]
    public = json.loads((run / "validation" / "clamp-helper.json").read_text())
    assert public["degeneracy"]["invariant"][0]["function"] == "mathx.mean_residual"


def test_an_author_session_from_an_older_main_is_set_aside_not_resumed(tmp_path):
    """D232 (live 11-21): a checkpoint on another base would raise in restore; the folder is
    kept under a new name and the author starts fresh; a checkpoint on the same base stays."""
    import json as _json

    from pipeline_agents.engineering.goalgen import _set_aside_stale_session

    session = tmp_path / "session"
    session.mkdir()
    (session / "checkpoint.json").write_text(_json.dumps(
        {"index": 3, "workspace": {"base_commit": "a" * 40, "changed": {}}}))
    _set_aside_stale_session(session, "a" * 40)
    assert (session / "checkpoint.json").exists()
    _set_aside_stale_session(session, "b" * 40)
    assert not session.exists()
    kept = tmp_path / ("session-" + "a" * 10 + "-1")
    assert (kept / "checkpoint.json").exists()
    session.mkdir()
    (session / "checkpoint.json").write_text(_json.dumps(
        {"index": 1, "workspace": {"base_commit": "a" * 40, "changed": {}}}))
    _set_aside_stale_session(session, "c" * 40)
    assert (tmp_path / ("session-" + "a" * 10 + "-2")).exists()
    _set_aside_stale_session(tmp_path / "none", "c" * 40)  # nothing there: nothing happens
