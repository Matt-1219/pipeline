"""Tool loop, engineer and reviewer sessions, and engineering tasks through the scheduler
(ADR-044). The model is a scripted fixture throughout: these tests show that the machinery
is correct, never that a model can do the work."""

import json

import pytest
from test_engineering_graph import TREE

from pipeline_agents.contracts import InfrastructureFailure, TaskSpec
from pipeline_agents.engineering.adapter import EngineerAdapter, EngineeringGate
from pipeline_agents.engineering.session import EngineeringTask, EngineerSession
from pipeline_agents.engineering.taskgen import SENTINEL
from pipeline_agents.engineering.testrun import (
    Profile,
    TestService,
    compare,
    require_header,
    required_tests,
)
from pipeline_agents.engineering.toolloop import (
    Limits,
    Tool,
    ToolLoop,
    ToolResult,
    embedded_call,
    validate_arguments,
)
from pipeline_agents.engineering.workspace import Workspace
from pipeline_agents.repository import create_repository, git
from pipeline_agents.scheduler import Scheduler

P = "src/shop/pricing.py"
DEFECT = dict(TREE)
DEFECT[P] = TREE[P].replace("gross * (1 - discount)", "gross * (1 + discount)")
DEFECT["tests/test_pricing.py"] = TREE["tests/test_pricing.py"] + (
    "\n    def test_discount(self):\n"
    "        self.assertEqual(total(self.items, discount=0.5), 6.0)\n")
FAILING = "tests/test_pricing.py::PricingTests::test_discount"
CHECKS = require_header([FAILING]) + SENTINEL
FIX = ("edit", {"path": P, "old": "gross * (1 + discount)", "new": "gross * (1 - discount)"})


class Scripted:
    """A model fixture: each turn is a list of (tool, arguments), a string (an answer
    without a tool call) or an exception to raise."""

    def __init__(self, turns):
        self.turns, self.calls, self.prompts = list(turns), 0, []

    def chat(self, messages, tools, max_tokens, timeout):
        self.prompts.append(messages)
        if self.calls >= len(self.turns):
            raise AssertionError("the script has no more turns")
        turn = self.turns[self.calls]
        self.calls += 1
        if isinstance(turn, Exception):
            raise turn
        usage = {"prompt_tokens": sum(len(m.get("content") or "") for m in messages) // 3,
                 "completion_tokens": 10}  # fmt: skip
        if isinstance(turn, str):
            return {"content": turn, "reasoning": "", "tool_calls": [], "usage": usage}
        calls = [{"id": f"c{self.calls}-{i}", "name": name, "arguments": json.dumps(args)}
                 for i, (name, args) in enumerate(turn)]  # fmt: skip
        return {"content": "", "reasoning": "", "tool_calls": calls, "usage": usage}


def counter_tools(log):
    def bump(args):
        log.append(args["n"])
        return ToolResult(f"bumped {args['n']} " + "x" * args.get("pad", 0))

    def fail(args):
        return ToolResult("it failed", error=True)

    schema = {"type": "object", "properties": {"n": {"type": "integer"},
                                               "pad": {"type": "integer"}}, "required": ["n"]}
    return [Tool("bump", "bump", schema, bump),
            Tool("fail", "fail", {"type": "object", "properties": {}}, fail),
            Tool("done", "done", {"type": "object", "properties": {}},
                 lambda args: ToolResult("ok", finish={"done": True}))]  # fmt: skip


def test_loop_resumes_from_its_transcript_without_repeating_tool_calls(tmp_path):
    log = []
    first = Scripted([[("bump", {"n": 1})], [("bump", {"n": 2}), ("bump", {"n": 3})],
                      InfrastructureFailure("server restarting")])  # fmt: skip
    loop = ToolLoop(first, counter_tools(log), "system", "task", tmp_path / "s")
    with pytest.raises(InfrastructureFailure):
        loop.run()
    assert log == [1, 2, 3]
    second = Scripted([[("bump", {"n": 4})], [("done", {})]])
    resumed = ToolLoop(second, counter_tools(log), "system", "task", tmp_path / "s")
    assert resumed.resumed
    outcome = resumed.run()
    assert outcome.status == "finished" and outcome.result == {"done": True}
    assert log == [1, 2, 3, 4] and outcome.steps == 5
    # the resumed model saw the earlier calls and their results exactly once
    roles = [m["role"] for m in second.prompts[0]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "tool"]
    # a finished session is not run again
    assert ToolLoop(Scripted([]), counter_tools(log), "system", "task", tmp_path / "s"
                    ).run().status == "finished"


def test_a_crash_between_saving_state_and_logging_replays_the_result_once(tmp_path):
    log, saved = [], {}

    def checkpoint(index, event):
        saved.update(index=index, event=event)
        if index == 2:
            raise KeyboardInterrupt  # killed after the state was saved, before the log

    first = Scripted([[("bump", {"n": 1})], [("bump", {"n": 2})]])
    with pytest.raises(KeyboardInterrupt):
        ToolLoop(first, counter_tools(log), "s", "t", tmp_path / "s",
                 checkpoint=checkpoint).run()  # fmt: skip
    assert log == [1, 2]
    second = Scripted([[("done", {})]])
    outcome = ToolLoop(second, counter_tools(log), "s", "t", tmp_path / "s",
                       recover=lambda: (saved["index"], saved["event"])).run()  # fmt: skip
    assert outcome.status == "finished" and log == [1, 2]  # bump 2 was not executed again
    tool_messages = [m for m in second.prompts[0] if m["role"] == "tool"]
    assert len(tool_messages) == 2 and "bumped 2" in tool_messages[1]["content"]


def test_stuck_loops_get_one_nudge_and_then_end(tmp_path):
    turns = [[("fail", {})]] * 4
    outcome = ToolLoop(Scripted(turns), counter_tools([]), "s", "t", tmp_path / "s").run()
    assert outcome.status == "stuck" and outcome.steps == 4
    events = [json.loads(x) for x in (tmp_path / "s/events.jsonl").read_text().splitlines()]
    assert [e["type"] for e in events].count("nudge") == 1
    # answers without a tool call: nudged, then ended
    silent = ToolLoop(Scripted(["thinking"] * 3), counter_tools([]), "s", "t", tmp_path / "q")
    assert silent.run().status == "silent"
    # the step limit is a clean end, and a different call each time is not "stuck"
    busy = ToolLoop(Scripted([[("bump", {"n": i})] for i in range(9)]), counter_tools([]),
                    "s", "t", tmp_path / "b", Limits(max_steps=5))  # fmt: skip
    assert busy.run().status == "steps"


def test_old_results_are_elided_in_batches_and_recent_ones_kept(tmp_path):
    turns = [[("bump", {"n": i, "pad": 900})] for i in range(8)] + [[("done", {})]]
    client = Scripted(turns)
    limits = Limits(context_tokens=1200, keep_recent=2)
    outcome = ToolLoop(client, counter_tools([]), "s", "t", tmp_path / "s", limits).run()
    assert outcome.status == "finished"
    last = [m["content"] for m in client.prompts[-1] if m["role"] == "tool"]
    assert "earlier result elided" in last[0] and "bumped 0" in last[0]  # head kept
    assert all("elided" not in text for text in last[-2:])
    sizes = [sum(len(m.get("content") or "") for m in p) for p in client.prompts]
    assert max(sizes) < 1200 * 4.5 + 1200  # the prompt stays near its budget
    events = [json.loads(x) for x in (tmp_path / "s/events.jsonl").read_text().splitlines()]
    compactions = [e["upto"] for e in events if e["type"] == "compact"]
    assert compactions == sorted(compactions) and len(compactions) < 7  # batches, not each turn


def test_model_output_is_validated_not_trusted(tmp_path):
    schema = {"type": "object", "properties": {"n": {"type": "integer"}, "s": {"type": "string"}},
              "required": ["n"]}  # fmt: skip
    assert validate_arguments(schema, {"n": "7", "security_risk": "LOW"}) == ({"n": 7}, None)
    assert validate_arguments(schema, {"s": "x"})[1].startswith("missing required argument n")
    assert validate_arguments(schema, {"n": True})[1] == "'n' must be an integer"
    assert validate_arguments(schema, {"n": 1, "s": 5})[1] == "'s' must be of type string"
    text = 'I will call <tool_call>{"name": "bump", "arguments": {"n": 3}}</tool_call>'
    assert embedded_call(text, {"bump"})["arguments"] == {"n": 3}
    assert embedded_call('```json\n{"name": "other", "arguments": {}}\n```', {"bump"}) is None
    log = []
    client = Scripted([[("nope", {})], [("bump", {"x": 1})], [("done", {})]])
    client.turns[1] = [("bump", {"x": 1})]
    outcome = ToolLoop(client, counter_tools(log), "s", "t", tmp_path / "s").run()
    assert outcome.status == "finished" and log == []
    replies = [m["content"] for m in client.prompts[-1] if m["role"] == "tool"]
    assert "Unknown tool 'nope'" in replies[0] and "missing required argument n" in replies[1]


def test_regression_comparison_and_required_tests():
    before = {"t.py::a": "pass", "t.py::b": "fail", "t.py::c": "pass", "u.py::d": "pass"}
    after = {"t.py::a": "pass", "t.py::b": "pass", "t.py::c": "fail", "t.py::new": "pass"}
    verdict = compare(before, after, ran={"t.py"})
    assert (verdict.fixed, verdict.broken, verdict.new_passing) == (
        ["t.py::b"], ["t.py::c"], ["t.py::new"])
    # a passing test that disappears from a file that ran is broken, not forgotten
    assert compare(before, {"t.py::a": "pass", "t.py::b": "fail"}, ran={"t.py"}).broken == [
        "t.py::c"]
    assert compare(before, after).broken == ["t.py::c", "u.py::d"]  # full run: u.py missing
    # D238: a test that passed and is skipped (or expected to fail) now is broken; a test
    # skipped before and after is not
    skipped = compare({"t.py::a": "pass", "t.py::s": "skip"},
                      {"t.py::a": "skip", "t.py::s": "skip"})
    assert skipped.broken == ["t.py::a"] and skipped.still_failing == []
    header = require_header(["t.py::b", "u.py::d"])
    assert required_tests(header + "def test_x():\n    pass\n") == ["t.py::b", "u.py::d"]


def shop_repo(tmp_path):
    repo = create_repository(tmp_path / "project", DEFECT)
    return repo, git(repo, "rev-parse", "refs/heads/main")


def service(repo, tmp_path):
    return TestService(repo, Profile(style="unittest", timeout=60), tmp_path / "tests")


@pytest.mark.docker
def test_engineer_session_fixes_a_defect_and_cannot_submit_a_broken_change(tmp_path):
    repo, head = shop_repo(tmp_path)
    task = EngineeringTask("make test_discount pass", scope=("src/",),
                           acceptance=CHECKS,
                           failing_tests=(FAILING,))  # fmt: skip
    client = Scripted([
        [("search", {"query": "discount"}), ("view", {"target": "total"})],
        # an edit that breaks callers elsewhere: reported at once, refused at submit
        [("edit", {"path": P, "old": "def total(items, discount=0.0):",
                   "new": "def total(items, rate, discount=0.0):"})],
        [("submit", {"summary": "done"})],
        [("undo", {})],
        [("edit", {"path": "tests/test_pricing.py", "old": "6.0", "new": "18.0"})],
        [("submit", {"summary": "nothing changed"})],
        [("run_tests", {})],  # nothing changed yet: the required test still fails
        [FIX],
        [("run_tests", {})],
        [("submit", {"summary": "discount is subtracted"})],
    ])  # fmt: skip
    ws = Workspace.from_repo(repo, head, scope=("src/",))
    session = EngineerSession(ws, client, tmp_path / "session", task, service(repo, tmp_path))
    first_prompt = session.task_message()
    assert "LIKELY LOCATIONS" in first_prompt and f"{P}::total" in first_prompt
    result = session.run()
    assert result.status == "submitted" and list(result.files) == [P]
    assert "gross * (1 - discount)" in result.files[P]
    replies = [json.loads(x) for x in (tmp_path / "session/events.jsonl").read_text()
               .splitlines()]  # fmt: skip
    tools = [e for e in replies if e["type"] == "tool"]
    by_name = {}
    for e in tools:
        by_name.setdefault(e["name"], []).append(e)
    assert "problems_introduced_by_your_changes" in by_name["edit"][0]["text"]
    assert "inconsistent" in by_name["submit"][0]["text"] and by_name["submit"][0]["error"]
    assert "outside this task's scope" in by_name["edit"][1]["text"]  # tests are not in scope
    assert "Nothing to submit" in by_name["submit"][1]["text"]
    assert "REQUIRED tests not passing" in by_name["run_tests"][0]["text"]
    assert by_name["run_tests"][1]["text"].startswith("PASSED") and FAILING in (
        by_name["run_tests"][1]["text"])
    assert by_name["submit"][2]["finish"] == {"summary": "discount is subtracted"}
    assert git(repo, "rev-parse", "refs/heads/main") == head  # a session never writes the repo


@pytest.mark.docker
def test_engineering_task_escalates_with_a_diff_and_is_integrated_by_the_scheduler(tmp_path):
    repo, head = shop_repo(tmp_path)
    tests = service(repo, tmp_path)
    scripts = {
        # the worker changes the wrong thing, its tests fail, and it runs out of answers
        ("worker", "implementer"): lambda: Scripted([
            [("edit", {"path": P, "old": "RATE = 0.2", "new": "RATE = 0.1"})],
            [("run_tests", {})], "I am not sure.", "Still thinking.", "Hm."]),
        ("manager", "implementer"): lambda: Scripted([[FIX], [("submit", {"summary": "fix"})]]),
        ("manager", "critic"): lambda: Scripted([
            [("view", {"target": "total"})],
            [("run_tests", {"test_source": (
                "import unittest\nfrom shop.pricing import total\nfrom shop.models import Item\n\n"
                "class T(unittest.TestCase):\n    def test_zero(self):\n"
                "        self.assertEqual(total([Item('a', 10.0)], discount=0.0), 12.0)\n")})],
            [("submit_review", {"approved": True, "findings": []})]]),
    }  # fmt: skip
    seen = []

    def factory(agent, model, role):
        tier = "manager" if agent.startswith("manager") else "worker"
        client = scripts[(tier, role)]()
        seen.append((agent, role, client))
        return EngineerAdapter(tmp_path / "inference", client, f"engineer/{model}/{role}",
                               tests, graph_db=tmp_path / "graph.db")  # fmt: skip

    sched = Scheduler(tmp_path / "runtime", repo, factory, lambda: EngineeringGate(tests),
                      poll=0.02, health=lambda: (True, "fixture"))  # fmt: skip
    spec = TaskSpec("repair-discount", "tests/test_pricing.py test_discount fails; fix the "
                    "production code", ("src/shop/",), "engineering.repair", CHECKS, (), 3)
    sched.submit_engineering(spec, "worker", "manager-engineering",
                             {"failing_tests": [FAILING], "targets": ["tests/test_pricing.py"]})
    summary = sched.run(max_seconds=240)
    task = sched.store.task("repair-discount")
    assert task["state"] == "integrated", (summary, json.loads(task["feedback"]))
    assert summary["states"] == {"integrated": 1}
    main = git(repo, "rev-parse", "refs/heads/main")
    assert main != head
    assert "gross * (1 - discount)" in git(repo, "show", f"{main}:{P}")
    assert "RATE = 0.2" in git(repo, "show", f"{main}:{P}")  # the worker's change is not there
    kinds = [r["kind"] for r in sched.store.db.execute("SELECT kind FROM events ORDER BY rowid")]
    assert "escalated" in kinds and "worker_draft_handed_off" in kinds
    # the escalated manager received the worker's change as a diff, not as whole files
    feedback = json.loads(task["feedback"])
    assert any("-RATE = 0.2" in f and "+RATE = 0.1" in f for f in feedback)
    manager_prompt = next(c for a, r, c in seen if a.startswith("manager")
                          and r == "implementer").prompts[0][1]["content"]  # fmt: skip
    assert "FEEDBACK ON EARLIER ATTEMPTS" in manager_prompt and "+RATE = 0.1" in manager_prompt
    # the reviewer saw the diff and the gate's verdict, never the implementer's conversation
    review_prompt = next(c for a, r, c in seen if r == "critic").prompts[0][1]["content"]
    assert "gross * (1 - discount)" in review_prompt and "Independent checks" in review_prompt
    assert "fixed (1)" in review_prompt and "summary" not in review_prompt.lower().split(
        "deterministic evidence")[0][-200:]
    check = sched.store.db.execute("SELECT result FROM checks").fetchone()
    assert json.loads(check["result"])["metadata"]["fixed"] == 1
    sched.close()


def _engineering_image():
    import subprocess

    from pipeline_agents.engineering.testrun import ENGINEERING_IMAGE

    found = subprocess.run(["docker", "image", "inspect", ENGINEERING_IMAGE],
                           capture_output=True).returncode == 0  # fmt: skip
    return ENGINEERING_IMAGE if found else None


@pytest.mark.docker
def test_pytest_profile_reports_repository_and_acceptance_tests_in_one_form(tmp_path):
    # Found live (2026-11-12): pytest names a file outside its rootdir without the
    # directory, so acceptance outcomes were never recognized and no session could submit.
    image = _engineering_image()
    if image is None:
        pytest.skip("the engineering sandbox image is not built on this host")
    files = dict(DEFECT)
    files["tests/test_plain.py"] = "from shop.pricing import RATE\n\n\ndef test_rate():\n" \
        "    assert RATE == 0.2\n"
    repo = create_repository(tmp_path / "project", files)
    head = git(repo, "rev-parse", "refs/heads/main")
    tests = TestService(repo, Profile(style="pytest", image=image, timeout=120),
                        tmp_path / "tests")  # fmt: skip
    checks = {"test_acceptance.py": require_header([FAILING]) + SENTINEL
              + "\n\ndef test_plain_function():\n    assert True\n"}  # fmt: skip
    broken = tests.evaluate(head, None, None, checks)
    assert broken.acceptance == {
        "checks/test_acceptance.py::TaskDeclaration::test_task_declares_required_tests": "pass",
        "checks/test_acceptance.py::test_plain_function": "pass"}
    assert broken.report.outcomes["tests/test_plain.py::test_rate"] == "pass"
    assert broken.report.outcomes[FAILING] == "fail"
    assert broken.required_missing == [FAILING] and not broken.passed
    fixed = tests.evaluate(head, {P: TREE[P]}, ["tests/test_pricing.py"], checks)
    assert fixed.passed and fixed.regression.fixed == [FAILING]


def test_the_last_call_offers_only_the_final_tool(tmp_path):
    client = Scripted([[("bump", {"n": 1})], [("bump", {"n": 2})], [("done", {})]])
    offered = []
    original = client.chat

    def chat(messages, tools, max_tokens, timeout):
        offered.append([t["function"]["name"] for t in tools])
        return original(messages, tools, max_tokens, timeout)

    client.chat = chat
    outcome = ToolLoop(client, counter_tools([]), "s", "t", tmp_path / "s",
                       Limits(max_steps=3, final_tool="done")).run()  # fmt: skip
    assert outcome.status == "finished" and outcome.steps == 3
    assert offered[0] == ["bump", "fail", "done"] and offered[-1] == ["done"]
    assert "one tool call left" in client.prompts[-1][-1]["content"]


def test_a_model_that_ignores_the_final_tool_cannot_loop_at_the_last_step(tmp_path):
    client = Scripted([[("bump", {"n": i})] for i in range(10)])
    outcome = ToolLoop(client, counter_tools([]), "s", "t", tmp_path / "s",
                       Limits(max_steps=3, final_tool="done")).run()  # fmt: skip
    assert outcome.status == "steps" and "refused instead of done" in outcome.detail
    assert client.calls == 2 + 4  # two real calls, three refused ones, the fourth ends it


def test_two_calls_in_one_answer_cannot_use_up_the_final_tools_call(tmp_path):
    # Found live 2026-11-13: a plan reviewer answered with two calls at 14 of 16, so the turn
    # offering only the final tool never came and the session ended without a verdict.
    client = Scripted([[("bump", {"n": 1})], [("bump", {"n": 2}), ("bump", {"n": 3})],
                       [("done", {})]])  # fmt: skip
    log = []
    outcome = ToolLoop(client, counter_tools(log), "s", "t", tmp_path / "s",
                       Limits(max_steps=3, final_tool="done")).run()  # fmt: skip
    assert outcome.status == "finished" and outcome.steps == 3
    assert log == [1, 2]  # the third bump was answered "reserved", not run
    assert "reserved for done" in json.dumps(client.prompts[-1])


def test_a_session_that_only_reads_is_moved_to_commit_its_work(tmp_path):
    # Found live 2026-11-13: a 27B planner used 44 of 45 calls re-reading three files and
    # added no item. Commit phase: nudge at half the calls, then only the commit tools.
    client = Scripted([[("fail", {"q": i})] for i in range(16)]
                      + [[("bump", {"n": 1})], [("done", {})]])
    offered = []
    original = client.chat

    def chat(messages, tools, max_tokens, timeout):
        offered.append([t["function"]["name"] for t in tools])
        return original(messages, tools, max_tokens, timeout)

    client.chat = chat
    log = []
    outcome = ToolLoop(client, counter_tools(log), "s", "t", tmp_path / "s",
                       Limits(max_steps=20, final_tool="done", commit_tools=("bump",),
                              commit_at=0.5, stuck_repeats=99)).run()  # fmt: skip
    assert outcome.status == "finished" and log == [1]
    assert offered[9] == ["bump", "fail", "done"]  # before the nudge: everything
    assert "have not called bump yet" in json.dumps(client.prompts[10])
    assert offered[15] == ["bump", "done"]  # from call 15 on: commit or finish
    assert "Not run: only bump, done are available" in json.dumps(client.prompts[16])
    assert offered[17] == ["bump", "fail", "done"]  # committed: the phase is over


def test_the_commit_phase_also_starts_by_time(tmp_path):
    """D131: a session whose calls are slow reaches its time limit before half its calls; the
    nudge and the restriction come by the charged time too."""
    client = Scripted([[("fail", {"q": i})] for i in range(18)]
                      + [[("bump", {"n": 1})], [("done", {})]])
    offered = []
    original = client.chat

    def chat(messages, tools, max_tokens, timeout):
        offered.append([t["function"]["name"] for t in tools])
        return original(messages, tools, max_tokens, timeout)

    client.chat = chat
    now = [0.0]

    def clock():  # every model call and tool call takes 50 s
        now[0] += 25.0
        return now[0]

    log = []
    outcome = ToolLoop(client, counter_tools(log), "s", "t", tmp_path / "s",
                       Limits(max_steps=40, max_seconds=1000, final_tool="done",
                              commit_tools=("bump",), commit_at=0.5, stuck_repeats=99),
                       clock=clock).run()  # fmt: skip
    assert outcome.status == "finished" and log == [1]
    nudge = next(i for i, p in enumerate(client.prompts)
                 if "have not called bump" in json.dumps(p))  # fmt: skip
    assert nudge == 10  # half the time (500 s at 50 s a step), not half the calls (20)
    restricted = next(i for i, o in enumerate(offered) if o == ["bump", "done"])
    assert restricted == 15  # three quarters of the time (750 s), not call 30


def test_a_judging_session_must_decide_once_most_of_its_time_is_used(tmp_path):
    """D139: without commit tools (a review, an adjudication), the final tool alone is offered
    from 85% of the charged time; sessions with commit tools are unaffected."""
    client = Scripted([[("fail", {"q": i})] for i in range(17)] + [[("done", {})]])
    offered = []
    original = client.chat

    def chat(messages, tools, max_tokens, timeout):
        offered.append([t["function"]["name"] for t in tools])
        return original(messages, tools, max_tokens, timeout)

    client.chat = chat
    now = [0.0]

    def clock():
        now[0] += 25.0  # 50 s per call and its tool
        return now[0]

    log = []
    outcome = ToolLoop(client, counter_tools(log), "s", "t", tmp_path / "s",
                       Limits(max_steps=40, max_seconds=1000, final_tool="done",
                              stuck_repeats=99), clock=clock).run()  # fmt: skip
    assert outcome.status == "finished"
    first = next(i for i, o in enumerate(offered) if o == ["done"])
    assert first == 17  # 850 s at 50 s a call, long before step 39
    assert "Your time is almost used" in json.dumps(client.prompts[first])


def test_an_ended_session_is_not_resumed_but_an_interrupted_one_is(tmp_path):
    from pipeline_agents.contracts import Context

    adapter = EngineerAdapter(tmp_path / "inference", None, "engineer/x/critic", None)
    context = Context("task-1234567", "o", ("src/",), "base", {}, {})
    first = adapter._session_dir(context, "review")
    first.mkdir(parents=True)
    (first / "events.jsonl").write_text('{"type": "start"}\n{"type": "tool"}\n')
    assert adapter._session_dir(context, "review") == first  # interrupted: resume
    (first / "events.jsonl").write_text('{"type": "start"}\n{"type": "end", "status": "steps"}\n')
    second = adapter._session_dir(context, "review")
    assert second != first and second.name == first.name + "-2"


def test_broken_tests_are_confirmed_by_reruns_before_they_count(tmp_path):
    from pipeline_agents.engineering.testrun import Regression, TestReport

    tests = TestService(tmp_path, Profile(), tmp_path / "w")
    outcomes = iter([{"t.py::flaky": "pass", "t.py::real": "fail"},
                     {"t.py::flaky": "pass", "t.py::real": "pass"}])
    calls = []

    def run(commit, overlay, files, checks):
        calls.append(files)
        return TestReport(True, outcomes=next(outcomes), reported=True)

    tests.run = run
    report = TestReport(False, outcomes={"t.py::flaky": "fail", "t.py::real": "fail",
                                         "t.py::p[1]": "fail"}, reported=True)  # fmt: skip
    g = Regression(broken=["t.py::flaky", "t.py::gone", "t.py::p[1]", "t.py::real"])
    tests.confirm_broken("c", None, report, g)
    assert g.flaky == ["t.py::flaky"]  # passed both reruns
    assert g.broken == ["t.py::gone", "t.py::p[1]", "t.py::real"]  # missing, param, failed once
    assert calls[0] == [{"file": "t.py", "only": "flaky"}, {"file": "t.py", "only": "real"}]
    many = Regression(broken=[f"t.py::x{i}" for i in range(11)])
    tests.confirm_broken("c", None, TestReport(False, outcomes={t: "fail" for t in many.broken},
                                               reported=True), many)  # fmt: skip
    assert len(many.broken) == 11 and not many.flaky and len(calls) == 2  # never rerun


def test_engineer_refactors_with_rename_and_move_tools(tmp_path):
    from test_engineering_edits import MOVE_TREE

    ws = Workspace(dict(MOVE_TREE), base_commit="0" * 40)
    client = Scripted([
        [("move_symbol", {"symbol": "pure", "destination": "pkg/numbers.py"})],
        [("rename_symbol", {"symbol": "pure", "new_name": "doubled"})],
        [("submit", {"summary": "moved and renamed"})],
    ])  # fmt: skip
    task = EngineeringTask("Move pure to pkg/numbers.py and call it doubled.")
    result = EngineerSession(ws, client, tmp_path / "s", task).run()
    assert result.status == "submitted"
    assert "def doubled" in result.files["pkg/numbers.py"]
    assert "from pkg.numbers import doubled" in result.files["pkg/b.py"]
    assert "reexport_left_in_source" in json.dumps(client.prompts[1])


def test_a_rerun_that_cannot_run_excuses_nothing(tmp_path):
    # The hierarchy's flaky-memory change (2026-11-13) treated a failing rerun as "not
    # reproduced" and excused every broken test; the gate must fail closed instead.
    from pipeline_agents.engineering.testrun import Regression, TestReport

    tests = TestService(tmp_path, Profile(), tmp_path / "w")

    def run(commit, overlay, files, checks):
        raise RuntimeError("sandbox unavailable")

    tests.run = run
    report = TestReport(False, outcomes={"t.py::a": "fail"}, reported=True)
    g = Regression(broken=["t.py::a"])
    with pytest.raises(RuntimeError):
        tests.confirm_broken("c", None, report, g)
    assert g.broken == ["t.py::a"] and g.flaky == [] and tests.known_flaky() == {}


def test_a_tool_call_the_server_cannot_parse_is_answered_not_fatal(tmp_path):
    import io
    import urllib.error

    from pipeline_agents.engineering import toolloop

    def bad():
        return urllib.error.HTTPError("u", 500, "x", {}, io.BytesIO(
            b'{"error":{"message":"Failed to parse tool call arguments as JSON: missing"}}'))

    class Client(toolloop.PoolClient):
        def __init__(self, script):
            self.endpoint, self.key, self.options = "http://127.0.0.1:9", "", {}

    def fake_urlopen(script):
        def opener(request, timeout):
            item = script.pop(0)
            if callable(item):
                raise item()
            return io.BytesIO(json.dumps(item).encode())
        return opener

    ok = {"choices": [{"message": {"content": "", "tool_calls": [{"id": "1", "function": {
        "name": "done", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}], "usage": {}}
    script = [bad, ok]
    original = toolloop.urllib.request.urlopen
    toolloop.urllib.request.urlopen = fake_urlopen(script)
    try:
        outcome = ToolLoop(Client([]), counter_tools([]), "s", "t", tmp_path / "s",
                           Limits(max_steps=5, final_tool="done")).run()  # fmt: skip
        assert outcome.status == "finished"
        events = [json.loads(x) for x in (tmp_path / "s/events.jsonl").read_text().splitlines()]
        assert any(e["type"] == "nudge" and "not valid JSON" in e["text"] for e in events)
        script[:] = [bad, bad, bad, bad]
        outcome = ToolLoop(Client([]), counter_tools([]), "s", "t", tmp_path / "s2",
                           Limits(max_steps=5, final_tool="done")).run()  # fmt: skip
        assert outcome.status == "silent"  # bounded: the session ends, the run does not die
    finally:
        toolloop.urllib.request.urlopen = original


def test_time_waiting_for_a_model_slot_is_not_charged_to_the_session(tmp_path):
    """D110: a call's wall time beyond the server's own prefill and decode is queueing; the
    session budget does not count it, and a wall-clock ceiling still bounds the session."""
    now = [0.0]

    class Queued:
        calls = 0
        timeouts = []

        def chat(self, messages, tools, max_tokens, timeout):
            self.calls += 1
            self.timeouts.append(timeout)
            now[0] += 400.0  # 395 s waiting for a slot, 5 s of server work
            return {"content": "", "reasoning": "", "usage": {},
                    "timings": {"prompt_ms": 1000.0, "predicted_ms": 4000.0},
                    "tool_calls": [{"id": f"c{self.calls}", "name": "bump",
                                    "arguments": json.dumps({"n": self.calls})}]}

    log = []
    limits = Limits(max_steps=40, max_seconds=1500, final_tool="")
    loop = ToolLoop(Queued(), counter_tools(log), "s", "t", tmp_path / "s", limits,
                    clock=lambda: now[0])
    outcome = loop.run()
    # without D110 the session would have timed out after 4 calls (1,600 s of wall time)
    assert outcome.status == "timeout" and "wall-clock ceiling" in outcome.detail
    assert len(log) == 12  # 3 x 1,500 s of wall time, while only ~60 s were charged
    assert loop._elapsed() < 100
    assert all(e.get("queued", 0) > 390 for e in loop.events if e["type"] == "assistant")
    # each call may wait in the queue beyond its own time limit, within the ceiling
    assert loop.client.timeouts[0] == limits.call_timeout + 900.0


def test_a_server_that_goes_away_and_comes_back_is_retried_within_bounds():
    """D108: a pool restart answers 'connection refused' / 5xx for a while; the client
    retries with a bounded backoff instead of failing the session (and the driver)."""
    import io
    import urllib.error

    from pipeline_agents.engineering import toolloop

    class Client(toolloop.PoolClient):
        def __init__(self):
            self.endpoint, self.key, self.options = "http://127.0.0.1:9", "", {}
            self.retry_backoff, self.pauses = (1.0, 2.0), []
            self.sleep = self.pauses.append

    ok = {"choices": [{"message": {"content": "hi", "tool_calls": []},
                       "finish_reason": "stop"}], "usage": {}}

    def run(script):
        def opener(request, timeout):
            item = script.pop(0)
            if isinstance(item, Exception):
                raise item
            return io.BytesIO(json.dumps(item).encode())
        original = toolloop.urllib.request.urlopen
        toolloop.urllib.request.urlopen = opener
        try:
            client = Client()
            return client, client.chat([], [], 10, 5)
        finally:
            toolloop.urllib.request.urlopen = original

    refused = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    down = urllib.error.HTTPError("u", 503, "x", {}, io.BytesIO(b"loading"))
    client, answer = run([refused, down, ok])
    assert answer["content"] == "hi" and client.pauses == [1.0, 2.0]
    with pytest.raises(toolloop.InfrastructureFailure):
        run([refused, refused, refused])
    # D150: a failure after a long (served) attempt starts a new outage with fresh retries
    times = iter([0, 1, 1, 2, 2, 100, 100, 101, 101, 102])  # the third attempt is served

    def served(script):
        Client.clock = staticmethod(lambda: next(times))
        try:
            return run(script)
        finally:
            del Client.clock
    reset = urllib.error.URLError(ConnectionResetError(104, "reset by peer"))
    client, answer = served([refused, refused, reset, refused, ok])
    assert answer["content"] == "hi" and client.pauses == [1.0, 2.0, 1.0, 2.0]


def test_a_final_submission_refused_at_the_last_step_can_be_corrected_within_a_grace(tmp_path):
    """D108: the final tool refused at the last step (a validation rule) gets up to two more
    final-only steps instead of ending the session without a result."""
    calls = []

    def submit(args):
        calls.append(args)
        if not args.get("ok"):
            return ToolResult("refused: fix the submission", error=True)
        return ToolResult("done", finish={"ok": True})

    tools = counter_tools([]) + [Tool("submit", "s", {"type": "object", "properties": {
        "ok": {"type": "boolean"}}}, submit)]
    turns = [[("bump", {"n": 1})], [("submit", {"ok": False})], [("submit", {"ok": False})],
             [("submit", {"ok": True})]]
    outcome = ToolLoop(Scripted(turns), tools, "s", "t", tmp_path / "a",
                       Limits(max_steps=2, final_tool="submit")).run()
    assert outcome.status == "finished" and len(calls) == 3
    stubborn = [[("bump", {"n": 1})]] + [[("submit", {"ok": False})]] * 5
    outcome = ToolLoop(Scripted(stubborn), tools, "s", "t", tmp_path / "b",
                       Limits(max_steps=2, final_tool="submit")).run()
    assert outcome.status == "steps" and "4 tool calls" in outcome.detail  # 2 + grace 2


def test_an_answer_cut_at_the_token_limit_gets_a_larger_budget_next(tmp_path):
    """D108: after a cut-off or unparsable answer the next call may use twice the budget."""
    budgets = []

    class Cut:
        calls = 0

        def chat(self, messages, tools, max_tokens, timeout):
            self.calls += 1
            budgets.append(max_tokens)
            if self.calls == 1:
                return {"content": "", "reasoning": "", "tool_calls": [], "usage": {},
                        "finish_reason": "malformed_tool_call", "error": "unterminated"}
            return {"content": "", "reasoning": "", "usage": {}, "finish_reason": "tool_calls",
                    "tool_calls": [{"id": "c", "name": "done", "arguments": "{}"}]}

    tools = [Tool("done", "d", {"type": "object", "properties": {}},
                  lambda a: ToolResult("ok", finish={}))]
    ToolLoop(Cut(), tools, "s", "t", tmp_path / "s",
             Limits(max_steps=5, max_tokens=100, final_tool="done")).run()
    assert budgets == [100, 200]



def test_a_large_call_cut_off_is_told_its_size_and_to_write_in_parts(tmp_path):
    """D254 (live 11-23): an evaluation author's create_file for a 15,000-character test file
    was cut off; told only "not valid JSON ... shorter text fields", it sent the same call three
    times (cut at the same column each time) and the session ended silent with no tests."""
    err = ("Failed to parse tool call arguments as JSON: [json.exception.parse_error.101] parse "
           "error at line 1, column 15120: syntax error")

    class Cut:
        calls = 0

        def chat(self, messages, tools, max_tokens, timeout):
            self.calls += 1
            if self.calls <= 2:
                return {"content": "", "reasoning": "", "tool_calls": [], "usage": {},
                        "finish_reason": "malformed_tool_call", "error": err}
            return {"content": "", "reasoning": "", "usage": {}, "finish_reason": "tool_calls",
                    "tool_calls": [{"id": "c", "name": "done", "arguments": "{}"}]}

    tools = [Tool("done", "d", {"type": "object", "properties": {}},
                  lambda a: ToolResult("ok", finish={}))]
    ToolLoop(Cut(), tools, "s", "t", tmp_path / "s",
             Limits(max_steps=5, max_tokens=100, final_tool="done")).run()
    nudges = [json.loads(x)["text"] for x in (tmp_path / "s" / "events.jsonl").read_text()
              .splitlines() if '"nudge"' in x]
    assert "15,120 characters" in nudges[0] and "in parts" in nudges[0]
    assert "same place" not in nudges[0] and "same place" in nudges[1]


def test_a_small_malformed_call_keeps_the_plain_nudge(tmp_path):
    class Cut:
        calls = 0

        def chat(self, messages, tools, max_tokens, timeout):
            self.calls += 1
            if self.calls == 1:
                return {"content": "", "reasoning": "", "tool_calls": [], "usage": {},
                        "finish_reason": "malformed_tool_call",
                        "error": "parse error at line 1, column 40: syntax error"}
            return {"content": "", "reasoning": "", "usage": {}, "finish_reason": "tool_calls",
                    "tool_calls": [{"id": "c", "name": "done", "arguments": "{}"}]}

    tools = [Tool("done", "d", {"type": "object", "properties": {}},
                  lambda a: ToolResult("ok", finish={}))]
    ToolLoop(Cut(), tools, "s", "t", tmp_path / "s",
             Limits(max_steps=5, max_tokens=100, final_tool="done")).run()
    text = (tmp_path / "s" / "events.jsonl").read_text()
    assert "not valid JSON" in text and "in parts" not in text

def test_decoding_slowed_by_other_models_is_not_charged_below_the_rate_floor(tmp_path):
    """D110: a call that decoded 100 tokens in 50 s on a model that does 10 tok/s alone is
    charged 10 s (plus prefill); the 40 s of contention are not."""
    now = [0.0]

    class Slow:
        calls = 0

        def chat(self, messages, tools, max_tokens, timeout):
            self.calls += 1
            now[0] += 52.0
            return {"content": "", "reasoning": "", "usage": {},
                    "timings": {"prompt_ms": 2000.0, "predicted_ms": 50000.0, "predicted_n": 100},
                    "tool_calls": [{"id": f"c{self.calls}", "name": "bump",
                                    "arguments": json.dumps({"n": self.calls})}]}

    loop = ToolLoop(Slow(), counter_tools([]), "s", "t", tmp_path / "s",
                    Limits(max_steps=3, max_seconds=1000, rate_floor=10.0, final_tool=""),
                    clock=lambda: now[0])
    loop.run()
    charged = [e["seconds"] - e.get("queued", 0) for e in loop.events if e["type"] == "assistant"]
    assert all(abs(c - 12.0) < 0.01 for c in charged), charged


def test_an_implementer_starts_with_its_scope_and_the_outlines_of_what_it_imports():
    """D114: the orientation digest: in-scope files whole (draft included), imported
    repository modules as outlines, bounded."""
    from pipeline_agents.engineering.session import orientation
    from pipeline_agents.engineering.workspace import Workspace

    files = {"pkg/__init__.py": "", "pkg/table.py": "class Table:\n    def insert(self, d):\n"
             "        return 1\n", "pkg/tx.py": "from .table import Table\nfrom pkg import x\n\n"
             "def begin():\n    return Table()\n", "tests/test_tx.py": "def test_x():\n    pass\n"}
    ws = Workspace(files, base_commit="c0", scope=("pkg/tx.py",))
    ws.files["pkg/tx.py"] += "\n\ndef draft():\n    pass\n"  # an applied draft
    ws._graph = None
    text = orientation(ws, ("pkg/tx.py",))
    assert "--- pkg/tx.py (complete)" in text and "def draft" in text
    assert "--- pkg/table.py (outline)" in text and "insert" in text
    assert "test_x" not in text
    assert orientation(ws, ("pkg/tx.py",), budget=10) == ""


def test_a_continuation_gets_the_text_its_previous_attempt_read(tmp_path):
    """D127: the regions a previous session viewed outside the scope, merged per file, as
    their current text; in-scope files and outlines are left to the orientation digest."""
    import json as _json

    from pipeline_agents.engineering.session import previous_reading
    from pipeline_agents.engineering.workspace import Workspace

    files = {"pkg/a.py": "".join(f"A{i} = {i}\n" for i in range(1, 301)),
             "pkg/mine.py": "M = 1\n", "pkg/b.py": "B = 1\nC = 2\n"}
    ws = Workspace(files, scope=("pkg/mine.py",))
    log = tmp_path / "s"
    log.mkdir()
    events = [
        {"type": "tool", "name": "view",
         "text": "pkg/a.py (lines 1-120 of 300; next: start=121)\n"},
        {"type": "tool", "name": "view", "text": "pkg/a.py (lines 121-240 of 300)\n"},
        {"type": "tool", "name": "view", "text": "pkg/a.py (lines 30-60 of 300)\n"},
        {"type": "tool", "name": "view", "text": "A.f  (pkg/b.py lines 1-2)\n"},
        {"type": "tool", "name": "view", "text": "pkg/mine.py (lines 1-1 of 1)\n"},
        {"type": "tool", "name": "view", "text": "pkg/a.py (300 lines). Outline ...\n"},
        {"type": "tool", "name": "view", "error": True, "text": "pkg/b.py (lines 1-2 of 2)\n"},
        {"type": "tool", "name": "search", "text": "pkg/b.py (lines 1-2 of 2)\n"},
    ]
    (log / "events.jsonl").write_text("\n".join(_json.dumps(e) for e in events) + "\n")
    text = previous_reading(log, ws, ("pkg/mine.py",))
    heads = [line for line in text.splitlines() if line.startswith("---")]
    assert heads == ["--- pkg/a.py lines 1-120", "--- pkg/a.py lines 121-240",
                     "--- pkg/b.py lines 1-2"]  # merged per window, contained view skipped
    assert "A57 = 57" in text and "pkg/mine.py" not in text
    small = previous_reading(log, ws, ("pkg/mine.py",), budget=200)
    assert small.startswith("--- pkg/b.py")  # a smaller region still fits
    assert previous_reading(tmp_path / "missing", ws, ()) == ""


def test_one_view_call_can_show_several_symbols(tmp_path):
    """D147: a 27B turn costs about a minute; reading several symbols takes one turn."""
    ws = Workspace(dict(TREE), base_commit="0" * 40)
    client = Scripted([
        [("view", {"target": "total", "also": ["single", "make_ledger", "no_such_symbol"]})],
    ])  # fmt: skip
    session = EngineerSession(ws, client, tmp_path / "s", EngineeringTask("Read pricing."))
    with pytest.raises(AssertionError, match="no more turns"):
        session.run()
    shown = json.dumps(client.prompts[1])
    for name in ("def total", "def single", "def make_ledger", "no_such_symbol"):
        assert name in shown, name
    [view] = [t for t in session.navigation_tools() if t.name == "view"]
    assert "also" in json.dumps(view.parameters if hasattr(view, "parameters") else vars(view))


def test_session_limits_follow_the_slot_context_of_the_server():
    """D149: limits sized for 32K slots grow in proportion on a larger slot, never shrink."""
    from types import SimpleNamespace

    from pipeline_agents.engineering.adapter import MANAGER_LIMITS
    from pipeline_agents.engineering.toolloop import PoolClient, fit_limits
    from pipeline_agents.pool_host import slot_context

    record = {"topology": [{"name": "manager", "ctx_per_slot": 49152},
                           {"name": "ornith", "ctx_per_slot": 32768}]}
    assert slot_context(record, "manager") == 49152 and slot_context(record, "x") is None
    big = PoolClient("http://127.0.0.1:18101", "k", ctx_per_slot=49152)
    fitted = fit_limits(MANAGER_LIMITS, big)
    assert fitted.context_tokens == 33_000 and fitted.observation_chars == 10_500
    assert fitted.context_tokens + fitted.max_tokens < 49152
    for client in (PoolClient("http://127.0.0.1:18102", "k", ctx_per_slot=32768),
                   SimpleNamespace(), PoolClient("http://127.0.0.1:18102", "k")):
        assert fit_limits(MANAGER_LIMITS, client) is MANAGER_LIMITS


def test_the_orientation_grows_with_the_slot():
    """D149: a larger slot shows a larger in-scope file whole; a 32K slot is unchanged."""
    from pipeline_agents.engineering.session import (
        ORIENTATION_CHARS,
        ORIENTATION_FILE_CHARS,
        orientation,
        orientation_limits,
    )
    from pipeline_agents.engineering.toolloop import PoolClient

    assert orientation_limits(None) == (ORIENTATION_CHARS, ORIENTATION_FILE_CHARS)
    big = PoolClient("http://127.0.0.1:18101", "k", ctx_per_slot=49152)
    assert orientation_limits(big) == (30_000, 18_000)
    body = "def f():\n    return 1\n\n\n" * 600  # about 14,000 characters
    ws = Workspace({"pkg/__init__.py": "", "pkg/t.py": body}, base_commit="0" * 40)
    assert "(complete)" in orientation(ws, ("pkg/t.py",), *orientation_limits(big))
    assert "(outline" in orientation(ws, ("pkg/t.py",), *orientation_limits(None))


def test_search_and_view_reach_the_sessions_acceptance_tests(tmp_path):
    """Names that only the acceptance tests contain are found; the tests can be viewed; a
    long acceptance file says where the rest is."""
    acceptance = ("class FailNextWrite:\n    pass\n\n\ndef test_commit_failure_restores():\n"
                  "    assert FailNextWrite\n" + "\n# filler\n" * 2000)
    ws = Workspace(dict(TREE), base_commit="0" * 40)
    client = Scripted([
        [("search", {"query": "FailNextWrite"})],
        [("view", {"target": "checks/test_acceptance.py", "start": 1, "end": 6})],
        [("search", {"query": "total"})],
    ])  # fmt: skip
    task = EngineeringTask("Fix the commit.", acceptance=acceptance)
    session = EngineerSession(ws, client, tmp_path / "s", task)
    with pytest.raises(AssertionError, match="no more turns"):
        session.run()
    first = json.dumps(client.prompts[0])
    assert "more characters: view checks/test_acceptance.py" in first
    replies = [m["content"] for m in client.prompts[-1] if m.get("role") == "tool"]
    assert "checks/test_acceptance.py:1: class FailNextWrite:" in replies[0]
    assert "lines 1-6 of" in replies[1] and "def test_commit_failure_restores" in replies[1]
    assert "Definitions:" in replies[2] and "acceptance tests" not in replies[2]


def test_navigation_turns_get_the_smaller_reasoning_budget_when_enabled(tmp_path):
    """D158: after a turn that only navigated, the next call carries navigation_reasoning;
    after any other tool (or a failed navigation) the client's full budget is restored."""
    from pipeline_agents.engineering.toolloop import Limits, Tool, ToolLoop, ToolResult

    class Budgeted(Scripted):
        def __init__(self, turns):
            super().__init__(turns)
            self.options, self.sent = {"reasoning_budget_tokens": 2048}, []

        def chat(self, messages, tools, max_tokens, timeout):
            self.sent.append(self.options["reasoning_budget_tokens"])
            return super().chat(messages, tools, max_tokens, timeout)

    def tool(name, error=False):
        return Tool(name, name, {"type": "object", "properties": {}},
                    lambda args: ToolResult(f"{name} done", error=error))

    tools = [tool("view"), tool("search"), tool("edit"), tool("broken"),
             Tool("done", "finish", {"type": "object", "properties": {}},
                  lambda args: ToolResult("ok", finish={"ok": True}))]
    turns = [[("view", {})], [("search", {})], [("edit", {})], [("view", {}), ("edit", {})],
             [("view", {})], [("done", {})]]
    client = Budgeted(turns)
    loop = ToolLoop(client, tools, "system", "task", tmp_path / "a",
                    Limits(max_steps=10, final_tool="done", navigation_reasoning=768))
    assert loop.run().status == "finished"
    assert client.sent == [2048, 768, 768, 2048, 2048, 768]
    budgets = [e.get("reasoning_budget") for e in loop.events if e["type"] == "assistant"]
    assert budgets == client.sent
    off = Budgeted([[("view", {})], [("done", {})]])
    ToolLoop(off, tools, "system", "task", tmp_path / "b",
             Limits(max_steps=5, final_tool="done")).run()
    assert off.sent == [2048, 2048]


def test_the_online_navigation_ab_splits_sessions_stably():
    from pipeline_agents.engineering.adapter import navigation_arm

    names = [f"implement-abcd1234-{i:016x}" for i in range(200)]
    arms = [navigation_arm(n, 768) for n in names]
    assert set(arms) == {0, 768} and 70 < arms.count(768) < 130
    assert [navigation_arm(n, 768) for n in names] == arms  # a resumed session keeps its arm
    assert {navigation_arm(n, None) for n in names} == {0}


def test_run_tests_accepts_the_acceptance_file_by_the_name_results_give_it(tmp_path):
    """Live 2026-11-17: a result named checks/test_acceptance.py::test_x; the 27B asked to
    run that file and was refused. It now runs the acceptance tests alone."""
    from pipeline_agents.engineering.edits import EditError

    ws = Workspace(dict(TREE), base_commit="0" * 40)
    session = EngineerSession(ws, Scripted([]), tmp_path / "s", EngineeringTask("x"))
    assert session._targets("checks/test_acceptance.py::test_x") == []
    assert session._targets("checks") == []
    assert session._targets("all") is None
    with pytest.raises(EditError, match="checks/test_acceptance.py"):
        session._targets("tests/nope.py")


def test_long_arguments_of_elided_calls_are_shortened_only_when_enabled(tmp_path):
    """D198 (live 2026-11-19, window 5: whole files resent as try_code arguments filled the
    context). Off by default; on, an elided call keeps valid JSON with its long values cut."""
    from pipeline_agents.engineering.toolloop import _short_arguments

    turns = [[("bump", {"n": i, "note": "y" * 3000})] for i in range(6)] + [[("done", {})]]
    for flag, expect in ((False, "finished"), (True, "finished")):
        client = Scripted(turns)
        limits = Limits(context_tokens=2500, keep_recent=2, elide_arguments=flag)
        outcome = ToolLoop(client, counter_tools([]), "s", "t", tmp_path / f"s{flag}",
                           limits).run()  # fmt: skip
        assert outcome.status == expect
        args = [c["function"]["arguments"] for m in client.prompts[-1]
                for c in m.get("tool_calls", ())]  # fmt: skip
        if flag:
            assert "elided from the context: 3000 chars" in args[0]
            assert json.loads(args[0])["n"] == 0 and "elided" not in args[-1]
        else:
            assert all("elided" not in a for a in args)
    assert json.loads(_short_arguments("not json"))["_elided"].startswith("arguments")
    events = (tmp_path / "sTrue/events.jsonl").read_text()
    assert events.count("y" * 3000) == 6  # the record keeps the full arguments


@pytest.mark.docker
def test_a_failing_subtest_fails_its_test_under_pytest(tmp_path):
    """D235 (found 11-21 in numkit's main: tests/test_effective_n.py, 8 failing subtests, was
    integrated 11-19): pytest 9 reports a failed subtest and then the test's own call as passed;
    the runner kept the last report, so the gate and verification saw "pass"."""
    image = _engineering_image()
    if image is None:
        pytest.skip("the engineering sandbox image is not built on this host")
    files = dict(DEFECT)
    files["tests/test_sub.py"] = (
        "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_sub(self):\n"
        "        for i in (1, 2):\n            with self.subTest(i=i):\n"
        "                self.assertEqual(i, 1)\n\n    def test_all_subtests_pass(self):\n"
        "        for i in (1, 2):\n            with self.subTest(i=i):\n"
        "                self.assertTrue(i)\n")  # fmt: skip
    repo = create_repository(tmp_path / "project", files)
    head = git(repo, "rev-parse", "refs/heads/main")
    tests = TestService(repo, Profile(style="pytest", image=image, timeout=120),
                        tmp_path / "tests")  # fmt: skip
    out = tests.evaluate(head, None, None, {})
    assert out.report.outcomes["tests/test_sub.py::T::test_sub"] == "fail"
    assert out.report.outcomes["tests/test_sub.py::T::test_all_subtests_pass"] == "pass"


@pytest.mark.docker
def test_skipping_a_passing_test_does_not_pass_the_gate(tmp_path):
    """D238: a change that adds a skip mark to a test that passed on the base is a regression
    in the real sandbox run (the gate saw pass -> skip as no change)."""
    image = _engineering_image()
    if image is None:
        pytest.skip("the engineering sandbox image is not built on this host")
    files = dict(DEFECT)
    files["tests/test_plain.py"] = ("from shop.pricing import RATE\n\n\ndef test_rate():\n"
                                    "    assert RATE == 0.2\n")  # fmt: skip
    repo = create_repository(tmp_path / "project", files)
    head = git(repo, "rev-parse", "refs/heads/main")
    tests = TestService(repo, Profile(style="pytest", image=image, timeout=120),
                        tmp_path / "tests")  # fmt: skip
    skipped = ("import pytest\n\nfrom shop.pricing import RATE\n\n\n@pytest.mark.skip(reason='x')\n"
               "def test_rate():\n    assert RATE == 0.2\n")  # fmt: skip
    out = tests.evaluate(head, {"tests/test_plain.py": skipped}, ["tests/test_plain.py"], {})
    assert out.report.outcomes["tests/test_plain.py::test_rate"] == "skip"
    assert "tests/test_plain.py::test_rate" in out.regression.broken and not out.passed


def test_an_identical_view_shown_a_third_time_carries_a_note(tmp_path):
    """D228: unchanged lines re-read between other calls are counted and, from the third
    showing, the result asks the model to act; the view is still shown, nothing refused."""
    ws = Workspace(dict(TREE), base_commit="0" * 40)
    client = Scripted([
        [("view", {"target": "total"})],
        [("view", {"target": "single"})],
        [("view", {"target": "total"})],
        [("view", {"target": "total"})],
    ])  # fmt: skip
    session = EngineerSession(ws, client, tmp_path / "s", EngineeringTask("Read pricing."))
    with pytest.raises(AssertionError, match="no more turns"):
        session.run()
    second, third = json.dumps(client.prompts[3]), json.dumps(client.prompts[4])
    assert "def total" in third and "lines 3 times" in third and "Note:" not in second
    assert session.rereads == 2



def test_a_small_call_cut_at_the_same_place_twice_is_told_so(tmp_path):
    """D254 amendment (live 11-23, E3 planner round 1): an add_item cut at column 939 three
    times with the same nudge each time; the session ended silent with 4 of 6 items."""
    err = "parse error at line 1, column 939: syntax error while parsing object"

    class Cut:
        calls = 0

        def chat(self, messages, tools, max_tokens, timeout):
            self.calls += 1
            if self.calls <= 2:
                return {"content": "", "reasoning": "", "tool_calls": [], "usage": {},
                        "finish_reason": "malformed_tool_call", "error": err}
            return {"content": "", "reasoning": "", "usage": {}, "finish_reason": "tool_calls",
                    "tool_calls": [{"id": "c", "name": "done", "arguments": "{}"}]}

    tools = [Tool("done", "d", {"type": "object", "properties": {}},
                  lambda a: ToolResult("ok", finish={}))]
    ToolLoop(Cut(), tools, "s", "t", tmp_path / "s",
             Limits(max_steps=5, max_tokens=100, final_tool="done")).run()
    nudges = [json.loads(x)["text"] for x in (tmp_path / "s" / "events.jsonl").read_text()
              .splitlines() if '"nudge"' in x]
    assert "same place" not in nudges[0] and "in parts" not in nudges[0]
    assert "same place" in nudges[1] and "Write the arguments differently" in nudges[1]


def test_a_call_with_invalid_arguments_does_not_poison_the_history(tmp_path):
    """D259 (live 11-23: E3b planner, and the chainlog-diagnose-v4 evaluation author): an
    add_item whose arguments were cut off was answered "not valid JSON", but the assistant
    message kept the broken arguments; llama.cpp parses every tool call in the history, so each
    following request failed in milliseconds ("Failed to parse tool call arguments", three times,
    4 ms apart) and the session ended silent without the model answering again."""

    class Server:
        calls = 0

        def chat(self, messages, tools, max_tokens, timeout):
            self.calls += 1
            for m in messages:  # what the llama.cpp chat template does with the history
                for c in m.get("tool_calls") or ():
                    try:
                        json.loads(c["function"]["arguments"])
                    except ValueError:
                        return {"content": "", "reasoning": "", "tool_calls": [], "usage": {},
                                "finish_reason": "malformed_tool_call",
                                "error": "Failed to parse tool call arguments as JSON"}
            if self.calls == 1:
                return {"content": "", "reasoning": "", "usage": {}, "finish_reason": "length",
                        "tool_calls": [{"id": "c1", "name": "done",
                                        "arguments": '{"note": "cut off'}]}
            return {"content": "", "reasoning": "", "usage": {}, "finish_reason": "tool_calls",
                    "tool_calls": [{"id": "c2", "name": "done", "arguments": "{}"}]}

    tools = [Tool("done", "d", {"type": "object", "properties": {"note": {"type": "string"}}},
                  lambda a: ToolResult("ok", finish={}))]
    server = Server()
    outcome = ToolLoop(server, tools, "s", "t", tmp_path / "s",
                       Limits(max_steps=5, max_tokens=100, final_tool="done")).run()
    assert outcome.status == "finished" and server.calls == 2
    events = (tmp_path / "s" / "events.jsonl").read_text()
    assert '{\\"note\\": \\"cut off' in events  # the raw call stays in the record
