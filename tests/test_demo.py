"""The scripted model server of ``pipeline demo`` (no Docker): roles, items, turns, HTTP."""

import json
import urllib.request
from pathlib import Path

from pipeline_agents import demo
from pipeline_agents.engineering.planner import PLAN_REVIEW_SYSTEM, PLANNER_SYSTEM
from pipeline_agents.engineering.session import ENGINEER_SYSTEM, REVIEWER_SYSTEM

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ITEMS = json.loads((EXAMPLES / "demo" / "word-tools-plan.json").read_text())["items"]


def director():
    return demo.Director(ITEMS, demo._solutions(EXAMPLES, ITEMS))


def ask(d, system, task, turns=0, tools=()):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    messages += [{"role": "assistant", "content": ""}] * turns
    body = {"messages": messages, "tools": [{"type": "function", "function": {"name": n}}
                                            for n in tools]}
    message = d.respond(body)["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    return (calls[0]["function"]["name"], json.loads(calls[0]["function"]["arguments"])) if (
        calls) else None


def test_the_plan_replayed_is_the_live_plan_with_two_independent_items():
    assert [i["key"] for i in ITEMS] == ["names", "words"]
    assert all(not i.get("depends_on") for i in ITEMS)


def test_the_planner_adds_each_item_then_submits_and_keeps_submitting():
    d = director()
    assert ask(d, PLANNER_SYSTEM, "plan the goal")[0] == "add_item"
    assert ask(d, PLANNER_SYSTEM, "plan the goal", 1)[1]["key"] == "words"
    assert ask(d, PLANNER_SYSTEM, "plan the goal", 2)[0] == "submit_plan"
    assert ask(d, PLANNER_SYSTEM, "plan the goal", 9)[0] == "submit_plan"  # after a nudge


def test_implementers_and_reviewers_are_scripted_per_item():
    d = director()
    name, args = ask(d, ENGINEER_SYSTEM, "TASK ... scope: slugkit/words.py, tests/test_words.py")
    assert name == "create_file" and args["path"] == "slugkit/words.py"
    assert "def truncate_words" in args["content"]
    assert not args["content"].startswith('"""Reference solution')
    assert ask(d, ENGINEER_SYSTEM, "slugkit/words.py", 2)[0] == "submit"
    assert ask(d, REVIEWER_SYSTEM, "change to slugkit/names.py")[0] == "run_tests"
    assert ask(d, REVIEWER_SYSTEM, "change to slugkit/names.py", 1) == (
        "submit_review", {"approved": True, "findings": []})
    assert ask(d, PLAN_REVIEW_SYSTEM, "the plan", 1)[0] == "submit_plan_review"


def test_when_only_some_tools_are_offered_the_scripted_final_call_is_made():
    d = director()
    assert ask(d, ENGINEER_SYSTEM, "slugkit/names.py", 0, tools=["submit"])[0] == "submit"


def test_an_unknown_role_gets_an_answer_without_a_tool_call():
    assert ask(director(), "You are someone else.", "anything") is None


def test_the_server_speaks_the_openai_chat_api():
    d = director()
    server = demo.serve(d)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        body = {"messages": [{"role": "system", "content": PLANNER_SYSTEM},
                             {"role": "user", "content": "plan"}]}
        req = urllib.request.Request(url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        assert data["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "add_item"
        assert d.calls == [{"role": "planner", "item": None, "turn": 0, "tool": "add_item"}]
    finally:
        server.shutdown()
