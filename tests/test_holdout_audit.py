"""D145 audit: hidden operator tests in model inputs (synthetic transcripts, no model)."""

import json

from pipeline_agents.context_pack import HIDDEN_MARKER
from pipeline_agents.engineering import holdout_audit
from pipeline_agents.engineering.objectives import Objectives

VISIBLE = "def test_seen():\n    assert compute(1) == 1\n"
HIDDEN = ("def test_hidden_edge():\n    assert compute(10**6) == 'a very particular answer'\n"
          "    assert compute(-1) == 'another quite distinctive value'\n")


def make_root(tmp_path, monkeypatch, sessions):
    root = tmp_path / "root"
    obj = Objectives(root / "objectives.db")
    obj.create("goal", "t")
    obj.set_acceptance("goal", VISIBLE + "\n" + HIDDEN_MARKER + "\n" + HIDDEN, "base")
    obj.close()
    for name, (task, events) in sessions.items():
        folder = root / "inference" / name
        folder.mkdir(parents=True)
        (folder / "task.md").write_text(task)
        (folder / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    monkeypatch.setattr(holdout_audit, "_repository_text", lambda root: "")
    return root


def test_signatures_are_hidden_names_and_distinctive_lines():
    s = holdout_audit.hidden_signatures(VISIBLE + HIDDEN_MARKER + HIDDEN)
    assert s["names"] == ["test_hidden_edge"]
    assert "assert compute(10**6) == 'a very particular answer'" in s["lines"]
    assert holdout_audit.hidden_signatures(VISIBLE) == {"names": [], "lines": []}


def test_a_hidden_line_given_to_a_model_is_a_leak(tmp_path, monkeypatch):
    root = make_root(tmp_path, monkeypatch, {
        "implement-1": ("task text", [{"type": "tool", "text_key":
                                       "assert compute(-1) == 'another quite distinctive value'"}]),
        "review-1": ("clean task", [{"type": "assistant", "content": "fine"}])})
    (leak,) = holdout_audit.audit(root)["goal"]["leaks"]
    assert leak["file"] == "inference/implement-1/events.jsonl"


def test_a_line_a_model_wrote_itself_is_authored_not_leaked(tmp_path, monkeypatch):
    line = "assert compute(10**6) == 'a very particular answer'"
    root = make_root(tmp_path, monkeypatch, {
        "plan-1": ("goal text", [{"t": 1, "type": "assistant",
                                  "tool_calls": [{"arguments": line}]}]),
        "implement-1": ("planned tests:\n" + line, [{"t": 5, "type": "start"}])})
    result = holdout_audit.audit(root)["goal"]
    assert result["leaks"] == [] and result["authored"] == [line]


def test_a_hidden_line_repeated_by_the_model_it_was_given_to_is_still_a_leak(tmp_path,
                                                                            monkeypatch):
    line = "assert compute(10**6) == 'a very particular answer'"
    root = make_root(tmp_path, monkeypatch, {
        "implement-1": ("task", [{"t": 1, "type": "start"},
                                 {"t": 2, "type": "tool", "text_key": line},
                                 {"t": 3, "type": "assistant", "content": line}])})
    (leak,) = holdout_audit.audit(root)["goal"]["leaks"]
    assert leak["lines"] == [line]


def test_hidden_test_names_match_as_whole_identifiers():
    from pipeline_agents.engineering.holdout_audit import _identifier_in

    assert _identifier_in("test_r9_sample_case", "def test_r9_sample_case():")
    assert not _identifier_in("test_r9_sample_case", "def test_r9_sample_case_m1():")
    assert _identifier_in("test_r9_sample_case", "call test_r9_sample_case.")
