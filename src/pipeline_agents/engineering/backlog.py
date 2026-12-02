"""Operator-authored engineering objectives with platform-owned acceptance tests (ADR-044).

Generated repair tasks (``taskgen``) take their oracle from the target repository's own
tests. Feature work needs a written one. An objective here is a goal broken into dependent
items; each item states the required behaviour and carries acceptance tests in two parts:
a visible example the engineer can run, and a holdout below ``HIDDEN_MARKER`` that only the
gate runs. The tests were validated outside the hierarchy before use: they fail on the base
tree and pass on a reference implementation that is not in the repository
(``docs/SESSION_2026-11-12.md`` records the validation).

Items of one objective may only be changed by adding new items; an item's specification is
immutable once adopted (the objective store refuses a different specification for a key).
"""

from ..context_pack import HIDDEN_MARKER

ENG = "src/pipeline_agents/engineering/"

_EDITS_VISIBLE = '''import pytest

from pipeline_agents.engineering import edits
from pipeline_agents.engineering.edits import EditError

TEXT = "a = 1\\nb = 2\\na = 1\\nc = 3\\na = 1\\n"


def test_occurrence_selects_one_match():
    applied = edits.replace_block(TEXT, "a = 1", "a = 9", occurrence=2)
    assert applied.text == "a = 1\\nb = 2\\na = 9\\nc = 3\\na = 1\\n"
    assert applied.first_line == 3 and applied.how == "exact"
'''

_EDITS_HIDDEN = '''

def test_first_and_last_occurrence():
    first = edits.replace_block(TEXT, "a = 1", "z", occurrence=1)
    assert first.text == "z\\nb = 2\\na = 1\\nc = 3\\na = 1\\n" and first.first_line == 1
    last = edits.replace_block(TEXT, "a = 1", "z", occurrence=3)
    assert last.text == "a = 1\\nb = 2\\na = 1\\nc = 3\\nz\\n" and last.first_line == 5


def test_missing_occurrence_reports_the_count():
    with pytest.raises(EditError) as exc:
        edits.replace_block(TEXT, "a = 1", "z", occurrence=4)
    assert "3" in str(exc.value)


@pytest.mark.parametrize("bad", [0, -1, "2", 1.5, True])
def test_invalid_occurrence_is_refused(bad):
    with pytest.raises(EditError):
        edits.replace_block(TEXT, "a = 1", "z", occurrence=bad)


def test_default_behaviour_is_unchanged():
    with pytest.raises(EditError) as exc:
        edits.replace_block(TEXT, "a = 1", "z")
    assert "3 times" in str(exc.value)
    unique = edits.replace_block(TEXT, "b = 2", "b = 5")
    assert unique.text.count("b = 5") == 1 and unique.how == "exact"
    assert edits.replace_block(TEXT, "b = 2", "b = 5", occurrence=1).text == unique.text


def test_multiline_block_occurrence():
    text = "if x:\\n    y = 1\\nif x:\\n    y = 1\\n"
    applied = edits.replace_block(text, "if x:\\n    y = 1\\n", "if x:\\n    y = 2\\n",
                                  occurrence=2)
    assert applied.text == "if x:\\n    y = 1\\nif x:\\n    y = 2\\n"
    assert applied.first_line == 3
'''

_WS_VISIBLE = '''import pytest

from pipeline_agents.engineering.edits import EditError
from pipeline_agents.engineering.workspace import Workspace

PATH = "pkg/mod.py"
FILES = {PATH: ("def f():\\n    x = 1\\n    return x\\n\\n\\n"
                "def g():\\n    x = 1\\n    return x + 1\\n")}


def workspace(**kwargs):
    return Workspace(dict(FILES), base_commit="base", **kwargs)


def test_workspace_edit_passes_occurrence():
    ws = workspace()
    result = ws.edit(PATH, "    x = 1\\n", "    x = 2\\n", occurrence=2)
    assert ws.read(PATH) == ("def f():\\n    x = 1\\n    return x\\n\\n\\n"
                             "def g():\\n    x = 2\\n    return x + 1\\n")
    assert result["first_line"] == 7
'''

_WS_HIDDEN = '''

def test_without_occurrence_an_ambiguous_block_is_still_refused():
    ws = workspace()
    with pytest.raises(EditError):
        ws.edit(PATH, "    x = 1\\n", "    x = 2\\n")
    assert ws.changed() == {}


def test_occurrence_out_of_range_changes_nothing():
    ws = workspace()
    with pytest.raises(EditError):
        ws.edit(PATH, "    x = 1\\n", "    x = 2\\n", occurrence=3)
    assert ws.changed() == {} and ws.history == []


def test_syntax_gate_still_applies_with_occurrence():
    ws = workspace()
    with pytest.raises(EditError) as exc:
        ws.edit(PATH, "    x = 1\\n", "    x = (\\n", occurrence=1)
    assert "invalid Python" in str(exc.value) and ws.changed() == {}


def test_scope_is_checked_before_the_edit():
    ws = workspace(scope=("other/",))
    with pytest.raises(EditError) as exc:
        ws.edit(PATH, "    x = 1\\n", "    x = 2\\n", occurrence=1)
    assert "scope" in str(exc.value)


def test_three_argument_form_and_undo_still_work():
    ws = workspace()
    ws.edit(PATH, "return x + 1", "return x + 2")
    assert "return x + 2" in ws.read(PATH)
    ws.undo()
    assert ws.changed() == {}
'''

_SESSION_VISIBLE = '''import pytest

from pipeline_agents.engineering import edits
from pipeline_agents.engineering.session import EngineeringTask, EngineerSession
from pipeline_agents.engineering.workspace import Workspace

PATH = "pkg/mod.py"
FILES = {PATH: ("def f():\\n    x = 1\\n    return x\\n\\n\\n"
                "def g():\\n    x = 1\\n    return x + 1\\n")}


def edit_tool(tmp_path):
    ws = Workspace(dict(FILES), base_commit="base")
    session = EngineerSession(ws, None, tmp_path / "session", EngineeringTask("change g"))
    return ws, next(t for t in session.tools() if t.name == "edit")


def test_edit_tool_declares_and_passes_occurrence(tmp_path):
    ws, edit = edit_tool(tmp_path)
    assert edit.parameters["properties"]["occurrence"]["type"] == "integer"
    assert "occurrence" not in edit.parameters["required"]
    result = edit.handler({"path": PATH, "old": "    x = 1\\n", "new": "    x = 2\\n",
                           "occurrence": 2})
    assert not result.error
    assert ws.read(PATH).count("x = 2") == 1 and "def f():\\n    x = 1" in ws.read(PATH)
'''

_SESSION_HIDDEN = '''

def test_an_ambiguous_edit_is_an_error_that_names_the_way_out(tmp_path):
    ws, edit = edit_tool(tmp_path)
    result = edit.handler({"path": PATH, "old": "    x = 1\\n", "new": "    x = 2\\n"})
    assert result.error and "occurrence" in result.text and ws.changed() == {}


def test_the_ambiguity_message_mentions_occurrence():
    with pytest.raises(edits.EditError) as exc:
        edits.replace_block("a\\na\\n", "a", "b")
    assert "occurrence" in str(exc.value) and "2 times" in str(exc.value)


def test_a_bad_occurrence_is_reported_to_the_model_not_raised(tmp_path):
    ws, edit = edit_tool(tmp_path)
    result = edit.handler({"path": PATH, "old": "    x = 1\\n", "new": "    x = 2\\n",
                           "occurrence": 5})
    assert result.error and ws.changed() == {}


def test_the_tool_description_tells_the_model_about_occurrence(tmp_path):
    _ws, edit = edit_tool(tmp_path)
    assert "occurrence" in edit.description
    unique = edit.handler({"path": PATH, "old": "return x + 1", "new": "return x + 3"})
    assert not unique.error
'''


def _checks(visible, hidden):
    return visible + "\n\n" + HIDDEN_MARKER + "\n" + hidden


OBJECTIVES = {
    "edit-occurrence": {
        "title": "Let an edit name which occurrence of a repeated block it replaces",
        "description": (
            "Models editing real files often want to change one of several identical lines. "
            "Today the edit protocol refuses an ambiguous block and the model must enlarge "
            "its search text. Add an explicit `occurrence` option, from the matching "
            "function up to the engineer's edit tool."),
        "decisions": [
            ("occurrence is 1-based and counts exact matches only",
             "the whitespace-tolerant matchers stay unique-match-only: selecting among "
             "approximate matches would be guessing"),
            ("without occurrence, an ambiguous block is still refused",
             "silent first-match replacement is the failure the protocol exists to prevent"),
        ],
        "items": [
            {"key": "occurrence-edits", "kind": "feature", "tier": "worker",
             "title": "replace_block accepts occurrence",
             "scope": [ENG + "edits.py", "tests/test_engineering_edits.py"],
             "objective": (
                 "In src/pipeline_agents/engineering/edits.py, `replace_block(text, search, "
                 "replace)` refuses a search text that occurs more than once. Add an "
                 "optional fourth parameter `occurrence` (default None).\n"
                 "- When `occurrence` is an int n >= 1 and the exact search text occurs at "
                 "least n times, replace only the n-th occurrence (1-based, left to right) "
                 "and return an `Applied` whose `how` is \"exact\" and whose `first_line` "
                 "is the 1-based line where that occurrence starts.\n"
                 "- If the exact text occurs fewer than n times, raise `EditError` with a "
                 "message that contains the number of occurrences found.\n"
                 "- If `occurrence` is not None and is not an int >= 1 (bool is not "
                 "accepted), raise `EditError`.\n"
                 "- With `occurrence=None` the behaviour is unchanged: an ambiguous block is "
                 "still refused with the existing message.\n"
                 "Add a test for the new behaviour to tests/test_engineering_edits.py."),
             "checks": _checks(_EDITS_VISIBLE, _EDITS_HIDDEN),
             "record": {"targets": ["tests/test_engineering_edits.py"]}},
            {"key": "occurrence-workspace", "kind": "feature", "tier": "worker",
             "deps": ["occurrence-edits"],
             "title": "Workspace.edit passes occurrence",
             "scope": [ENG + "workspace.py", "tests/test_engineering_edits.py"],
             "objective": (
                 "`edits.replace_block` now accepts an optional `occurrence` argument. In "
                 "src/pipeline_agents/engineering/workspace.py, give `Workspace.edit(path, "
                 "search, replace)` an optional `occurrence=None` parameter and pass it to "
                 "`edits.replace_block`. Scope checks, the syntax gate, undo and the result "
                 "format must be unchanged; the three-argument form must keep working."),
             "checks": _checks(_WS_VISIBLE, _WS_HIDDEN),
             "record": {"targets": ["tests/test_engineering_edits.py"]}},
            {"key": "occurrence-tool", "kind": "feature", "tier": "worker",
             "deps": ["occurrence-workspace"],
             "title": "The engineer's edit tool offers occurrence",
             "scope": [ENG + "session.py", ENG + "edits.py",
                       "tests/test_engineering_session.py"],
             "objective": (
                 "`Workspace.edit` now accepts `occurrence`. Expose it to the model:\n"
                 "- In src/pipeline_agents/engineering/session.py, the engineer's `edit` tool "
                 "(built in `EngineerSession.tools`) gets an optional integer parameter "
                 "`occurrence` in its JSON schema (not required), mentions it in the tool "
                 "description, and passes it to `Workspace.edit`.\n"
                 "- In src/pipeline_agents/engineering/edits.py, the `EditError` message "
                 "`replace_block` raises for a block that occurs several times must also "
                 "tell the reader that passing `occurrence` selects one of them (keep the "
                 "existing \"occurs N times\" wording).\n"
                 "An invalid or out-of-range occurrence must reach the model as an error "
                 "result of the tool, never as an exception."),
             "checks": _checks(_SESSION_VISIBLE, _SESSION_HIDDEN),
             "record": {"targets": ["tests/test_engineering_session.py",
                                    "tests/test_engineering_edits.py"]}},
        ],
    },
}


def adopt(objectives, key):
    """Record a backlog objective in a run's objective store (idempotent). Returns the
    overlaps reported for its items."""
    definition = OBJECTIVES[key]
    objectives.create(key, definition["title"], definition["description"])
    overlaps = {}
    for item in definition["items"]:
        spec = {k: item[k] for k in ("objective", "scope", "checks", "record", "tier")
                if k in item}  # fmt: skip
        overlaps[item["key"]] = objectives.add_item(key, item["key"], item["title"],
                                                    item["kind"], spec,
                                                    item.get("deps", ()))  # fmt: skip
    recorded = {d["text"] for d in objectives.db.execute(
        "SELECT text FROM decisions WHERE objective=?", (key,))}
    for text, rationale in definition.get("decisions", ()):
        if text not in recorded:
            objectives.decide(key, text, rationale)
    return overlaps
