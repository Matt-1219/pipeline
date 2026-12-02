"""Edit protocol and session workspace (ADR-044)."""

import ast

import pytest
from test_engineering_graph import TREE, M, P, R

from pipeline_agents.engineering import edits
from pipeline_agents.engineering.edits import EditError
from pipeline_agents.engineering.workspace import Layout, Workspace, load_tree
from pipeline_agents.repository import create_repository, git

TEXT = (
    "class A:\n"
    "    def one(self):\n"
    "        x = 1\n"
    "        return x\n"
    "\n"
    "    def two(self):\n"
    "        x = 1\n"
    "        return x + 1\n"
)


REPEAT_TEXT = "a = 1\nb = 2\na = 1\nc = 3\na = 1\n"


def test_occurrence_selects_the_nth_exact_match():
    applied = edits.replace_block(REPEAT_TEXT, "a = 1", "a = 9", occurrence=2)
    assert applied.text == "a = 1\nb = 2\na = 9\nc = 3\na = 1\n"
    assert applied.first_line == 3 and applied.how == "exact"


def test_occurrence_too_large_is_refused_with_the_count():
    with pytest.raises(EditError) as exc:
        edits.replace_block(REPEAT_TEXT, "a = 1", "a = 9", occurrence=99)
    assert "3 times" in str(exc.value)


def test_occurrence_must_be_a_positive_int():
    for bad in (0, -1, 1.0, "2", True, False):
        with pytest.raises(EditError):
            edits.replace_block(REPEAT_TEXT, "a = 1", "a = 9", occurrence=bad)


def test_exact_unique_block_is_replaced_and_located():
    applied = edits.replace_block(TEXT, "        return x + 1\n", "        return x + 2\n")
    assert applied.how == "exact" and applied.first_line == 8
    assert applied.text == TEXT.replace("x + 1", "x + 2")


def test_ambiguous_block_is_refused_with_the_matching_lines():
    with pytest.raises(EditError) as exc:
        edits.replace_block(TEXT, "        x = 1\n", "        x = 2\n")
    assert "2 times" in str(exc.value) and "lines 3, 7" in str(exc.value)
    # more context makes it unique
    applied = edits.replace_block(TEXT, "    def two(self):\n        x = 1\n",
                                  "    def two(self):\n        x = 5\n")
    assert applied.text.count("x = 5") == 1 and "def one(self):\n        x = 1" in applied.text


def test_uniformly_shifted_indentation_matches_and_the_replacement_is_shifted():
    # the model dropped the method body's indentation in both blocks
    applied = edits.replace_block(TEXT, "def two(self):\n    x = 1\n    return x + 1",
                                  "def two(self):\n    y = 7\n    return y")
    assert applied.how == "indentation"
    assert "    def two(self):\n        y = 7\n        return y\n" in applied.text
    ast.parse(applied.text)
    # trailing whitespace differences alone also match
    applied = edits.replace_block(TEXT, "        return x + 1   \n", "        return 0\n")
    assert applied.how == "trailing-whitespace" and applied.text.endswith("return 0\n")


def test_a_block_that_is_not_in_the_file_is_never_applied_by_similarity():
    with pytest.raises(EditError) as exc:
        edits.replace_block(TEXT, "        return x + 10\n", "        return 0\n")
    message = str(exc.value)
    assert "not found" in message and "closest region" in message
    assert "8|         return x + 1" in message  # the real line, numbered, for the retry
    for bad in ("", "   \n"):
        with pytest.raises(EditError):
            edits.replace_block(TEXT, bad, "x")
    with pytest.raises(EditError):
        edits.replace_block(TEXT, "x = 1", "x = 1")


def test_span_replacement_reindents_a_method_written_at_column_zero():
    applied = edits.replace_span(TEXT, 6, 8, "def two(self):\n    return 42\n", reindent_to="    ")
    assert applied.text == TEXT[: TEXT.index("    def two")] + (
        "    def two(self):\n        return 42\n")
    with pytest.raises(EditError):
        edits.replace_span(TEXT, 8, 20, "x")


def test_unified_diff_and_stat_cover_created_and_changed_files():
    before = {"a.py": "x = 1\n", "b.py": "y = 1\n"}
    after = {"a.py": "x = 2\n", "b.py": "y = 1\n", "c.py": "z = 3\n"}
    diff = edits.unified_diff(before, after)
    assert "--- a/a.py" in diff and "+x = 2" in diff and "+++ b/c.py" in diff
    assert "b.py" not in diff
    assert edits.diff_stat(before, after) == {"a.py": (1, 1), "c.py": (1, 0)}


def workspace(**kwargs):
    return Workspace(dict(TREE), base_commit="base", **kwargs)


def test_an_edit_reports_the_callers_it_broke_in_other_modules():
    ws = workspace()
    result = ws.edit(P, "def total(items, discount=0.0):",
                     "def total(items, currency, discount=0.0):")
    problems = "\n".join(result["problems_introduced_by_your_changes"])
    assert "src/shop/report.py" in problems and "'currency'" in problems
    assert "tests/test_pricing.py" in problems
    assert result["matched"] == "exact" and "currency" in result["now"]
    # fixing the callers clears the findings; the diff holds exactly the session's changes
    ws.edit(P, "return total([Item(name, price)])", "return total([Item(name, price)], 'EUR')")
    ws.edit(R, "pricing.total(items, discount=0.1)", "pricing.total(items, 'EUR', discount=0.1)")
    result = ws.edit("tests/test_pricing.py", "total(self.items)", "total(self.items, 'EUR')")
    assert "problems_introduced_by_your_changes" not in result
    assert set(ws.changed()) == {P, R, "tests/test_pricing.py"}
    assert ws.diff().count("+++ b/") == 3
    assert ws.delta().signature_changed == (f"{P}::total",)


def test_an_edit_that_breaks_parsing_is_refused_and_leaves_the_file_unchanged():
    ws = workspace()
    with pytest.raises(EditError) as exc:
        ws.edit(P, "def total(items, discount=0.0):", "def total(items, discount=0.0:")
    assert "invalid Python" in str(exc.value) and "would have produced" in str(exc.value)
    assert ws.changed() == {} and ws.history == []


def test_scope_and_protected_paths_are_enforced_before_anything_changes():
    ws = workspace(scope=("src/shop/pricing.py", "tests/"), protected=("tests/test_report.py",))
    with pytest.raises(EditError) as exc:
        ws.edit(M, "class Ledger:", "class Ledger(object):")
    assert "outside this task's scope" in str(exc.value) and "src/shop/pricing.py" in str(exc.value)
    with pytest.raises(EditError) as exc:
        ws.edit("tests/test_report.py", "summary([])", "summary([1])")
    assert "protected" in str(exc.value)
    for bad in ("../x.py", "/etc/x.py", ".git/config"):
        with pytest.raises(EditError):
            ws.create(bad, "x = 1\n")
    ws.create("tests/test_new.py", "import unittest\n")
    assert "tests/test_new.py" in ws.changed()


def test_replace_symbol_and_insert_keep_class_indentation():
    ws = workspace()
    ws.replace_symbol("Ledger.subtotal",
                      "def subtotal(self):\n    total = 0.0\n    for i in self.items:\n"
                      "        total += i.price * i.qty\n    return total\n")
    text = ws.read(M)
    assert "    def subtotal(self):\n        total = 0.0\n        for i in self.items:\n" in text
    ws.insert(M, "def count(self):\n    return len(self.items)\n", after="Ledger.subtotal")
    text = ws.read(M)
    ast.parse(text)
    assert "        return total\n\n    def count(self):\n        return len(self.items)\n" in text
    assert ws.graph.find("Ledger.count")[0].kind == "method"
    # a decorated method is replaced together with its decorator
    ws.replace_symbol("Ledger.rounded", "@staticmethod\ndef rounded(value, places=2):\n"
                                        "    return round(float(value), places)\n")
    assert ws.read(M).count("@staticmethod") == 1
    ws.insert(P, "def nothing():\n    return None\n")
    assert ws.read(P).endswith("\n\n\ndef nothing():\n    return None\n")
    with pytest.raises(EditError) as exc:
        ws.replace_symbol("add", "def add(self, item):\n    pass\n")
    assert "ambiguous" in str(exc.value) and "AuditedLedger.add" in str(exc.value)
    with pytest.raises(EditError) as exc:
        ws.replace_symbol("subtotl", "def subtotl(self):\n    pass\n")
    assert "No symbol" in str(exc.value)


def test_undo_and_checkpoint_restore_reproduce_the_session_state(tmp_path):
    ws = workspace()
    ws.edit(P, "RATE = 0.2", "RATE = 0.25")
    ws.edit(M, "qty: int = 1", "qty: int = 2")
    ws.save(tmp_path / "checkpoint.json")
    assert ws.undo() == {"reverted": M, "remaining_changes": [P]}
    assert set(ws.changed()) == {P}
    fresh = workspace()
    fresh.restore(Workspace.load_snapshot(tmp_path / "checkpoint.json"))
    assert fresh.changed() == {P: TREE[P].replace("RATE = 0.2", "RATE = 0.25"),
                               M: TREE[M].replace("qty: int = 1", "qty: int = 2")}
    other = Workspace(dict(TREE), base_commit="another-base")
    with pytest.raises(ValueError):
        other.restore(Workspace.load_snapshot(tmp_path / "checkpoint.json"))


def test_workspace_reads_a_commit_without_a_checkout(tmp_path):
    files = dict(TREE)
    files["evidence/old.py"] = "x = 1\n"
    files["README.md"] = "fixture\n"
    repo = create_repository(tmp_path / "project", files)
    head = git(repo, "rev-parse", "refs/heads/main")
    tree = load_tree(repo, head, Layout())
    assert "evidence/old.py" not in tree and tree[P] == TREE[P] and "README.md" in tree
    ws = Workspace.from_repo(repo, "refs/heads/main")
    assert ws.base_commit == head
    ws.edit(P, "RATE = 0.2", "RATE = 0.3")
    assert git(repo, "rev-parse", "refs/heads/main") == head  # the repository is untouched
    impact = ws.impact()
    assert f"{R}::Report.line" in impact.dependents


RENAME_TREE = {
    "pkg/__init__.py": "",
    "pkg/base.py": ("class Base:\n    def render(self):\n        return 'b'\n\n"
                    "    def show(self):\n        return self.render()\n"),
    "pkg/sub.py": ("from pkg.base import Base\n\n\nclass Sub(Base):\n"
                   "    def render(self):\n        return 's'\n"),
    "pkg/use.py": ("from pkg.base import Base\n\n\ndef go():\n    b = Base()\n"
                   "    return b.render() + Base().render()\n\n\n"
                   "def any_(x):\n    return x.render()\n\n\n"
                   "def label():\n    return 'render'\n"),
}


def test_rename_changes_resolved_references_and_overrides_as_one_edit():
    from pipeline_agents.engineering.workspace import Workspace

    ws = Workspace(dict(RENAME_TREE), base_commit="0" * 40)
    out = ws.rename("Base.render", "draw")
    assert out["occurrences_changed"] == {"pkg/base.py": 2, "pkg/sub.py": 1, "pkg/use.py": 2}
    assert "def draw(self)" in ws.files["pkg/sub.py"]  # the override follows
    assert "return b.draw() + Base().draw()" in ws.files["pkg/use.py"]
    assert "x.render()" in ws.files["pkg/use.py"]  # an untyped receiver is not guessed
    assert any("pkg/use.py:10" in u for u in out.get("unresolved_references_not_changed", []))
    assert out["string_mentions_not_changed"] == ["pkg/use.py:14"]
    assert ws.undo()["remaining_changes"] == []
    with pytest.raises(EditError, match="already defined"):
        ws.rename("Base.render", "show")
    scoped = Workspace(dict(RENAME_TREE), base_commit="0" * 40, scope=("pkg/base.py",))
    with pytest.raises(EditError, match="outside this task's scope: pkg/sub.py, pkg/use.py"):
        scoped.rename("Base.render", "draw")
    assert scoped.changed() == {}


MOVE_TREE = {
    "pkg/__init__.py": "from .a import pure\n",
    "pkg/util.py": "def helper(x):\n    return x + 1\n",
    "pkg/a.py": ("import os\nfrom pkg.util import helper\n\nLIMIT = 3\n\n\n"
                 "def keep():\n    return coupled(1)\n\n\n"
                 "def coupled(x):\n    return helper(x) + LIMIT + len(os.sep)\n\n\n"
                 "def pure(x):\n    '''Doubles helper.'''\n    return helper(x) * 2\n"),
    "pkg/b.py": "from pkg.a import keep, pure\n\n\ndef run():\n    return keep() + pure(2)\n",
    "pkg/c.py": "from . import a\n\n\ndef via_attr():\n    return a.pure(1)\n",
}


def _run_tree(files, expr, tmp_path):
    import subprocess
    import sys

    for path, text in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    return subprocess.run([sys.executable, "-c", f"import pkg.b, pkg.c; print({expr})"],
                          cwd=tmp_path, capture_output=True, text=True)  # fmt: skip


def test_move_symbol_rewrites_importers_and_keeps_attribute_users_working(tmp_path):
    from pipeline_agents.engineering.workspace import Workspace

    ws = Workspace(dict(MOVE_TREE), base_commit="0" * 40)
    out = ws.move("pure", "pkg/numbers.py")
    assert out["imports_added_to_destination"] == ["from pkg.util import helper"]
    assert "from pkg.numbers import pure" in ws.files["pkg/b.py"]
    assert "from pkg.a import keep" in ws.files["pkg/b.py"]
    assert "pkg/__init__.py" in out["importers_rewritten"]  # the relative import too
    assert out["reexport_left_in_source"] and "pkg/c.py" in out[
        "attribute_users_kept_working_by_the_reexport"]  # a.pure through the module
    assert "def pure" not in ws.files["pkg/a.py"] and "problems_introduced_by_your_changes" \
        not in out
    before = _run_tree(MOVE_TREE, "pkg.b.run(), pkg.c.via_attr()", tmp_path / "before")
    after = _run_tree(ws.files, "pkg.b.run(), pkg.c.via_attr()", tmp_path / "after")
    assert before.stdout.strip() == after.stdout.strip() == "12 4", after.stderr
    ws.undo()
    assert ws.changed() == {} and "pkg/numbers.py" not in ws.files


def test_move_symbol_refuses_a_cycle_and_out_of_scope_importers():
    from pipeline_agents.engineering.workspace import Workspace

    ws = Workspace(dict(MOVE_TREE), base_commit="0" * 40)
    with pytest.raises(EditError, match="a cycle"):
        ws.move("coupled", "pkg/numbers.py")  # uses LIMIT and is still used by keep()
    scoped = Workspace(dict(MOVE_TREE), base_commit="0" * 40,
                       scope=("pkg/a.py", "pkg/numbers.py"))  # fmt: skip
    with pytest.raises(EditError, match="outside this task's scope"):
        scoped.move("pure", "pkg/numbers.py")
    assert scoped.changed() == {}
