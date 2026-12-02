"""D218: Flash's source tools and the sealed verification scorer (no model)."""

import json

import pytest

from pipeline_agents.campaign import verify_flash as vf
from pipeline_agents.repository import create_repository, git
from pipeline_agents.strategy.desk import StrategicDesk
from pipeline_agents.strategy.store import StrategyStore


@pytest.fixture
def main(tmp_path):
    main = create_repository(tmp_path / "main", {"src/pipeline_agents/x.py": "A = 1\nB = 2\n"})
    root = main / "runs" / "eng-x"
    src = create_repository(tmp_path / "src", {"pkg/m.py": "def f():\n    return 1\n"})
    root.mkdir(parents=True)
    git(src, "clone", "-q", "--bare", str(src), str(root / "repo.git"))
    git(root / "repo.git", "branch", "-f", "main", "HEAD")
    return main, root


def test_flash_reads_numbered_source_and_searches_both_kinds_of_root(main, tmp_path):
    main, root = main
    desk = StrategicDesk(StrategyStore(tmp_path / "s.db"), main, [root], None, tmp_path / "w",
                         "operator", "w1")  # fmt: skip
    out = desk._read_source({"root": "eng-x", "path": "pkg/m.py"}).text
    assert "    1  def f():" in out and "lines 1-2 of 2" in out
    source = desk._read_source({"root": "pipeline", "path": "src/pipeline_agents/x.py"})
    assert "B = 2" in source.text
    assert desk._search_code({"root": "eng-x", "text": "return 1"}).text.startswith("pkg/m.py:2")
    assert desk._read_source({"root": "nope", "path": "x"}).error
    desk.kind = "verify"
    assert "answer_question" in {t.name for t in desk.tools()}
    desk.folder.mkdir(parents=True, exist_ok=True)
    assert desk._answer_question({"id": "q1", "answer": "f returns 1", "citations": []}).error
    desk._answer_question({"id": "q1", "answer": "f returns 1", "citations": ["eng-x:pkg/m.py:2"]})
    assert json.loads((desk.folder / "answers.json").read_text())["q1"]["citations"]


def test_the_scorer_checks_citations_against_git_and_the_sealed_facts(main, tmp_path,
                                                                      monkeypatch):
    main, root = main
    monkeypatch.setitem(vf.SETS, "t", [
        ("a", "eng-x", "What does f return?", {"paths": ["pkg/m.py"], "keywords": ["1"]}),
        ("b", "pipeline", "What is B?", {"paths": ["src/pipeline_agents/x.py"], "keywords": ["2"]}),
        ("c", "eng-x", "Unanswered?", {"paths": ["pkg/m.py"], "keywords": ["x"]})])
    vf.prepare(main, "t")
    window = tmp_path / "window"
    window.mkdir()
    (window / "answers.json").write_text(json.dumps({
        "a": {"answer": "f returns 1", "citations": ["eng-x:pkg/m.py:2"]},
        "b": {"answer": "B is 2", "citations": ["pipeline:src/pipeline_agents/x.py:99"]}}))
    out = vf.score(main, "t", window)
    q = out["questions"]
    assert q["a"]["correct"] and not q["b"]["citations_valid"] and not q["b"]["correct"]
    assert q["c"] == {"answered": False, "correct": False}
    assert out["summary"]["correct"] == 1
    (vf.folder(main, "t") / "expected.json").write_text("[]")
    with pytest.raises(ValueError, match="seal"):
        vf.score(main, "t", window)


def test_a_verification_window_refuses_once_to_finish_with_unrecorded_answers(main, tmp_path):
    """D245 (live 11-22, jobs 37 and 44): Flash wrote its answers into the finish summary and
    recorded none; finishing is refused once (the summary kept), then allowed."""
    main, root = main
    desk = StrategicDesk(StrategyStore(tmp_path / "s.db"), main, [root], None, tmp_path / "w",
                         "operator", "w1")  # fmt: skip
    desk.kind, desk.expected_answers = "verify", 2
    desk.folder.mkdir(parents=True, exist_ok=True)
    done = {"summary": "q1: f returns 1 (pkg/m.py:2); q2 not established from the sources",
            "next_step": "record the answers with answer_question"}
    first = desk._finish(done)
    assert first.error and "0 of 2" in first.text
    assert "q1: f returns 1" in json.loads((desk.folder / "finish-refused.json").read_text())[
        "summary"]
    desk._answer_question({"id": "q1", "answer": "f returns 1", "citations": ["eng-x:pkg/m.py:2"]})
    assert not desk._finish(done).error  # refused once only
    strategic = StrategicDesk(StrategyStore(tmp_path / "t.db"), main, [root], None,
                              tmp_path / "w2", "operator", "w2")  # fmt: skip
    assert not strategic._finish(done).error  # other windows are unchanged
