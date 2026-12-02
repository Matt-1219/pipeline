"""D172: research-informed proposals. Flash reads the library and the repositories through
tools; citations are verified against what the platform recorded as read."""

import json

import pytest
from test_engineering_session import Scripted

from pipeline_agents.engineering import goalgen, proposer

TEXT = {
    1: "The probabilistic Sharpe ratio corrects the estimated Sharpe ratio for the skewness "
       "and kurtosis of returns and for the length of the track record.",
    2: "We define the deflated Sharpe ratio as the probabilistic Sharpe ratio evaluated at the "
       "expected maximum Sharpe ratio across independent trials.",
    3: "Unrelated text about bond duration and convexity in fixed-income portfolios.",
}
PASSAGES = {pid: {"id": pid, "doc_id": "docA" if pid < 3 else "docB", "page": pid,
                  "ordinal": 0, "span_ids": json.dumps([pid * 10]), "text_sha": f"sha{pid}",
                  "has_equation": 0} for pid in TEXT}  # fmt: skip


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def __iter__(self):
        return iter(self.rows)


class FakeDB:
    def execute(self, sql, args=()):
        if sql.startswith("SELECT * FROM passages WHERE id=?"):
            return _Rows([PASSAGES[args[0]]] if args[0] in PASSAGES else [])
        doc, page = args[0], args[1]
        pages = [p["page"] for p in PASSAGES.values() if p["doc_id"] == doc]
        if "page < ?" in sql:
            rows = [{"id": p} for p in sorted(pages, reverse=True) if p < page][:1]
        else:
            rows = [{"id": p} for p in sorted(pages) if p > page][:1]
        return _Rows(rows)


class FakeIndex:
    def __init__(self, fail_semantic=False):
        self.db, self.fail_semantic, self.calls = FakeDB(), fail_semantic, []

    def _doc_meta(self, ids):
        return {d: {"path": f"/lib/{d}.pdf", "title": f"Title {d}", "category": "01_Trading"}
                for d in ids}

    def passage_text(self, pid):
        return TEXT[pid]

    def verify_citation(self, result):
        return result["text_sha"] == f"sha{result['passage_id']}"

    def search(self, query, server, k=10, mode="hybrid", per_doc=2, category=None,
               exclude_categories=()):  # fmt: skip
        self.calls.append((query, mode, exclude_categories))
        if mode != "lexical" and self.fail_semantic:
            raise OSError("embedder gone")
        hits = [pid for pid, text in TEXT.items()
                if any(w in text.lower() for w in query.lower().split())]
        return [{"passage_id": pid, "doc_id": PASSAGES[pid]["doc_id"], "path": "/lib/x.pdf",
                 "title": "Title", "category": "01_Trading", "page": pid,
                 "span_ids": [pid * 10], "has_equation": False, "text_sha": f"sha{pid}",
                 "excerpt": TEXT[pid]} for pid in hits][:k]  # fmt: skip


class FakeLibrary:
    def __init__(self):
        self.events = []

    def record_reading(self, session, spans, purpose):
        self.events.append((session, tuple(spans), purpose))


def _desk(**kw):
    return proposer.ResearchDesk(FakeIndex(**kw), server=object(), library=FakeLibrary(),
                                 session="s1")


def test_only_passages_read_in_the_session_can_be_cited_and_quotes_must_be_in_them():
    desk = _desk()
    quote = "corrects the estimated Sharpe ratio for the skewness"
    with pytest.raises(ValueError, match="was not read"):
        desk.cite(1, quote)
    result, text = desk.read(1)
    assert result["doc_id"] == "docA" and "probabilistic" in text
    assert desk.library.events == [("s1", (10,), "triage")]  # platform-recorded reading
    citation = desk.cite(1, "  Corrects the estimated\n Sharpe ratio for the SKEWNESS ")
    assert citation["doc_id"] == "docA" and citation["page"] == 1
    with pytest.raises(ValueError, match="not in passage"):
        desk.cite(1, "corrects the estimated Sharpe ratio for the momentum of returns")
    with pytest.raises(ValueError, match="shorter"):
        desk.cite(1, "Sharpe ratio")
    with pytest.raises(ValueError, match="not a number"):
        desk.cite("one", quote)


def test_a_failing_embedder_degrades_to_lexical_search_and_is_recorded():
    desk = _desk(fail_semantic=True)
    results = desk.search("sharpe")
    assert [r["passage_id"] for r in results] == [1, 2]
    assert desk.log[0]["op"] == "degraded" and desk.log[1]["mode"] == "lexical"
    # the library's own index files never come back
    assert desk.index.calls[-1][2] == proposer.LIBRARY_EXCLUDE


def test_without_an_embedder_the_desk_searches_lexically():
    desk = proposer.ResearchDesk(FakeIndex(), server=None)
    desk.search("duration")
    assert desk.index.calls == [("duration", "lexical", proposer.LIBRARY_EXCLUDE)]


DESCRIPTION = ("Feature request: a deflated Sharpe ratio.\n\nRequirements:\n"
               "1. deflated_sharpe(sr, n_trials, T) returns a probability in [0, 1].\n"
               "2. It raises ValueError when n_trials < 1.\n"
               "3. With n_trials = 1 it equals the probabilistic Sharpe ratio at 0.")


def _proposal(**kw):
    return {"key": "deflated-sharpe", "root": "r", "title": "Add a deflated Sharpe ratio",
            "description": DESCRIPTION, "rationale": "multiple testing", "max_items": 1,
            "sources": [{"passage_id": 2, "quote": "We define the deflated Sharpe ratio as the "
                         "probabilistic Sharpe ratio", "supports": "definition"}], **kw}


def _root(tmp_path, goals=()):
    root = tmp_path / "r"
    (root / "goals").mkdir(parents=True)
    for key, title in goals:
        (root / "goals" / f"{key}.json").write_text(json.dumps({"key": key, "title": title}))
    return root


def test_a_submission_is_refused_until_screened_and_every_citation_verifies(tmp_path):
    root = _root(tmp_path, goals=[("old", "Add a deflated Sharpe ratio")])
    desk = _desk()
    tools = {t.name: t for t in proposer.proposal_tools(desk, [root], True, 3)}
    refused = tools["submit_proposals"].handler({"proposals": [_proposal()]})
    assert refused.error and "was not read" in refused.text and "overlaps" in refused.text
    root2 = _root(tmp_path / "b")
    tools = proposer.proposal_tools(desk, [root2], True, 3)
    by = {t.name: t for t in tools}
    assert by["submit_proposals"].handler({"proposals": [_proposal(sources=[])]}).error
    by["read_passage"].handler({"passage_id": 2})
    done = by["submit_proposals"].handler({"proposals": [_proposal()]})
    assert done.finish and not done.error
    (p,) = done.finish["proposals"]
    assert p["sources"][0]["doc_id"] == "docA" and p["sources"][0]["supports"] == "definition"
    assert tools.submitted == done.finish["proposals"]


def test_the_baseline_arm_has_no_library_tools_and_needs_no_sources(tmp_path):
    root = _root(tmp_path)
    tools = proposer.proposal_tools(_desk(), [root], False, 3)
    assert {t.name for t in tools} == {"repo_api", "repo_source", "submit_proposals"}
    by = {t.name: t for t in tools}
    assert by["submit_proposals"].handler({"proposals": [_proposal(sources=[])]}).finish


def test_read_passage_shows_neighbours_and_says_pdf_formulas_may_be_garbled():
    tools = {t.name: t for t in proposer.proposal_tools(_desk(), [], True, 1)}
    text = tools["read_passage"].handler({"passage_id": 1}).text
    assert "previous passage: none; next passage: 2" in text and "garbled" in text
    assert tools["read_passage"].handler({"passage_id": 99}).error


def test_a_session_searches_reads_and_submits_through_the_tool_loop(tmp_path, monkeypatch):
    root = _root(tmp_path)
    monkeypatch.setattr(proposer, "roots_overview", lambda roots: "## run root r")
    client = Scripted([
        [("search_library", {"query": "deflated sharpe"})],
        [("read_passage", {"passage_id": 2})],
        [("submit_proposals", {"proposals": [_proposal()]})],
    ])
    desk = _desk()
    outcome, proposals, log = proposer.run_session(tmp_path / "s", [root], client, desk, n=2)
    assert outcome.status == "finished" and proposals[0]["key"] == "deflated-sharpe"
    assert [e["op"] for e in log] == ["search", "read"]
    assert "Propose at most 2 objectives" in client.prompts[0][1]["content"]


def test_background_is_bounded_and_never_adds_a_numbered_requirement():
    sources = [{"doc_id": "d", "page": 3, "title": "T", "quote": "1. a quote that starts "
                "like a numbered line"}] * 30
    text = proposer.background(sources, limit=400)
    assert len(text) <= 520 and "further sources omitted" in text
    assert goalgen.REQ_RE.findall(DESCRIPTION + "\n\n" + text) == ["1", "2", "3"]
    assert proposer.background([]) == ""


def test_symbol_source_finds_classes_functions_and_methods(monkeypatch):
    files = {"pkg/a.py": "class Cache:\n    def get(self, k):\n        return k\n\n"
             "    def put(self, k, v):\n        pass\n\n\ndef helper(x):\n    return x\n"}
    monkeypatch.setattr(proposer, "_main_sources", lambda root: files)
    assert "def put" in proposer.symbol_source("r", "Cache")
    assert proposer.symbol_source("r", "Cache.get").strip().endswith("return k")
    assert "def helper" in proposer.symbol_source("r", "helper")
    assert proposer.symbol_source("r", "Missing") == ""


def test_excerpts_show_the_part_of_a_passage_that_matches_the_query():
    text = ("0.9 1.2 axis labels " * 40 + "the expected maximum Sharpe ratio of N trials "
            + "x" * 600)
    shown = proposer.excerpt(text, "expected maximum sharpe", size=120)
    assert "expected maximum Sharpe ratio" in shown and shown.startswith("...")
    assert proposer.excerpt("short text", "query") == "short text"


def test_a_quote_without_a_passage_id_resolves_only_to_a_passage_read_in_the_session():
    desk = _desk()
    quote = "We define the deflated Sharpe ratio as the probabilistic Sharpe ratio"
    with pytest.raises(ValueError, match="no passage read"):
        desk.resolve({"locator": "some paper p.3", "quote": quote})
    desk.read(2)
    assert desk.resolve({"locator": "some paper p.3", "quote": quote})["passage_id"] == 2
    assert desk.resolve({"passage_id": 2, "quote": quote})["page"] == 2
    with pytest.raises(ValueError):
        desk.resolve("passage 2")


def test_quotes_with_repaired_symbols_match_and_say_how():
    text = "the condition is or1 + fl1 < 1 for the process to be covariance stationary here"
    assert proposer.match("the condition is or1 + fl1 < 1", text) == "exact"
    assert proposer.match("the condition is or1+fl1<1 for the process", text) == "symbols"
    assert proposer.match("the condition is a1 + b1 < 1 for the process to be covariance "
                          "stationary", text) == "fuzzy"
    assert proposer.match("an unrelated sentence about bond duration and convexity", text) \
        is None


def test_a_quote_from_a_search_excerpt_shown_to_the_model_can_be_cited():
    desk = _desk()
    tools = {t.name: t for t in proposer.proposal_tools(desk, [], True, 1)}
    tools["search_library"].handler({"query": "deflated sharpe"})
    quote = "We define the deflated Sharpe ratio as the probabilistic Sharpe ratio"
    citation = desk.cite(2, quote)
    assert citation["read"] is False and citation["match"] == "exact"
    assert desk.library.events[-1][2] == "triage"  # recorded as placed in the context
    with pytest.raises(ValueError, match="was not read"):
        desk.cite(3, "Unrelated text about bond duration and convexity")  # never shown


def test_symbol_source_also_shows_modules(monkeypatch):
    files = {"pkg/a.py": '"""Doc."""\n\ndef f(x):\n    return x\n', "pkg/__init__.py": ""}
    monkeypatch.setattr(proposer, "_main_sources", lambda root: files)
    assert proposer.symbol_source("r", "pkg/a").startswith("# pkg/a.py\n")
    assert proposer.symbol_source("r", "pkg.a.py").startswith("# pkg/a.py")
    big = '"""Doc."""\n' + "".join(f"def f{i}(x):\n    return {'y' * 80!r}\n" for i in range(80))
    files["pkg/b.py"] = big
    out = proposer.symbol_source("r", "pkg/b.py", limit=2000)
    assert "outline" in out and "def f79(x):" in out


def test_proposers_are_told_the_conventions_their_objectives_will_carry(tmp_path, monkeypatch):
    """D180: written against the conventions, not contradicted by them afterwards."""
    from pipeline_agents.engineering.goalgen import CONVENTIONS

    root = _root(tmp_path)
    monkeypatch.setattr(proposer, "roots_overview", lambda roots: "## run root r")
    for require in (True, False):
        turns = [[("submit_proposals", {"proposals": [_proposal(sources=[])]})]]
        if require:
            turns = [[("read_passage", {"passage_id": 2})],
                     [("submit_proposals", {"proposals": [_proposal()]})]]
        client = Scripted(turns)
        proposer.run_session(tmp_path / f"s{require}", [root], client, _desk(), 1, None,
                             require)  # fmt: skip
        system = client.prompts[0][0]["content"]
        assert "TypeError check comes before any ValueError check" in system
        assert "{conventions}" not in system and CONVENTIONS.splitlines()[1][2:] in system
