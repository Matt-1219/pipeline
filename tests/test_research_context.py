import pytest

from pipeline_agents.math_store import MathStore
from pipeline_agents.research_context import build_pack, render

pytestmark = pytest.mark.usefixtures("research_readers")


class FakeIndex:
    def search(self, query, server, **kw):
        return [{"doc_id": "d" * 64, "page": 7, "passage_id": 1, "span_ids": [11, 12],
                 "path": "x/DSR.pdf", "title": "DSR"}]  # fmt: skip

    def passage_text(self, pid):
        return "The expected maximum Sharpe ratio grows with the number of trials." * 3


class FakeLibrary:
    def __init__(self):
        self.calls = []

    def record_reading(self, session, span_ids, purpose):
        self.calls.append((session, tuple(span_ids), purpose))


def test_pack_labels_trust_records_reading_and_respects_budget(tmp_path):
    st = MathStore(tmp_path / "m.db")
    eq = (r"$$(1-\gamma)Z^{-1}\left[1-\frac{1}{N}\right]"
          r"+\gamma Z^{-1}\left[1-\frac{1}{N}e^{-1}\right]$$")
    st.ingest_page("d" * 64, 7, "qwen27b-vision", "v1", eq)
    st.ingest_page("d" * 64, 7, "docling", "v1", eq)
    st.ingest_page("e" * 64, 3, "qwen27b-vision", "v1",
                   r"$$(1-\gamma)Z^{-1}\left[1-\frac{2}{N}\right]$$")
    st.reconcile("d" * 64, 7)
    st.reconcile("e" * 64, 3)
    lib = FakeLibrary()
    pack = build_pack("expected max Sharpe", r"(1-\gamma)Z^{-1}\left[1-\frac{1}{N}\right]",
                      index=FakeIndex(), store=st, library=lib, budget_chars=400,
                      mode="lexical")  # fmt: skip
    eqs = [i for i in pack["items"] if i["kind"] == "equation"]
    assert eqs[0]["trusted"] and eqs[0]["status"] == "agreed" and eqs[0]["page"] == 7
    assert any(not e["trusted"] for e in eqs)  # the single-source variant is labelled
    assert pack["chars"] <= 400
    assert lib.calls and lib.calls[0][2] == "triage" and lib.calls[0][1] == (11, 12)
    text = render(pack)
    assert "AGREED by readers of two model families" in text and "p.7" in text
    assert "UNCERTAIN: one reader family only" in text
