"""D194 study: equations from page images by two readers, page checks, Flash's explanations
(scripted readers: no real models)."""

import types

import pytest

from pipeline_agents.math_store import MathStore
from pipeline_agents.strategy.store import StrategyStore
from pipeline_agents.strategy.study import Study

pytestmark = pytest.mark.usefixtures("research_readers")

GARCH = "$$h_t = \\omega + \\alpha \\epsilon_{t-1}^2 + \\beta h_{t-1}$$"
PAGE_A = f"The model {GARCH} and $$x = a + b + c + d$$"
PAGE_B = f"The model {GARCH} and $$y = q - r - s - t$$"


@pytest.fixture
def study(tmp_path):
    store = StrategyStore(tmp_path / "strategy.db")
    lib = types.SimpleNamespace(source_path=lambda doc: tmp_path / f"{doc}.pdf")
    s = Study(store, MathStore(tmp_path / "math.db"), lib)
    yield s
    store.close()


def readers(second="gemma4-31b"):
    """Two readers of different families by default (D195)."""
    return {"qwen27b-vision": lambda pdf, page: (PAGE_A, {"uncertain": False}),
            second: lambda pdf, page: (PAGE_B, {"uncertain": False})}


def test_two_readers_agree_and_single_source_equations_are_checked_against_the_page(study):
    study.request("d" * 64, [4], "GARCH variance recursion for the volatility work", "flash")
    assert [q["page"] for q in study.queue()] == [4]
    checked = []

    def verifier(pdf, page, latex):
        checked.append(latex)
        return ("x = a" in latex), "discrepancy: printed minus"

    out = study.extract_page("d" * 64, 4, readers(), verifier)
    statuses = {e["latex"].split("=")[0].strip(): e["status"]
                for e in study.equations("d" * 64, 4)}
    assert out["counts"]["agreed"] == 1 and statuses["h_t"] == "agreed"
    assert statuses["x"] == "verified_page" and statuses["y"] == "rejected"
    assert len(checked) == 2  # only the single-source equations were checked
    assert study.queue("extracted")[0]["page"] == 4
    text = study.render_page("d" * 64, 4)
    assert "AGREED by readers of two model families" in text and "y = q" not in text
    assert "UNCERTAIN: one model's page check only" in text  # a page check is not authority


def test_explanations_need_meaning_symbols_idea_and_are_refused_for_rejected_equations(study):
    study.request("d" * 64, [4], "GARCH variance recursion for the volatility work", "flash")
    study.extract_page("d" * 64, 4, readers(), lambda pdf, page, latex: ("x = a" in latex, ""))
    eqs = {e["status"]: e["id"] for e in study.equations("d" * 64, 4)}
    with pytest.raises(PermissionError, match="rejected"):
        study.explain("d" * 64, 4, {"equation_id": eqs["rejected"], "meaning": "m" * 40,
                                    "symbols": {"y": "y"}, "idea": "i" * 40}, [{"q": 1}], "f")
    with pytest.raises(ValueError, match="symbols"):
        study.explain("d" * 64, 4, {"equation_id": eqs["agreed"], "meaning": "m" * 40,
                                    "idea": "i" * 40}, [], "f")
    note = {"equation_id": eqs["agreed"], "meaning": "The conditional variance at t is a "
            "constant plus the last squared shock and the last variance.",
            "symbols": {"h_t": "conditional variance", "omega": "constant"},
            "idea": "Bollerslev generalised ARCH by letting the variance depend on its own past."}
    with pytest.raises(ValueError, match="assumptions, limitations, relations, applicability, "
                       "verification missing"):  # fmt: skip
        study.explain("d" * 64, 4, note, [{"passage_id": 1, "quote": "q"}], "flash")  # D197
    note.update(relations="Generalises the ARCH(q) recursion of the previous equation.",
                applicability="The volatility estimators' conditional variance reference.",
                verification="Simulate a GARCH(1,1) path and recover omega, alpha, beta.")
    with pytest.raises(ValueError, match="^assumptions, limitations missing"):  # D203 (live)
        study.explain("d" * 64, 4, note, [{"passage_id": 1, "quote": "q"}], "flash")
    note.update(assumptions="omega > 0, alpha, beta >= 0 and alpha + beta < 1.",
                limitations="The paper states none beyond the stationarity condition.")
    out = study.explain("d" * 64, 4, note, [{"passage_id": 1, "quote": "q"}], "flash")
    assert study.notes("d" * 64, 4)[0]["verification"].startswith("Simulate")
    assert out["remaining"] == [eqs["verified_page"]]
    note2 = dict(note, equation_id=eqs["verified_page"])
    study.explain("d" * 64, 4, note2, [{"passage_id": 1}], "flash")
    assert study.queue("explained")[0]["page"] == 4  # every usable equation explained
    assert "explained by flash" in study.render_page("d" * 64, 4)


def test_a_request_says_why_and_never_duplicates_pages(study):
    with pytest.raises(ValueError, match="why"):
        study.request("d" * 64, [1], "", "flash")
    study.request("d" * 64, [1, 2], "for the factor-spanning work", "flash", priority=1)
    again = study.request("d" * 64, [2, 3], "for the significance work", "flash", priority=3)
    assert again["queued"] == [3] and again["already"] == [(2, "queued")]
    assert [q["page"] for q in study.queue()][:2] == [2, 3]  # raised priority first


def test_two_readers_of_one_family_are_not_independent(study):
    """D195: olmOCR-2 is a Qwen fine-tune; its agreement with the 27B is same_family."""
    study.request("d" * 64, [4], "GARCH variance recursion for the volatility work", "flash")
    out = study.extract_page("d" * 64, 4, readers("olmocr2"))
    statuses = {e["latex"].split("=")[0].strip(): e["status"]
                for e in study.equations("d" * 64, 4)}
    assert statuses["h_t"] == "same_family" and out["counts"]["agreed"] == 0
    assert set(out["readers"]) == {"qwen27b-vision", "olmocr2"}


def test_a_rival_reading_disputes_cross_family_agreement_and_blocks_explanation(study):
    """D195: two families agree, a third reader reads the same equation differently."""
    third = "$$h_t = \\omega + \\alpha \\epsilon_{t-1} + \\beta h_{t-1}$$"  # dropped ^2
    rs = dict(readers(), olmocr2=lambda pdf, page: (third, {"uncertain": False}))
    study.request("d" * 64, [4], "GARCH variance recursion for the volatility work", "flash")
    study.extract_page("d" * 64, 4, rs)
    eq = next(e for e in study.equations("d" * 64, 4) if "^2" in e["latex"])
    assert eq["status"] == "disputed" and "olmocr2" in eq["note"]
    with pytest.raises(PermissionError, match="disagree"):
        study.explain("d" * 64, 4, {"equation_id": eq["id"], "meaning": "m" * 40,
                                    "symbols": {"h": "h"}, "idea": "i" * 40}, [{"q": 1}], "f")
    assert "rival reading(s): olmocr2" in study.render_page("d" * 64, 4)


def test_only_this_blocks_readings_are_reconciled(study):
    """D195: an older reading of the page (another version) never makes an equation agree."""
    study.math.ingest_page("d" * 64, 4, "gemma4-31b", "old", PAGE_A)
    study.request("d" * 64, [4], "GARCH variance recursion for the volatility work", "flash")
    out = study.extract_page("d" * 64, 4, {"qwen27b-vision": readers()["qwen27b-vision"]})
    assert out["counts"]["agreed"] == 0


def test_every_page_reader_has_a_family_and_a_pinned_vision_model():
    """D195: independence is decided by READER_FAMILIES; at least two families read."""
    from pipeline_agents import models
    from pipeline_agents.pool_runtime import MODELS

    fams = {models.READER_FAMILIES[label] for _m, label in models.PAGE_READERS}
    assert len(fams) >= 2
    assert all(MODELS[m].projector_sha256 for m, _label in models.PAGE_READERS)
