import json

import apsw
import pytest

from pipeline_agents.research_registry import Registry


def test_registry_records_coverage_and_closed_vocabularies(tmp_path):
    reg = Registry(tmp_path / "r.db")
    reg.seed_domains({
        "validation": {"label": "Backtest validation", "priority": "P0", "prerequisites": []},
        "volatility": {"label": "Volatility", "priority": "P1", "prerequisites": ["validation"]},
    }, "test")  # fmt: skip
    reg.seed_works([
        {"record_id": "R1", "title": "The Deflated Sharpe Ratio", "domains": ["validation"],
         "priority": "P0"},
        {"record_id": "R2", "title": "Realized volatility", "domains": ["volatility"]},
    ], "test")  # fmt: skip
    linked = reg.link_works(
        [{"sha256": "a" * 64, "catalog_record_id": "R1"},
         {"sha256": "b" * 64, "title": "Realized Volatility", "metadata_confidence": "high"},
         {"sha256": "c" * 64, "catalog_record_id": "R2"}],  # not in the library: ignored
        {"a" * 64, "b" * 64},
    )  # fmt: skip
    assert linked == {"catalog_record_id": 1, "exact_title": 1}
    reg.add_method("dsr-eq1", "Expected maximum Sharpe ratio", "validation", "a" * 64, 7, "(1)",
                   r"E[\max]", "verified")  # fmt: skip
    reg.add_hypothesis("H1", "DSR controls false discoveries at N trials", "validation", "test")
    reg.set_hypothesis("H1", "supported", "experiment E1")
    reg.add_experiment("E1", "H1", ["dsr-eq1"], {"N": 100}, "synthetic iid normal", True,
                       "completed", metrics={"fpr": 0.05})  # fmt: skip
    reg.add_evidence("method", "dsr-eq1", "extraction_error", "Docling dropped inline math",
                     "evidence/math-fidelity-1", verified=True, verified_by="scorer")  # fmt: skip
    reg.add_backlog("extraction", "Inline math via page vision", "Docling misses inline math",
                    "P1")  # fmt: skip
    reg.add_backlog("extraction", "Inline math via page vision", "duplicate title", "P2")
    reg.set_backlog("Inline math via page vision", "in_progress")
    cov = reg.coverage()
    assert cov["totals"]["backlog"] == 1 and cov["totals"]["edges"] == 1
    v = cov["domains"]["validation"]
    assert v["works"] == 1 and v["works_in_library"] == 1
    assert v["methods_extraction_verified"] == 1 and v["hypotheses"] == {"supported": 1}
    with pytest.raises(apsw.ConstraintError):
        reg.add_method("bad", "x", "validation", None, None, None, None, "trusted_by_model")
    with pytest.raises(apsw.ConstraintError):
        reg.set_hypothesis("H1", "proven", "models agreed")
    kinds = [e["kind"] for e in reg.db.execute("SELECT kind FROM events ORDER BY id")]
    assert "hypothesis_status" in kinds and "backlog_status" in kinds
    config = next(reg.db.execute("SELECT config FROM experiments"))["config"]
    assert json.loads(config) == {"N": 100}
