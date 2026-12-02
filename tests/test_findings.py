"""Research findings gates (ADR-024): provenance, bias controls, synthetic labelling."""

import copy

import pytest

from pipeline_agents.findings import CONTROLS, FindingRefused, Ledger, validate


def base():
    return {
        "question": "Does realized-variance momentum predict next-month volatility?",
        "hypothesis": "HAR-RV weekly coefficient is positive",
        "sources": [{"doc_id": "abc", "page": 3, "span_ids": [1, 2]}],
        "assumptions": ["returns are observed without microstructure noise"],
        "dataset": {"identity": "synthetic GBM, seed 7", "synthetic": True,
                    "ranges": {"in_sample": ["2000-01-01", "2010-12-31"]}},
        "experiment": {"commit": "a3f1aa1", "config": {"lags": [1, 5, 22]}},
        "tests": {"passed": 12, "failed": 0},
        "statistics": {"metric": "beta_weekly", "value": 0.31},
        "limitations": ["synthetic data only"],
        "controls": {c: {"status": "not_applicable", "evidence": "no trading"} for c in CONTROLS},
    }


def test_complete_synthetic_finding_validates_and_is_labelled(tmp_path):
    status, gate = validate(base())
    assert status == "validated" and gate["synthetic"] is True
    ledger = Ledger(tmp_path / "f.db")
    ledger.record(base())
    assert ledger.summary()["findings"] == [{"status": "validated", "synthetic": True, "n": 1}]


def test_open_control_is_preliminary_and_negative_results_are_kept():
    f = base()
    f["controls"]["survivorship"] = {"status": "open"}
    assert validate(f)[0] == "preliminary"
    f["negative"] = True
    assert validate(f)[0] == "negative"


def test_missing_provenance_and_failing_tests_are_refused(tmp_path):
    f = base()
    del f["sources"]
    f["tests"]["failed"] = 1
    f["controls"]["costs"] = {"status": "addressed"}
    with pytest.raises(FindingRefused) as exc:
        Ledger(tmp_path / "f.db").record(f)
    text = " ".join(exc.value.errors)
    assert "source" in text and "failing tests" in text
    assert "costs is addressed without evidence" in text
    assert Ledger(tmp_path / "f.db").summary()["refused"] == 1


def test_profitability_claims_need_oos_costs_and_adjusted_significance():
    f = base()
    f["claims_profitability"] = True
    with pytest.raises(FindingRefused) as exc:
        validate(f)
    assert any("synthetic data cannot" in e for e in exc.value.errors)
    real = copy.deepcopy(f)
    real["dataset"] = {"identity": "HFDL SPY daily", "synthetic": False,
                       "ranges": {"in_sample": ["2000-01-01", "2015-12-31"],
                                  "out_of_sample": ["2014-01-01", "2020-12-31"]}}
    for c in CONTROLS:
        real["controls"][c] = {"status": "addressed", "evidence": "see report"}
    real["statistics"]["multiple_testing"] = {"trials": 240, "correction": "deflated Sharpe",
                                              "adjusted_p": 0.2}
    with pytest.raises(FindingRefused) as exc:
        validate(real)
    errors = " ".join(exc.value.errors)
    assert "must start after" in errors and "adjusted p" in errors
    real["dataset"]["ranges"]["out_of_sample"] = ["2016-01-01", "2020-12-31"]
    real["statistics"]["multiple_testing"]["adjusted_p"] = 0.01
    assert validate(real)[0] == "validated"


def test_citations_must_verify():
    with pytest.raises(FindingRefused, match="does not verify"):
        validate(base(), verify_citation=lambda s: False)
