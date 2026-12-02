"""Research findings ledger with deterministic scientific gates (M6 / Priority 9, ADR-024).

A finding is accepted into the ledger only through `validate`, which never trusts a model's
assessment. Each finding records:
- the original sources, as citations verified against the library;
- its mathematical assumptions;
- the dataset's identity and time ranges, and whether it is synthetic;
- the experiment configuration and code commit;
- test outcomes and statistical evidence;
- its limitations.

Explicit controls are required for look-ahead bias, data leakage, survivorship bias,
multiple testing, overfitting, unrealistic fills, omitted costs and out-of-sample
testing. Statuses:
- ``validated``: every control is addressed (or justified as not applicable) with
  evidence;
- ``preliminary``: one or more controls are still open;
- ``negative``: the hypothesis was not supported. Negative results are first-class
  records.

Hard refusals:
- a profitability claim that lacks a disjoint, later out-of-sample period, addressed
  costs and fills, and a multiple-testing-adjusted significance at or below
  ``ALPHA``;
- any profitability claim on synthetic data;
- citations that do not verify.
"""

import json
import time
import uuid
from pathlib import Path

import apsw

CONTROLS = ("lookahead", "leakage", "survivorship", "multiple_testing", "overfitting", "fills",
            "costs", "out_of_sample")  # fmt: skip
ALPHA = 0.05
SCHEMA = """
CREATE TABLE IF NOT EXISTS findings(
 id TEXT PRIMARY KEY, question TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN
 ('validated','preliminary','negative')), synthetic INTEGER NOT NULL, record TEXT NOT NULL,
 gate TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS refusals(
 id TEXT PRIMARY KEY, question TEXT, errors TEXT NOT NULL, record TEXT NOT NULL,
 created REAL NOT NULL);
"""


class FindingRefused(ValueError):
    def __init__(self, errors):
        super().__init__("; ".join(errors))
        self.errors = errors


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _period(r):
    return isinstance(r, list) and len(r) == 2 and str(r[0]) < str(r[1])


def _check_sources(f, verify_citation, errors):
    sources = f.get("sources")
    if not isinstance(sources, list) or not sources:
        errors.append("at least one original source citation is required")
        return
    for s in sources:
        if not isinstance(s, dict) or not all(k in s for k in ("doc_id", "page", "span_ids")):
            errors.append(f"source {s!r} needs doc_id, page and span_ids")
        elif verify_citation is not None and not verify_citation(s):
            errors.append(f"citation {str(s['doc_id'])[:10]} p.{s['page']} does not verify")


def _check_controls(controls, errors):
    open_controls = []
    for c in CONTROLS:
        entry = controls.get(c)
        if not isinstance(entry, dict) or entry.get("status") not in (
            "addressed", "not_applicable", "open",
        ):  # fmt: skip
            errors.append(f"control {c} needs a status (addressed, not_applicable or open)")
        elif entry["status"] == "open":
            open_controls.append(c)
        elif not _text(entry.get("evidence")):
            errors.append(f"control {c} is {entry['status']} without evidence")
    return open_controls


def _check_profitability(f, data, ranges, controls, stats, errors):
    if data.get("synthetic"):
        errors.append("synthetic data cannot support a profitability claim")
    ins, oos = ranges.get("in_sample"), ranges.get("out_of_sample")
    if not _period(oos):
        errors.append("a profitability claim needs dataset.ranges.out_of_sample [start, end]")
    elif _period(ins) and not str(ins[1]) < str(oos[0]):
        errors.append("the out-of-sample period must start after the in-sample period ends")
    for c in ("costs", "fills", "out_of_sample", "multiple_testing", "lookahead"):
        if (controls.get(c) or {}).get("status") != "addressed":
            errors.append(f"a profitability claim requires the {c} control to be addressed")
    mt = stats.get("multiple_testing") or {}
    ok = (
        isinstance(mt.get("trials"), int)
        and mt["trials"] >= 1
        and _text(mt.get("correction"))
        and isinstance(mt.get("adjusted_p"), (int, float))
        and mt["adjusted_p"] <= ALPHA
    )
    if not ok:
        errors.append(f"a profitability claim needs trials, a correction and adjusted p <= {ALPHA}")


def validate(f: dict, verify_citation=None):
    """Return (status, gate_report) or raise FindingRefused. ``verify_citation(source)``
    checks a citation against the library (SemanticIndex.verify_citation)."""
    errors = [f"{k} is required" for k in ("question", "hypothesis") if not _text(f.get(k))]
    _check_sources(f, verify_citation, errors)
    if not isinstance(f.get("assumptions"), list) or not f["assumptions"]:
        errors.append("mathematical assumptions must be listed")
    data = f.get("dataset") or {}
    if not _text(data.get("identity")) or not isinstance(data.get("synthetic"), bool):
        errors.append("dataset identity and an explicit synthetic flag are required")
    ranges = data.get("ranges") or {}
    if not _period(ranges.get("in_sample")):
        errors.append("dataset.ranges.in_sample must be [start, end]")
    exp = f.get("experiment") or {}
    if not _text(exp.get("commit")) or not isinstance(exp.get("config"), dict):
        errors.append("experiment commit and configuration are required")
    tests = f.get("tests") or {}
    if not isinstance(tests.get("passed"), int) or not isinstance(tests.get("failed"), int):
        errors.append("test outcomes (passed/failed counts) are required")
    elif tests["failed"] > 0:
        errors.append("a finding cannot rest on failing tests")
    stats = f.get("statistics") or {}
    if not _text(stats.get("metric")) or not isinstance(stats.get("value"), (int, float)):
        errors.append("statistical evidence (metric and value) is required")
    if not isinstance(f.get("limitations"), list) or not f["limitations"]:
        errors.append("limitations must be stated")
    controls = f.get("controls") or {}
    open_controls = _check_controls(controls, errors)
    if f.get("claims_profitability"):
        _check_profitability(f, data, ranges, controls, stats, errors)
    if errors:
        raise FindingRefused(errors)
    if f.get("negative"):
        status = "negative"
    else:
        status = "preliminary" if open_controls else "validated"
    return status, {"open_controls": open_controls, "synthetic": data["synthetic"],
                    "claims_profitability": bool(f.get("claims_profitability"))}  # fmt: skip


class Ledger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = apsw.Connection(str(path))
        self.db.set_busy_timeout(5000)
        self.db.execute(SCHEMA)

    def record(self, finding: dict, verify_citation=None):
        try:
            status, gate = validate(finding, verify_citation)
        except FindingRefused as exc:
            with self.db:
                self.db.execute(
                    "INSERT INTO refusals VALUES(?,?,?,?,?)",
                    (str(uuid.uuid4()), finding.get("question"), json.dumps(exc.errors),
                     json.dumps(finding), time.time()),
                )  # fmt: skip
            raise
        fid = str(uuid.uuid4())
        with self.db:
            self.db.execute(
                "INSERT INTO findings VALUES(?,?,?,?,?,?,?)",
                (fid, finding["question"], status, int(finding["dataset"]["synthetic"]),
                 json.dumps(finding), json.dumps(gate), time.time()),
            )  # fmt: skip
        return fid, status

    def summary(self):
        query = "SELECT status, synthetic, count(*) FROM findings GROUP BY 1, 2"
        rows = list(self.db.execute(query))
        refused = self.db.execute("SELECT count(*) FROM refusals").fetchone()[0]
        findings = [{"status": s, "synthetic": bool(y), "n": n} for s, y, n in rows]
        return {"findings": findings, "refused": refused}
