"""Research coverage graph and improvement backlog (Q12, 2026-11-03).

A durable, model-free registry of what the platform knows, has implemented and has
tested, and what remains uncertain. It complements two other stores:
- `findings.py` (ADR-024) is the gated ledger of *accepted* findings, and
  experiments here reference finding ids;
- `library.db` is the source catalog, and works here link to library documents by
  SHA-256.

Entities:
- **domains** (operator taxonomy), **works** (bibliography records, linked to library
  documents);
- **methods** (equations and algorithms, with source page and extraction status);
- **hypotheses**, **implementations** (code references), **experiments** (configs,
  synthetic flag, metrics, finding ids);
- **evidence** (supports / contradicts / limitation / erratum / extraction_error);
- **open_problems**, **edges** (typed dependencies between any two entities);
- **backlog** (improvement opportunities).

Status vocabularies are closed (CHECK constraints). Statuses only move through
recorded events, and nothing is deleted. Coverage is computed from the records,
never from model claims.
"""

import json
import re
import sys
import time
from pathlib import Path

import apsw

from .config import CONFIG, HOME, resolve

ROOT = HOME
REGISTRY = ROOT / "runs" / "research" / "registry.db"
# Optional operator bibliography index (``paths.research_index``); empty: not configured.
INDEX = resolve(CONFIG["paths"]["research_index"]) if CONFIG["paths"]["research_index"] else None

# Uniqueness conflicts keep the first record; CHECK violations still raise (unlike OR IGNORE).
KEEP = " ON CONFLICT DO NOTHING"

SCHEMA = """
CREATE TABLE IF NOT EXISTS domains(id TEXT PRIMARY KEY, label TEXT NOT NULL, purpose TEXT,
 data TEXT, baseline TEXT, failure TEXT, priority TEXT, subdomains TEXT, source TEXT);
CREATE TABLE IF NOT EXISTS works(record_id TEXT PRIMARY KEY, title TEXT NOT NULL, authors TEXT,
 year INTEGER, venue TEXT, doi TEXT, domains TEXT, priority TEXT, baseline TEXT,
 critical_checks TEXT, doc_id TEXT, link_method TEXT, review_status TEXT NOT NULL
 DEFAULT 'not_reviewed', source TEXT);
CREATE TABLE IF NOT EXISTS methods(id TEXT PRIMARY KEY, name TEXT NOT NULL, domain_id TEXT,
 description TEXT, doc_id TEXT, page INTEGER, equation_ref TEXT, latex TEXT,
 extraction_status TEXT NOT NULL CHECK(extraction_status IN
 ('verified','machine_extracted','unverified','damaged')), source TEXT);
CREATE TABLE IF NOT EXISTS hypotheses(id TEXT PRIMARY KEY, statement TEXT NOT NULL,
 domain_id TEXT, status TEXT NOT NULL CHECK(status IN
 ('open','supported','refuted','inconclusive','abandoned')), created_by TEXT, created REAL);
CREATE TABLE IF NOT EXISTS implementations(id TEXT PRIMARY KEY, method_id TEXT, repo TEXT,
 path TEXT, commit_sha TEXT, tests TEXT, status TEXT NOT NULL CHECK(status IN
 ('planned','integrated','verified','superseded','failed')), created REAL);
CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY, hypothesis_id TEXT, methods TEXT,
 config TEXT, dataset TEXT, synthetic INTEGER NOT NULL, metrics TEXT, result TEXT,
 status TEXT NOT NULL CHECK(status IN ('planned','running','completed','failed','invalid')),
 finding_id TEXT, evidence_path TEXT, created REAL);
CREATE TABLE IF NOT EXISTS evidence(id INTEGER PRIMARY KEY, subject_kind TEXT NOT NULL,
 subject_id TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN
 ('supports','contradicts','limitation','erratum','extraction_error','negative_result')),
 statement TEXT NOT NULL, source TEXT NOT NULL, verified INTEGER NOT NULL DEFAULT 0,
 verified_by TEXT, created REAL);
CREATE TABLE IF NOT EXISTS open_problems(id TEXT PRIMARY KEY, domain_id TEXT,
 statement TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('open','resolved','parked')),
 created REAL);
CREATE TABLE IF NOT EXISTS edges(src_kind TEXT NOT NULL, src_id TEXT NOT NULL,
 relation TEXT NOT NULL, dst_kind TEXT NOT NULL, dst_id TEXT NOT NULL,
 PRIMARY KEY(src_kind, src_id, relation, dst_kind, dst_id));
CREATE TABLE IF NOT EXISTS backlog(id INTEGER PRIMARY KEY, category TEXT NOT NULL CHECK(category
 IN ('numerical_accuracy','edge_cases','statistical_validity','performance','memory',
 'architecture','test_quality','alternative_algorithms','contradiction','new_findings',
 'extraction','reliability')), target_kind TEXT, target_id TEXT, title TEXT NOT NULL,
 rationale TEXT NOT NULL, evidence TEXT, priority TEXT NOT NULL CHECK(priority IN
 ('P1','P2','P3')), status TEXT NOT NULL DEFAULT 'open' CHECK(status IN
 ('open','in_progress','done','rejected')), created REAL, updated REAL, UNIQUE(title));
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL,
 subject TEXT NOT NULL, data TEXT);
"""


def _norm(title):
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


class Registry:
    def __init__(self, path: Path = REGISTRY):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = apsw.Connection(str(path))
        self.db.set_busy_timeout(5000)
        self.db.set_row_trace(
            lambda c, row: dict(zip([x[0] for x in c.get_description()], row, strict=True))
        )
        list(self.db.execute("PRAGMA journal_mode=WAL"))
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(SCHEMA)

    def event(self, kind, subject, **data):
        self.db.execute("INSERT INTO events(at,kind,subject,data) VALUES(?,?,?,?)",
                        (time.time(), kind, subject, json.dumps(data)))  # fmt: skip

    # ------------------------------------------------------------------ seeding
    def seed_domains(self, taxonomy: dict, source: str):
        with self.db:
            for key, d in taxonomy.items():
                self.db.execute(
                    "INSERT INTO domains VALUES(?,?,?,?,?,?,?,?,?)" + KEEP,
                    (key, d.get("label", key), d.get("purpose"), d.get("data"), d.get("baseline"),
                     d.get("failure"), d.get("priority"), json.dumps(d.get("subdomains", [])),
                     source),
                )  # fmt: skip
                for pre in d.get("prerequisites", []) or []:
                    self.edge("domain", key, "requires", "domain", pre)

    def seed_works(self, records, source: str):
        with self.db:
            for r in records:
                self.db.execute(
                    "INSERT INTO works(record_id,title,authors,year,venue,doi,domains,"
                    "priority,baseline,critical_checks,review_status,source) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?) " + KEEP,
                    (r["record_id"], r["title"], json.dumps(r.get("authors", [])), r.get("year"),
                     r.get("venue"), r.get("doi"), json.dumps(r.get("domains", [])),
                     r.get("priority"), r.get("baseline"), r.get("critical_checks"),
                     r.get("review_status", "not_reviewed"), source),
                )  # fmt: skip

    def link_works(self, manifest_rows, library_ids: set):
        """Link works to library documents. Authoritative first: the operator manifest's
        catalog_record_id (an exact title phrase found in the source); then an exact
        normalized-title match against high- or medium-confidence manifest titles."""
        linked = {"catalog_record_id": 0, "exact_title": 0}
        by_title = {}
        with self.db:
            for m in manifest_rows:
                sha, rid = m.get("sha256"), m.get("catalog_record_id")
                if sha not in library_ids:
                    continue
                if rid:
                    self.db.execute(
                        "UPDATE works SET doc_id=?, link_method='catalog_record_id' "
                        "WHERE record_id=? AND doc_id IS NULL", (sha, rid))  # fmt: skip
                    linked["catalog_record_id"] += self.db.changes()
                if m.get("metadata_confidence") in ("high", "medium") and m.get("title"):
                    by_title.setdefault(_norm(m["title"]), sha)
            pending = list(self.db.execute(
                "SELECT record_id, title FROM works WHERE doc_id IS NULL"))
            for w in pending:
                sha = by_title.get(_norm(w["title"]))
                if sha:
                    self.db.execute("UPDATE works SET doc_id=?, link_method='exact_title' "
                                    "WHERE record_id=?", (sha, w["record_id"]))  # fmt: skip
                    linked["exact_title"] += 1
        return linked

    # ------------------------------------------------------------------ records
    def edge(self, src_kind, src_id, relation, dst_kind, dst_id):
        self.db.execute("INSERT INTO edges VALUES(?,?,?,?,?) " + KEEP,
                        (src_kind, src_id, relation, dst_kind, dst_id))  # fmt: skip

    def add_method(self, mid, name, domain_id, doc_id, page, equation_ref, latex, status,
                   description="", source=""):  # fmt: skip
        with self.db:
            self.db.execute("INSERT INTO methods VALUES(?,?,?,?,?,?,?,?,?,?) " + KEEP,
                            (mid, name, domain_id, description, doc_id, page, equation_ref, latex,
                             status, source))  # fmt: skip
            self.event("method_added", mid, status=status)

    def add_evidence(self, subject_kind, subject_id, kind, statement, source, verified=False,
                     verified_by=None):  # fmt: skip
        with self.db:
            self.db.execute(
                "INSERT INTO evidence(subject_kind,subject_id,kind,statement,source,verified,"
                "verified_by,created) VALUES(?,?,?,?,?,?,?,?)",
                (subject_kind, subject_id, kind, statement, source, int(verified), verified_by,
                 time.time()),
            )  # fmt: skip

    def add_hypothesis(self, hid, statement, domain_id, created_by):
        with self.db:
            self.db.execute("INSERT INTO hypotheses VALUES(?,?,?,'open',?,?) " + KEEP,
                            (hid, statement, domain_id, created_by, time.time()))  # fmt: skip
            self.event("hypothesis_added", hid)

    def set_hypothesis(self, hid, status, reason):
        with self.db:
            self.db.execute("UPDATE hypotheses SET status=? WHERE id=?", (status, hid))
            self.event("hypothesis_status", hid, status=status, reason=reason)

    def add_experiment(self, eid, hypothesis_id, methods, config, dataset, synthetic, status,
                       metrics=None, result=None, finding_id=None, evidence_path=None):  # fmt: skip
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO experiments VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (eid, hypothesis_id, json.dumps(methods), json.dumps(config), dataset,
                 int(bool(synthetic)), json.dumps(metrics), result, status, finding_id,
                 evidence_path, time.time()),
            )  # fmt: skip
            self.event("experiment", eid, status=status)

    def add_implementation(self, iid, method_id, repo, path, commit_sha, tests, status):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO implementations VALUES(?,?,?,?,?,?,?,?)",
                            (iid, method_id, repo, path, commit_sha, json.dumps(tests), status,
                             time.time()))  # fmt: skip
            self.event("implementation", iid, status=status)

    def add_open_problem(self, pid, domain_id, statement):
        with self.db:
            self.db.execute("INSERT INTO open_problems VALUES(?,?,?,'open',?) " + KEEP,
                            (pid, domain_id, statement, time.time()))  # fmt: skip

    def add_backlog(self, category, title, rationale, priority, target_kind=None,
                    target_id=None, evidence=None):  # fmt: skip
        now = time.time()
        with self.db:
            self.db.execute(
                "INSERT INTO backlog(category,target_kind,target_id,title,rationale,"
                "evidence,priority,created,updated) VALUES(?,?,?,?,?,?,?,?,?) " + KEEP,
                (category, target_kind, target_id, title, rationale, evidence, priority, now, now),
            )  # fmt: skip

    def set_backlog(self, title, status, note=""):
        with self.db:
            self.db.execute("UPDATE backlog SET status=?, updated=? WHERE title=?",
                            (status, time.time(), title))  # fmt: skip
            self.event("backlog_status", title, status=status, note=note)

    # ------------------------------------------------------------------ coverage
    def coverage(self):
        """Per-domain coverage computed from records only."""
        out = {}
        for d in list(self.db.execute("SELECT id, label, priority FROM domains ORDER BY id")):
            key = f'%"{d["id"]}"%'
            works = list(self.db.execute(
                "SELECT COUNT(*) n, SUM(doc_id IS NOT NULL) linked, SUM(review_status!="
                "'not_reviewed') reviewed FROM works WHERE domains LIKE ?", (key,)))[0]  # fmt: skip
            methods = list(self.db.execute(
                "SELECT COUNT(*) n, SUM(extraction_status='verified') verified FROM methods "
                "WHERE domain_id=?", (d["id"],)))[0]  # fmt: skip
            hyps = {r["status"]: r["n"] for r in self.db.execute(
                "SELECT status, COUNT(*) n FROM hypotheses WHERE domain_id=? GROUP BY status",
                (d["id"],))}  # fmt: skip
            problems = list(self.db.execute(
                "SELECT COUNT(*) n FROM open_problems WHERE domain_id=? AND status='open'",
                (d["id"],)))[0]["n"]  # fmt: skip
            out[d["id"]] = {
                "label": d["label"], "priority": d["priority"], "works": works["n"],
                "works_in_library": works["linked"] or 0, "works_reviewed": works["reviewed"] or 0,
                "methods": methods["n"], "methods_extraction_verified": methods["verified"] or 0,
                "hypotheses": hyps, "open_problems": problems,
            }  # fmt: skip
        tables = ("domains", "works", "methods", "hypotheses", "implementations", "experiments",
                  "evidence", "open_problems", "edges", "backlog")  # fmt: skip
        totals = {t: list(self.db.execute(f"SELECT COUNT(*) n FROM {t}"))[0]["n"] for t in tables}
        return {"totals": totals, "domains": out}


def seed_from_operator_materials(reg: Registry, library_db: Path, index: Path | None = None):
    """Seed from an operator-maintained bibliography index (read-only): a directory
    (``paths.research_index``) holding

    - ``taxonomy.json``: research domains (``seed_domains`` format);
    - ``bibliography.jsonl``: one bibliography record per line (``seed_works`` format);
    - ``manifest.jsonl``: library links, one ``{record_id, sha256}`` per line (``link_works``).
    """
    index = index or INDEX
    if index is None:
        raise FileNotFoundError("no research index configured (paths.research_index)")
    taxonomy = json.loads((index / "taxonomy.json").read_text())
    reg.seed_domains(taxonomy, "taxonomy.json")
    records = [json.loads(x) for x in (index / "bibliography.jsonl").read_text()
               .splitlines() if x.strip()]  # fmt: skip
    reg.seed_works(records, "bibliography.jsonl")
    manifest = [json.loads(x) for x in (index / "manifest.jsonl").read_text().splitlines()
                if x.strip()]  # fmt: skip
    lib = apsw.Connection(str(library_db), flags=apsw.SQLITE_OPEN_READONLY)
    ids = {r[0] for r in lib.execute("SELECT id FROM documents WHERE id NOT LIKE 'dup:%'")}
    return {"domains": len(taxonomy), "works": len(records),
            "linked": reg.link_works(manifest, ids)}  # fmt: skip


def main(argv):
    """research_registry seed | coverage | backlog"""
    reg = Registry()
    if argv[0] == "seed":
        print(json.dumps(seed_from_operator_materials(reg, ROOT / "runs/library/library.db")))
    elif argv[0] == "coverage":
        print(json.dumps(reg.coverage(), indent=1))
    elif argv[0] == "backlog":
        rows = reg.db.execute("SELECT priority, status, category, title FROM backlog "
                              "ORDER BY priority, id")  # fmt: skip
        for r in rows:
            print(f"{r['priority']} {r['status']:<11} {r['category']:<22} {r['title']}")


if __name__ == "__main__":
    main(sys.argv[1:])
