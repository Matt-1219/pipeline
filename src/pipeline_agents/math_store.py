"""Equation-aware extraction store (Q5, 2026-11-03).

Measured on 99 hand-verified equations (`evidence/math-fidelity-1`):
- `pdftotext` (the catalog text) flattens structure: 5/99 exact;
- Docling formula enrichment: 45/99 exact;
- page vision with qwen3.8:27b (pinned projector): 75/99 exact, mostly accent errors;
- **when two independent extractors give the identical canonical equation, it was
  correct 37/37 times.**

So equations carry an explicit status:
- **agreed:** identical canonical form from two independent methods on the same page;
- **single_source:** one method only, or the methods disagree; it must be checked
  against the original page before use (`page_vision.verify`);
- **verified_page:** checked against the page image by a recorded verification;
- **rejected:** a recorded verification found it unfaithful.

Every record keeps document identity (SHA-256), page number, method, extraction
version and the original representations. The original page stays authoritative:
`Library.source_path(doc_id)` plus the page number reproduces it.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import apsw

from .config import HOME
from .math_fidelity import _align, canon_tokens, math_segments

ROOT = HOME
MATH_DB = ROOT / "runs" / "library" / "math.db"
MIN_TOKENS = 4  # shorter segments (a lone symbol) are not equations
MIN_CONTAINED = 8  # containment-based agreement needs a substantial segment
# D202 (2026-11-20): a contained segment counts only as one of the equations a reader wrote in a
# block (Docling's "a > b , \quad c = d"): separated from the rest by these canonical tokens (or
# the block's ends). Not the first line of a multi-line equation, nor an inline part of a longer
# one (the D195 repeat's false acceptances G2, K5 and four fragments).
SEPARATORS = (",", ";")


def contained_as_equation(probe: str, block: str) -> bool:
    """Whether the padded canonical ``probe`` occurs in ``block`` between separators."""
    start = block.find(probe)
    while start >= 0:
        before = block[:start].split()[-1:]
        after = block[start + len(probe):].split()[:1]
        if all(t in SEPARATORS for t in before + after):
            return True
        start = block.find(probe, start + 1)
    return False

# D195 (2026-11-20). Statuses, and the only one that may serve as a mathematical reference:
# - agreed: the identical canonical equation from readers of two DIFFERENT model families
#   (models.READER_FAMILIES), structurally valid, and no reader that did not give it read the
#   same equation differently;
# - same_family: agreement only between readers of one family (they share errors: D194 test);
# - disputed: two families agree, but a reader that did not give it gave a near variant of the
#   same equation (a rival reading: some reader is wrong, and agreement is not proof);
# - single_source: one family only;
# - verified_page / rejected: a single model's page check (precision 0.50, ADR-032 addendum):
#   recorded, never authoritative; rejected ones are hidden.
STATUSES = ("agreed", "same_family", "disputed", "single_source", "verified_page", "rejected")
AUTHORITATIVE = ("agreed",)
STATUS_LABELS = {
    "agreed": "AGREED by readers of two model families (consistent readings, not proof)",
    "same_family": "UNCERTAIN: agreed only by readers of one model family (they share errors)",
    "disputed": "UNCERTAIN: the readers disagree on this equation (read the original page)",
    "single_source": "UNCERTAIN: one reader family only",
    "verified_page": "UNCERTAIN: one model's page check only (measured precision 0.50)",
    "rejected": "REJECTED by a page check (do not use)",
}
RIVAL_DISTANCE = 0.25  # a rival reading differs from the equation in at most 25% of its tokens
_STATUS_SQL = ",".join(f"'{s}'" for s in STATUSES)

EQUATIONS_COLUMNS = f"""(id TEXT PRIMARY KEY, doc_id TEXT NOT NULL,
 page INTEGER NOT NULL, latex TEXT NOT NULL, canonical TEXT NOT NULL, sources TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ({_STATUS_SQL})), note TEXT, created REAL NOT NULL)"""

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS page_extractions(doc_id TEXT NOT NULL, page INTEGER NOT NULL,
 method TEXT NOT NULL, version TEXT NOT NULL, content TEXT NOT NULL, uncertain INTEGER NOT NULL,
 created REAL NOT NULL, PRIMARY KEY(doc_id, page, method, version));
CREATE TABLE IF NOT EXISTS equations{EQUATIONS_COLUMNS};
CREATE INDEX IF NOT EXISTS equations_page ON equations(doc_id, page);
CREATE TABLE IF NOT EXISTS eq_grams(gram TEXT NOT NULL, eq_id TEXT NOT NULL,
 PRIMARY KEY(gram, eq_id));
"""


def grams(tokens, n=3):
    return {" ".join(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


class MathStore:
    def __init__(self, path: Path = MATH_DB):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = apsw.Connection(str(path))
        self.db.set_busy_timeout(5000)
        self.db.set_row_trace(
            lambda c, row: dict(zip([x[0] for x in c.get_description()], row, strict=True))
        )
        list(self.db.execute("PRAGMA journal_mode=WAL"))
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(SCHEMA)
        self._migrate()

    def ingest_page(self, doc_id, page, method, version, content, uncertain=False):
        with self.db:
            self.db.execute(
                "INSERT INTO page_extractions VALUES(?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET "
                "content=excluded.content, uncertain=excluded.uncertain, created=excluded.created",
                (doc_id, page, method, version, content, int(bool(uncertain)), time.time()),
            )  # fmt: skip

    def _migrate(self):
        """D195: widen the status CHECK of a store created before it (SQLite cannot alter a
        CHECK: the table is rebuilt in one transaction, rows and ids unchanged)."""
        sql = next(iter(self.db.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='equations'")),
            {}).get("sql", "")  # fmt: skip
        if not sql or "'disputed'" in sql:
            return
        with self.db:
            self.db.execute(f"CREATE TABLE equations_d195{EQUATIONS_COLUMNS}")
            self.db.execute("INSERT INTO equations_d195 SELECT * FROM equations")
            self.db.execute("DROP TABLE equations")
            self.db.execute("ALTER TABLE equations_d195 RENAME TO equations")
            self.db.execute("CREATE INDEX IF NOT EXISTS equations_page ON equations(doc_id, page)")

    def reconcile(self, doc_id, page, methods=None, families=None):
        """Rebuild the page's equations from the ingested readings (D195).

        ``methods``: the ``method@version`` labels (or bare method labels) to count; default
        every reading of the page. ``families``: method label -> model family (default
        ``models.READER_FAMILIES``). An equation is ``agreed`` only when readers of two
        different families give it (identically, or a >= 8-token segment contained in the
        other's segment), its LaTeX is structurally valid, and no reader that did not give it
        read it differently (a rival within RIVAL_DISTANCE: ``disputed``). Agreement inside
        one family is ``same_family``. Earlier page checks are kept as recorded."""
        if families is None:
            from .models import READER_FAMILIES as families
        rows = list(self.db.execute(
            "SELECT method, version, content, uncertain FROM page_extractions "
            "WHERE doc_id=? AND page=?", (doc_id, page)))  # fmt: skip
        if methods is not None:
            wanted = set(methods)
            rows = [r for r in rows if r["method"] in wanted
                    or f"{r['method']}@{r['version']}" in wanted]  # fmt: skip
        found = {}  # canonical -> {"latex": first seen, "sources": {...}}
        segs_of = {}  # reading label -> canonical keys of its segments (padded)
        for r in rows:
            label = f"{r['method']}@{r['version']}"
            for seg in math_segments(r["content"]):
                toks = canon_tokens(seg)
                if len(toks) < MIN_TOKENS:
                    continue
                key = " ".join(toks)
                entry = found.setdefault(key, {"latex": seg.strip(), "sources": {}})
                entry["sources"][label] = {"uncertain_page": bool(r["uncertain"]),
                                           "family": families.get(r["method"])}  # fmt: skip
                segs_of.setdefault(label, []).append(f" {key} ")

        def gives(label, key):
            probe = f" {key} "
            return any(probe == x or (len(key.split()) >= MIN_CONTAINED
                                      and contained_as_equation(probe, x))
                       for x in segs_of.get(label, ()))  # fmt: skip

        kept = {r["canonical"]: r for r in self.db.execute(
            "SELECT canonical, status, note FROM equations WHERE doc_id=? AND page=? AND status "
            "IN ('verified_page','rejected')", (doc_id, page))}  # fmt: skip
        with self.db:
            stale = [r["id"] for r in self.db.execute(
                "SELECT id FROM equations WHERE doc_id=? AND page=?", (doc_id, page))]  # fmt: skip
            for eid in stale:
                self.db.execute("DELETE FROM eq_grams WHERE eq_id=?", (eid,))
            self.db.execute("DELETE FROM equations WHERE doc_id=? AND page=? AND status NOT IN "
                            "('verified_page','rejected')", (doc_id, page))  # fmt: skip
            if methods is not None:
                # D195 (found 2026-11-20 00:50 in the repeat's first page): page checks of
                # readings that are not counted (an earlier block's) are not kept either
                for key in [k for k in kept if k not in found]:
                    self.db.execute("DELETE FROM equations WHERE doc_id=? AND page=? AND "
                                    "canonical=?", (doc_id, page, key))  # fmt: skip
                    del kept[key]
            counts = {s: 0 for s in ("agreed", "same_family", "disputed", "single_source")}
            for key, e in found.items():
                givers = {lab for lab in segs_of if gives(lab, key)}
                fams = {families.get(lab.split("@")[0]) for lab in givers} - {None}
                note = None
                if len(fams) >= 2:
                    rivals = rival_readings(key, {lab: segs_of[lab] for lab in segs_of
                                                  if lab not in givers})  # fmt: skip
                    problems = structure_problems(e["latex"])
                    status = "disputed" if rivals else ("single_source" if problems else "agreed")
                    if rivals:
                        note = json.dumps({"rivals": rivals})[:1500]
                    elif problems:
                        note = json.dumps({"structure": problems})
                else:
                    status = "same_family" if len(givers) >= 2 else "single_source"
                sources = {lab: e["sources"].get(lab, {"contained": True,
                                                       "family": families.get(lab.split("@")[0])})
                           for lab in sorted(givers)}  # fmt: skip
                eid = hashlib.sha256(f"{doc_id}:{page}:{key}".encode()).hexdigest()[:24]
                if key in kept and len(fams) >= 2:
                    # D195: a single model's page check never outweighs readers of two families
                    # (either way); its verdict stays in the note
                    self.db.execute("UPDATE equations SET status=?, sources=?, note=? WHERE id=?",
                                    (status, json.dumps(sources), json.dumps(
                                        {"page_check": kept[key]["status"],
                                         "page_check_note": str(kept[key]["note"] or "")[:600],
                                         **json.loads(note or "{}")}), eid))  # fmt: skip
                    counts[status] += 1
                elif key not in kept:
                    self.db.execute(
                        "INSERT INTO equations VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                        (eid, doc_id, page, e["latex"], key, json.dumps(sources), status,
                         note, time.time()),
                    )  # fmt: skip
                    counts[status] += 1
                for g in grams(key.split()):
                    self.db.execute("INSERT INTO eq_grams VALUES(?,?) ON CONFLICT DO NOTHING",
                                    (g, eid))  # fmt: skip
        return counts

    def record_verification(self, eq_id, faithful: bool, note: str):
        with self.db:
            self.db.execute("UPDATE equations SET status=?, note=? WHERE id=?",
                            ("verified_page" if faithful else "rejected", note, eq_id))  # fmt: skip

    def search_equations(self, latex_query, k=10,
                         statuses=("agreed", "verified_page", "single_source")):
        """Equations sharing canonical token trigrams with a LaTeX query, ranked by
        overlap. Results carry their status, so callers can refuse uncertain ones."""
        q = grams(canon_tokens(latex_query))
        if not q:
            return []
        marks = ",".join("?" * len(q))
        st = ",".join("?" * len(statuses))
        rows = self.db.execute(
            f"SELECT e.*, COUNT(*) AS hits FROM eq_grams g JOIN equations e ON e.id=g.eq_id "
            f"WHERE g.gram IN ({marks}) AND e.status IN ({st}) GROUP BY e.id "
            f"ORDER BY hits DESC LIMIT ?", (*q, *statuses, k))  # fmt: skip
        return [{**r, "overlap": round(r["hits"] / len(q), 3)} for r in rows]

    def summary(self):
        return {r["status"]: r["n"] for r in self.db.execute(
            "SELECT status, COUNT(*) n FROM equations GROUP BY status")}  # fmt: skip


def structure_problems(latex) -> list[str]:
    """Why a LaTeX segment is not well formed (unbalanced braces, \\left/\\right or
    environments); empty when it is. A malformed segment is never agreed (D195)."""
    import re

    body = re.sub(r"\\[{}]", "", latex or "")  # escaped braces \{ \} are glyphs
    out, depth = [], 0
    for ch in body:
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth < 0:
            break
    if depth != 0:
        out.append("unbalanced braces")
    if len(re.findall(r"\\left(?![a-zA-Z])", body)) != len(re.findall(r"\\right(?![a-zA-Z])",
                                                                     body)):  # fmt: skip
        out.append("unbalanced \\left/\\right")
    if len(re.findall(r"\\begin\{", body)) != len(re.findall(r"\\end\{", body)):
        out.append("unbalanced environments")
    return out


def rival_readings(key, others) -> list[dict]:
    """Readings of the same equation that differ from it: for each reading label in ``others``
    (readers that did not give ``key``), its segment that best contains a near copy of ``key``
    (semi-global distance at most RIVAL_DISTANCE of its tokens, but not zero)."""
    toks = key.split()
    out = []
    for label, segs in others.items():
        best = None
        for seg in segs:
            d, a, b = _align(toks, seg.split(), free=())
            if 0 < d <= RIVAL_DISTANCE * len(toks) and (best is None or d < best[0]):
                best = (d, " ".join(seg.split()[a:b]))
        if best is not None:
            out.append({"reader": label, "distance": best[0], "reading": best[1][:400]})
    return out


def main(argv):
    """math_store ingest DOC PAGE METHOD VERSION FILE [uncertain] | reconcile DOC PAGE |
    search LATEX | summary"""
    store = MathStore()
    if argv[0] == "ingest":
        store.ingest_page(argv[1], int(argv[2]), argv[3], argv[4], Path(argv[5]).read_text(),
                          len(argv) > 6 and argv[6] == "uncertain")  # fmt: skip
    elif argv[0] == "reconcile":
        print(json.dumps(store.reconcile(argv[1], int(argv[2]))))
    elif argv[0] == "search":
        for r in store.search_equations(argv[1]):
            print(json.dumps({k: r[k] for k in ("doc_id", "page", "status", "overlap", "latex")}))
    elif argv[0] == "summary":
        print(json.dumps(store.summary()))


if __name__ == "__main__":
    main(sys.argv[1:])
