"""Study (2026-11-19, D194): the equations of the papers Flash works with, read correctly, and the
ideas behind them, on demand and kept for every later window.

The user's requirement: Flash does not memorise 2,000+ documents; it looks for the papers an idea
needs, goes back to them and between them as the idea develops, and over many iterations goes
through the library. What matters is that the equations are right and that their explanation
(what the equation means, every symbol, its assumptions, the idea that produced it) is right.

1. **Requests.** Flash (``study`` in a window) or the operator queues a document, or some of its
   pages, with the reason; pages default to those the index flags as holding an equation. The
   queue is ordered by priority (relevance: requested for an initiative's work first), then age.
2. **Reading block** (``run_block``; the 27B pool stopped: the readers need the GPU). Every page is
   transcribed from the page *image* (never from pdftotext, ADR-026) by every reader of
   ``models.PAGE_READERS``, concurrently on their own servers. D195 (2026-11-20, after the D194
   test missed its criterion): ``math_store.reconcile`` counts only this block's readings and only
   agreement between readers of DIFFERENT model families (``models.READER_FAMILIES``); agreement
   inside one family is ``same_family``, a rival reading makes an agreed equation ``disputed``.
   The single-model page check is no longer run (precision 0.50, ADR-032 addendum; the D194 test
   rejected 5 correct equations of 9). Nothing is promoted silently: the status travels with the
   equation, and only ``math_store.AUTHORITATIVE`` (cross-family agreement) is a reference.
3. **Explanation** (in a window, by Flash): ``read_page`` shows the page as transcribed, every
   equation with its id and status, and the explanations already written; Flash reads the passages
   that define the symbols (neighbouring pages included) and records, per equation, its meaning,
   every symbol, assumptions, the idea behind it, limitations, and verified citations
   (``explain``). Refused for a rejected or disputed equation (the readers disagree: some reading
   is wrong); an explanation of any other uncertain equation is stored as PROVISIONAL.
4. **Kept**: requests, transcriptions, equations and explanations persist; a later window reads them
   again (``read_page``, ``search_equations``) instead of re-deriving them.
"""

import json
import time

from ..math_store import AUTHORITATIVE
from .store import StrategyStore

STUDY_VERSION = "study-2026-11-20"  # D195 readings; D194 ones stay as recorded
MAX_PAGES_PER_REQUEST = 40
MAX_VERIFY_PER_PAGE = 16
EXPLAINED_STATES = ("queued", "extracting", "extracted", "explained", "failed")
GOOD = AUTHORITATIVE  # D195: cross-family agreement only

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS study_requests(doc_id TEXT NOT NULL, page INTEGER NOT NULL,
 why TEXT NOT NULL, requested_by TEXT NOT NULL, priority INTEGER NOT NULL,
 status TEXT NOT NULL CHECK(status IN ({",".join(f"'{s}'" for s in EXPLAINED_STATES)})),
 detail TEXT, created REAL, updated REAL, PRIMARY KEY(doc_id, page));
CREATE TABLE IF NOT EXISTS equation_notes(eq_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL,
 page INTEGER NOT NULL, latex TEXT NOT NULL, eq_status TEXT NOT NULL, meaning TEXT NOT NULL,
 symbols TEXT NOT NULL, assumptions TEXT, idea TEXT NOT NULL, limitations TEXT,
 sources TEXT NOT NULL, written_by TEXT NOT NULL, created REAL);
"""
# D197 (2026-11-20, the user's directive section 5): an explanation also states how the equation
# relates to the surrounding equations, where it could apply in the platform, and how a use of
# it would be verified. Columns added to stores created before.
NOTE_EXTRA = ("relations", "applicability", "verification")
NOTE_REQUIRED = ("assumptions", "limitations", *NOTE_EXTRA)  # D203: at least 15 characters each


class Study:
    def __init__(self, store: StrategyStore | None = None, math=None, library=None):
        self.store = store or StrategyStore()
        self.db = self.store.db
        self.db.executescript(SCHEMA)
        have = {r["name"] for r in self.db.execute("PRAGMA table_info(equation_notes)")}
        for col in NOTE_EXTRA:
            if col not in have:
                self.db.execute(f"ALTER TABLE equation_notes ADD COLUMN {col} TEXT")
        self._math, self._library = math, library

    @property
    def math(self):
        if self._math is None:
            from ..math_store import MathStore

            self._math = MathStore()
        return self._math

    @property
    def library(self):
        if self._library is None:
            from ..library_catalog import Library
            from ..semantic import LIBRARY_DB

            self._library = Library(LIBRARY_DB)
        return self._library

    # ---- requests

    @staticmethod
    def math_pages(doc_id) -> list[int]:
        """Pages the index flags as holding an equation (the default for a request)."""
        import sqlite3

        from ..semantic import SEMANTIC_DB

        con = sqlite3.connect(f"file:{SEMANTIC_DB}?mode=ro", uri=True)
        try:
            return [r[0] for r in con.execute("SELECT DISTINCT page FROM passages WHERE "
                                              "doc_id=? AND has_equation=1 ORDER BY page",
                                              (doc_id,))]  # fmt: skip
        finally:
            con.close()

    def request(self, doc_id, pages=None, why="", by="operator", priority=1) -> dict:
        if len(str(why).strip()) < 10:
            raise ValueError("a study request says why (the idea or work it serves)")
        pages = sorted({int(p) for p in pages}) if pages else self.math_pages(doc_id)
        if not pages:
            raise ValueError(f"document {doc_id[:10]} has no page flagged with an equation; "
                             "name the pages")  # fmt: skip
        pages = pages[:MAX_PAGES_PER_REQUEST]
        now, added, known = time.time(), [], []
        with self.store.tx():
            for p in pages:
                row = self.db.execute("SELECT status, priority FROM study_requests WHERE "
                                      "doc_id=? AND page=?", (doc_id, p)).fetchone()
                if row is None:
                    self.db.execute("INSERT INTO study_requests VALUES (?,?,?,?,?,?,?,?,?)",
                                    (doc_id, p, why, by, int(priority), "queued", "", now, now))
                    added.append(p)
                else:
                    known.append((p, row["status"]))
                    if int(priority) > row["priority"]:
                        self.db.execute("UPDATE study_requests SET priority=?, updated=? WHERE "
                                        "doc_id=? AND page=?", (int(priority), now, doc_id, p))
            self.store._event("study_request", doc_id, pages=added, by=by, why=why[:200])
        return {"queued": added, "already": known}

    def queue(self, status="queued", limit=50) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM study_requests WHERE status=? ORDER BY priority DESC, created, doc_id, "
            "page LIMIT ?", (status, limit))]  # fmt: skip

    def set_status(self, doc_id, page, status, detail=""):
        if status not in EXPLAINED_STATES:
            raise ValueError(status)
        self.db.execute("UPDATE study_requests SET status=?, detail=?, updated=? WHERE doc_id=? "
                        "AND page=?", (status, str(detail)[:500], time.time(), doc_id, page))

    # ---- reading (extraction): readers is {method label: callable(pdf, page) -> (text, record)}

    def extract_page(self, doc_id, page, readers, verifier=None) -> dict:
        """Transcribe one page with every reader (concurrently: each has its own server) and
        reconcile this block's readings by family (D195). ``verifier(pdf, page, latex) ->
        (faithful, note)``, when given, page-checks the single-source equations; its verdicts
        are recorded but never authoritative."""
        from concurrent.futures import ThreadPoolExecutor

        pdf = self.library.source_path(doc_id)
        self.set_status(doc_id, page, "extracting")
        records = {}

        def one(item):
            label, read = item
            t0 = time.monotonic()
            text, record = read(pdf, page)
            return label, text, record, round(time.monotonic() - t0, 1)

        with ThreadPoolExecutor(max(1, len(readers))) as pool:
            results = list(pool.map(one, readers.items()))
        for label, text, record, seconds in results:
            self.math.ingest_page(doc_id, page, label, STUDY_VERSION, text,
                                  bool(record.get("uncertain")))  # fmt: skip
            records[label] = {"uncertain": bool(record.get("uncertain")), "seconds": seconds}
        counts = self.math.reconcile(doc_id, page,
                                     methods=[f"{lab}@{STUDY_VERSION}" for lab in readers])
        checked = {"verified_page": 0, "rejected": 0}
        if verifier is not None:
            single = [e for e in self.equations(doc_id, page) if e["status"] == "single_source"]
            for e in single[:MAX_VERIFY_PER_PAGE]:
                faithful, note = verifier(pdf, page, e["latex"])
                self.math.record_verification(e["id"], bool(faithful), str(note)[:1500])
                checked["verified_page" if faithful else "rejected"] += 1
        summary = {"counts": counts, "checked": checked, "readers": records}
        self.set_status(doc_id, page, "extracted", json.dumps(summary)[:500])
        return summary

    def equations(self, doc_id, page) -> list[dict]:
        return [dict(r) for r in self.math.db.execute(
            "SELECT id, latex, status, note FROM equations WHERE doc_id=? AND page=? ORDER BY "
            "rowid", (doc_id, page))]  # fmt: skip

    def transcription(self, doc_id, page) -> str:
        """The page as the first reader transcribed it (its prose and layout give the context
        of the equations; the equations themselves come from ``equations``): this study
        version's reading first, then an earlier one."""
        from .. import models

        label = models.PAGE_READERS[0][1]
        row = next(iter(self.math.db.execute(
            "SELECT content FROM page_extractions WHERE doc_id=? AND page=? AND method=? ORDER BY "
            "version=? DESC, created DESC LIMIT 1", (doc_id, page, label, STUDY_VERSION))),
            None)  # fmt: skip
        return row["content"] if row else ""

    # ---- explanation (written by Flash)

    def notes(self, doc_id=None, page=None) -> list[dict]:
        where, args = "1", ()
        if doc_id is not None:
            where, args = "doc_id=? AND page=?", (doc_id, page)
        out = []
        for r in self.db.execute(f"SELECT * FROM equation_notes WHERE {where} ORDER BY created",
                                 args):  # fmt: skip
            row = dict(r)
            row["symbols"], row["sources"] = json.loads(row["symbols"]), json.loads(row["sources"])
            out.append(row)
        return out

    def explain(self, doc_id, page, note: dict, citations: list, by: str) -> dict:
        """Record one equation's explanation. Refused for an equation not on the page or
        rejected by the page check, or without meaning, symbols and idea."""
        eqs = {e["id"]: e for e in self.equations(doc_id, page)}
        eq = eqs.get(str(note.get("equation_id", "")))
        if eq is None:
            raise ValueError(f"no equation {note.get('equation_id')!r} on this page (ids are in "
                             "read_page)")  # fmt: skip
        if eq["status"] == "rejected":
            raise PermissionError("this transcription was rejected by the page check: explain "
                                  "the equation as printed only after a correct transcription")
        if eq["status"] == "disputed":
            raise PermissionError("the readers disagree on this equation (a rival reading is "
                                  "recorded): some reading is wrong, so it cannot be explained "
                                  "until the transcription is settled")
        symbols = note.get("symbols")
        if not isinstance(symbols, dict) or not symbols:
            raise ValueError("symbols: every symbol of the equation with its meaning")
        for k in ("meaning", "idea"):
            if len(str(note.get(k, "")).strip()) < 30:
                raise ValueError(f"{k}: at least a sentence")
        # D203 (live, window 20261120T025940-ope): assumptions and limitations were optional and
        # five explanations in a row omitted limitations; all eight points are required
        missing = [k for k in NOTE_REQUIRED if len(str(note.get(k, "")).strip()) < 15]
        if missing:
            raise ValueError(f"{', '.join(missing)} missing: assumptions (what must hold for it), "
                             "limitations (where it fails or is approximate), relations (how it "
                             "connects to the equations around it), applicability (where it could "
                             "serve this platform, or why it does not) and verification (how a "
                             "use of it would be checked, e.g. a numerical reference or a limit "
                             "case); where the paper states none, say so")  # fmt: skip
        row = {"eq_id": eq["id"], "doc_id": doc_id, "page": page, "latex": eq["latex"],
               "eq_status": eq["status"], "meaning": str(note["meaning"])[:3000],
               "symbols": json.dumps(symbols)[:6000],
               "assumptions": str(note.get("assumptions", ""))[:2000],
               "idea": str(note["idea"])[:3000],
               "limitations": str(note.get("limitations", ""))[:2000],
               "sources": json.dumps(citations, default=str)[:6000], "written_by": by,
               "created": time.time(), **{k: str(note[k])[:2000] for k in NOTE_EXTRA}}
        with self.store.tx():
            self.db.execute(f"INSERT OR REPLACE INTO equation_notes({','.join(row)}) VALUES "
                            f"({','.join('?' * len(row))})", tuple(row.values()))  # fmt: skip
            self.store._event("equation_note", eq["id"], doc=doc_id, page=page, by=by,
                              eq_status=eq["status"])  # fmt: skip
        open_eqs = [e for e in eqs.values() if e["status"] not in ("rejected", "disputed")]
        written = {n["eq_id"] for n in self.notes(doc_id, page)}
        if open_eqs and all(e["id"] in written for e in open_eqs):
            self.set_status(doc_id, page, "explained")
        return {"equation": eq["id"], "status": eq["status"],
                "remaining": [e["id"] for e in open_eqs if e["id"] not in written]}

    def render_page(self, doc_id, page, limit=5000) -> str:
        eqs = self.equations(doc_id, page)
        if not eqs and not self.transcription(doc_id, page):
            return ""
        notes = {n["eq_id"]: n for n in self.notes(doc_id, page)}
        from ..math_store import STATUS_LABELS as labels

        lines = [f"PAGE {page} of document {doc_id[:10]} (transcribed from the page image)",
                 self.transcription(doc_id, page)[:1200] + " ...", "",
                 "EQUATIONS ON THIS PAGE (rejected ones omitted):"]
        for e in eqs:
            if e["status"] == "rejected":
                continue
            lines.append(f"- [{e['id']}] {labels.get(e['status'], e['status'])}: $${e['latex']}$$")
            if e["status"] == "disputed" and e.get("note"):
                rivals = json.loads(e["note"]).get("rivals", [])
                lines.append("  rival reading(s): " + "; ".join(
                    f"{r['reader'].split('@')[0]}: {r['reading'][:160]}" for r in rivals[:2]))
            n = notes.get(e["id"])
            if n:
                lines.append(f"  explained by {n['written_by'][:40]}: {n['meaning'][:300]}")
                if n["eq_status"] != e["status"] and e["status"] not in GOOD:
                    lines.append(f"  (written when this reading was {n['eq_status']}; it is now "
                                 f"{e['status']}: the explanation is provisional)")
        orphans = [n for k, n in notes.items() if k not in {e["id"] for e in eqs}]
        if orphans:  # D195: re-reading changed the page's equations; the explanation stays kept
            lines.append("EXPLANATIONS OF READINGS NO LONGER ON THIS PAGE (the readers now give "
                         "other readings; check before relying on them):")
            lines += [f"- [{n['eq_id']}] $${n['latex'][:200]}$$" for n in orphans]
        return "\n".join(lines)[:limit]


def run_block(seconds=3600, limit=40, study: Study | None = None, page_check=False) -> dict:
    """One reading block: every reader of ``models.PAGE_READERS`` on its own server of a guarded
    vision pool (the 27B development pool must be stopped), queued pages by priority until time
    or ``limit``. D195: no single-model page check unless ``page_check`` (its verdicts are never
    authoritative); each page's wall time and each reader's time are recorded."""
    from .. import models
    from ..page_vision import render_page, transcribe_olmocr, transcribe_page, verify
    from ..pool_runtime import KEY_FILE, PoolRuntime, ServerSpec

    study = study or Study()
    started = time.monotonic()
    specs = [ServerSpec(f"r{i}", model, parallel=1, ctx_per_slot=16384, vision=True)
             for i, (model, _label) in enumerate(models.PAGE_READERS)]  # fmt: skip
    done = []
    with PoolRuntime(specs, deadline=max(600, int(seconds) + 900)) as pool:
        key = KEY_FILE.read_text().strip()
        bases = {label: pool.endpoint(f"r{i}")
                 for i, (_m, label) in enumerate(models.PAGE_READERS)}  # fmt: skip

        def reader(label):
            base = bases[label]
            if label.startswith("olmocr"):
                return lambda pdf, page: transcribe_olmocr(base, key, pdf, page)
            return lambda pdf, page: transcribe_page(base, key, pdf, page)

        verifier = None
        if page_check:
            verifier_base = next(pool.endpoint(f"r{i}") for i, (m, _l) in
                                 enumerate(models.PAGE_READERS) if m == models.PAGE_VERIFIER)

            def verifier(pdf, page, latex):
                r = verify(verifier_base, key, render_page(pdf, page), f"$${latex}$$")
                parsed = r.get("parsed") or {}
                return bool(parsed.get("faithful")), json.dumps(parsed.get("discrepancies") or
                                                                r["content"][:600])

        readers = {label: reader(label) for _m, label in models.PAGE_READERS}
        for item in study.queue(limit=limit):
            if time.monotonic() - started > seconds:
                break
            t0 = time.monotonic()
            try:
                summary = study.extract_page(item["doc_id"], item["page"], readers, verifier)
            except Exception as exc:  # noqa: BLE001 - one page never ends the block
                study.set_status(item["doc_id"], item["page"], "failed",
                                 f"{type(exc).__name__}: {exc}")  # fmt: skip
                summary = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            done.append({"doc": item["doc_id"], "page": item["page"],
                         "seconds": round(time.monotonic() - t0, 1), **summary})
        status = pool.status()
    return {"pages": len(done), "seconds": round(time.monotonic() - started),
            "readers": [label for _m, label in models.PAGE_READERS],
            "memory": {k: status.get(k) for k in ("predicted_GiB", "min_available_GiB",
                                                   "max_swap_growth_GiB") if k in status},
            "results": done}
