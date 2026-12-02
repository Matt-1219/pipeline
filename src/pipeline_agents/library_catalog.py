"""Research library catalog, extraction, FTS5 retrieval and coverage ledger (M5 / D1).

This is a separate permanent database (`library.db`), deterministic and model-free:
- **Catalog.** Documents keyed by the SHA-256 of their source, built from the
  read-only inventory. Exact duplicates are linked to the first path.
- **Extraction.** `pdftotext -layout`, one page at a time, in subprocesses limited in
  memory and CPU (PDFs are untrusted input). Text and Markdown files are read
  directly. A job ledger with bounded attempts lets a killed batch resume.
- **Spans.** Page-level and paragraph-level, with their page numbers, indexed by an
  FTS5 BM25 table.
- **Coverage.** Computed only from platform-recorded `reading_events`, written when
  the platform places a span into a model prompt, never from model claims:
  catalogued → extracted → indexed → triaged → reviewed.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import apsw

from .config import CONFIG, resolve
from .library_inventory import _run

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(
 id TEXT PRIMARY KEY, path TEXT NOT NULL, category TEXT, media_type TEXT, bytes INTEGER,
 pages INTEGER, title TEXT, author TEXT, created TEXT, text_layer INTEGER, duplicate_of TEXT,
 status TEXT NOT NULL CHECK(status IN ('catalogued','extracted','failed','skipped')),
 attempts INTEGER NOT NULL DEFAULT 0, error TEXT, text_sha TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS spans(
 id INTEGER PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES documents(id),
 kind TEXT NOT NULL CHECK(kind IN ('page','paragraph')), page INTEGER NOT NULL,
 ordinal INTEGER NOT NULL, text TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS spans_fts USING fts5(text, content='spans', content_rowid='id');
CREATE TABLE IF NOT EXISTS reading_events(
 id INTEGER PRIMARY KEY, session TEXT NOT NULL, doc_id TEXT NOT NULL, span_id INTEGER NOT NULL,
 purpose TEXT NOT NULL CHECK(purpose IN ('triage','review','verification')), at REAL NOT NULL);
"""
MAX_ATTEMPTS = 3
EXTRACTABLE = ("application/pdf", "text/plain", "application/x-ipynb+json")
NOTEBOOK = "application/x-ipynb+json"  # D172: notebooks are cell sources, one page per cell
# The default library root (``paths.research_library``); documents.root is NULL for its
# documents. Empty when no research library is configured.
_LIB = CONFIG["paths"]["research_library"]
LEGACY_ROOT = resolve(_LIB) if _LIB else None


def notebook_pages(path: Path, max_cells=400) -> list[str]:
    """A Jupyter notebook's cell sources (markdown and code; never outputs), one page per
    cell, each headed by its kind. Untrusted input: only parsed as JSON."""
    data = json.loads(Path(path).read_text(errors="replace"))
    pages = []
    for cell in (data.get("cells") or [])[:max_cells]:
        source = cell.get("source") or ""
        text = "".join(source) if isinstance(source, list) else str(source)
        if text.strip():
            pages.append(f"[{cell.get('cell_type', 'cell')} cell]\n\n{text}")
    return pages


class Library:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = apsw.Connection(str(path))
        self.db.set_busy_timeout(5000)
        self.db.set_row_trace(
            lambda c, row: dict(zip([x[0] for x in c.get_description()], row, strict=True))
        )
        list(self.db.execute("PRAGMA journal_mode=WAL"))  # returns a row: consume it
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(SCHEMA)
        # 2026-11-03: documents first catalogued from a later library tree record that
        # tree's root; NULL means the original root (LEGACY_ROOT). Additive migration.
        columns = {r["name"] for r in self.db.execute("PRAGMA table_info(documents)")}
        if "root" not in columns:
            self.db.execute("ALTER TABLE documents ADD COLUMN root TEXT")

    def source_path(self, doc_id: str) -> Path:
        """Absolute path of a catalogued document's original (read-only) source file."""
        row = self.db.execute("SELECT path, root FROM documents WHERE id=?", (doc_id,)).fetchone()
        if row is None:
            raise KeyError(doc_id)
        return Path(row["root"] or LEGACY_ROOT) / row["path"]

    def catalog(self, inventory_jsonl: Path, source_root: Path):
        """Add new documents (by SHA-256) from an inventory of `source_root`. Documents
        already catalogued keep their original path and root; a later tree records its
        root on the documents it adds."""
        root = None if Path(source_root).resolve() == LEGACY_ROOT else str(Path(source_root))
        added = 0
        with self.db:
            for line in inventory_jsonl.read_text().splitlines():
                r = json.loads(line)
                if root is not None:  # a later tree is rooted at its topic folders
                    r["category"] = r["path"].split("/", 1)[0]
                first = self.db.execute(
                    "SELECT id, path FROM documents WHERE id=?", (r["sha256"],)
                ).fetchone()
                if first:
                    if first["path"] != r["path"]:
                        self.db.execute(
                            "INSERT OR IGNORE INTO documents(id,path,category,media_type,bytes,"
                            "duplicate_of,status,updated,root) VALUES(?,?,?,?,?,?,'skipped',?,?)",
                            (f"dup:{r['sha256']}:{r['path']}", r["path"], r["category"],
                             r["media_type"], r["bytes"], r["sha256"], time.time(), root),
                        )  # fmt: skip
                    continue
                status = "catalogued" if r["media_type"] in EXTRACTABLE else "skipped"
                self.db.execute(
                    "INSERT INTO documents(id,path,category,media_type,bytes,pages,title,author,"
                    "created,text_layer,status,updated,root) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (r["sha256"], r["path"], r["category"], r["media_type"], r["bytes"],
                     r.get("pages"), r.get("title"), r.get("author"), r.get("creationdate"),
                     int(bool(r.get("text_layer"))), status, time.time(), root),
                )  # fmt: skip
                added += 1
        self.source_root = source_root
        return added

    def _pages(self, path: Path, media_type: str):
        if media_type == "text/plain":
            return path.read_text(errors="replace").split("\f")
        if media_type == NOTEBOOK:
            return notebook_pages(path)
        code, out, err = _run(["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"])
        if code != 0:
            raise RuntimeError(f"pdftotext failed: {(err or 'timeout')[:200]}")
        return out.split("\f")

    def extract_pending(self, source_root: Path, limit=None, deadline=None):
        """Bounded, resumable extraction batch; one transaction per document."""
        done = failed = 0
        rows = list(self.db.execute(
            "SELECT id, path, root, media_type, attempts FROM documents WHERE status='catalogued' "
            "AND attempts < ? ORDER BY path", (MAX_ATTEMPTS,)))  # fmt: skip
        for r in rows[:limit]:
            if deadline and time.time() > deadline:
                break
            with self.db:
                self.db.execute(
                    "UPDATE documents SET attempts=attempts+1, updated=? WHERE id=?",
                    (time.time(), r["id"]),
                )
            try:
                pages = self._pages(Path(r["root"] or source_root) / r["path"], r["media_type"])
            except Exception as exc:
                state = "failed" if r["attempts"] + 1 >= MAX_ATTEMPTS else "catalogued"
                with self.db:
                    self.db.execute(
                        "UPDATE documents SET status=?, error=? WHERE id=?",
                        (state, f"{type(exc).__name__}: {exc}"[:500], r["id"]),
                    )
                failed += 1
                continue
            digest = hashlib.sha256("\f".join(pages).encode()).hexdigest()
            with self.db:
                old = [
                    x["id"]
                    for x in self.db.execute("SELECT id FROM spans WHERE doc_id=?", (r["id"],))
                ]
                for span_id in old:  # idempotent re-extraction
                    self.db.execute(
                        "INSERT INTO spans_fts(spans_fts, rowid, text) SELECT 'delete', id, text "
                        "FROM spans WHERE id=?",
                        (span_id,),
                    )
                self.db.execute("DELETE FROM spans WHERE doc_id=?", (r["id"],))
                for number, text in enumerate(pages, 1):
                    clean = text.strip()
                    if not clean:
                        continue
                    self._span(r["id"], "page", number, 0, clean)
                    paragraphs = [p.strip() for p in clean.split("\n\n") if len(p.strip()) >= 40]
                    for i, paragraph in enumerate(paragraphs, 1):
                        self._span(r["id"], "paragraph", number, i, " ".join(paragraph.split()))
                self.db.execute(
                    "UPDATE documents SET status='extracted', text_sha=?, error=NULL, updated=? "
                    "WHERE id=?",
                    (digest, time.time(), r["id"]),
                )
            done += 1
        return {"extracted": done, "failed": failed}

    def _span(self, doc_id, kind, page, ordinal, text):
        self.db.execute(
            "INSERT INTO spans(doc_id,kind,page,ordinal,text) VALUES(?,?,?,?,?)",
            (doc_id, kind, page, ordinal, text),
        )
        rowid = self.db.last_insert_rowid()
        self.db.execute("INSERT INTO spans_fts(rowid, text) VALUES(?,?)", (rowid, text))

    def search(self, query, limit=10, kind="paragraph"):
        """BM25 search over spans; every hit keeps document, page and span ids."""
        return list(self.db.execute(
            "SELECT s.id AS span_id, s.doc_id, d.path, s.page, bm25(spans_fts) AS score, "
            "snippet(spans_fts, 0, '[', ']', ' ... ', 24) AS snippet FROM spans_fts "
            "JOIN spans s ON s.id = spans_fts.rowid JOIN documents d ON d.id = s.doc_id "
            "WHERE spans_fts MATCH ? AND s.kind = ? ORDER BY score LIMIT ?",
            (query, kind, limit)))  # fmt: skip

    def record_reading(self, session, span_ids, purpose):
        """Called by the platform when it places spans into a model prompt."""
        with self.db:
            for span_id in span_ids:
                doc = self.db.execute("SELECT doc_id FROM spans WHERE id=?", (span_id,)).fetchone()
                self.db.execute(
                    "INSERT INTO reading_events(session,doc_id,span_id,purpose,at) "
                    "VALUES(?,?,?,?,?)",
                    (session, doc["doc_id"], span_id, purpose, time.time()),
                )

    def coverage(self, doc_id):
        doc = self.db.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        if doc["status"] != "extracted":
            return doc["status"]
        total = self.db.execute(
            "SELECT count(*) AS n FROM spans WHERE doc_id=? AND kind='page'", (doc_id,)
        ).fetchone()["n"]
        read = self.db.execute(
            "SELECT count(DISTINCT s.page) AS n FROM reading_events e "
            "JOIN spans s ON s.id=e.span_id "
            "WHERE e.doc_id=? AND e.purpose IN ('review','verification')",
            (doc_id,),
        ).fetchone()["n"]
        if total and read >= total:
            return "reviewed"
        triaged = self.db.execute(
            "SELECT count(*) AS n FROM reading_events WHERE doc_id=?", (doc_id,)
        ).fetchone()["n"]
        if triaged:
            return "triaged" if read == 0 else f"partially_reviewed:{read}/{total}_pages"
        return "indexed"

    def summary(self):
        q = "SELECT status, count(*) AS n FROM documents GROUP BY status"
        return {
            "documents": {r["status"]: r["n"] for r in self.db.execute(q)},
            "spans": self.db.execute("SELECT count(*) AS n FROM spans").fetchone()["n"],
            "pages_indexed": self.db.execute(
                "SELECT count(*) AS n FROM spans WHERE kind='page'"
            ).fetchone()["n"],
            "reading_events": self.db.execute(
                "SELECT count(*) AS n FROM reading_events"
            ).fetchone()["n"],
        }


if __name__ == "__main__":
    db, inventory, source = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    lib = Library(db)
    print("catalogued", lib.catalog(inventory, source), flush=True)
    while True:
        batch = lib.extract_pending(source, limit=100)
        print(json.dumps(batch), flush=True)
        if batch["extracted"] == 0 and batch["failed"] == 0:
            break
    print(json.dumps(lib.summary(), indent=2))
