"""Hybrid semantic retrieval over the research library (M5 / D2, ADR-021).

Built on the D1 catalog (`library.db`, read-only here). Everything new lives in a
separate `semantic.db`, so the extraction catalog is never rewritten.

- **Passages.** Paragraph spans are grouped per page into passages of at most
  ``PASSAGE_CHARS``, keeping their span ids and page number for citations. Exact
  duplicate documents (`duplicate_of`) are excluded, which deduplicates at document
  level. Each passage is tagged when it looks like an equation or a definition
  (heuristic, recorded as such).
- **Embeddings.**
  - Model: a pinned local GGUF embedding model (Qwen3-Embedding-0.6B Q8_0 by
    default, with its SHA-256 verified) served by a platform-owned `llama-server
    --embedding`, loopback only, with an API key and PDEATHSIG.
  - Vectors: L2-normalized float16.
  - Order: resumable and incremental. Passages are embedded in priority order: each
    document's first pages first, so every document becomes searchable early. A
    killed run resumes where it stopped.
- **Search.** Reciprocal-rank fusion of FTS5 BM25 (D1 spans mapped to passages) and
  cosine similarity over the embedded passages.
  - Filters: category, path substring.
  - Deduplication: at most ``per_doc`` passages per document.
  - Results carry the source path, title, page number and span ids.
- **Coverage ledger** (never inferred from model claims):
  catalogued → extracted → embedded → reviewed (platform reading events) →
  claims verified (`claims` table, verified only by a recorded check against source
  text). Indexed documents are **not** reviewed papers.
"""

import hashlib
import json
import os
import re
import secrets
import subprocess
import time
import urllib.request
from pathlib import Path

import apsw
import numpy as np

from .config import CONFIG, HOME, resolve

ROOT = HOME
LIBRARY_DB = ROOT / "runs" / "library" / "library.db"
SEMANTIC_DB = ROOT / "runs" / "library" / "semantic.db"
SERVER = resolve(CONFIG["paths"]["llama_server"])
# Embedding models live in <home>/runtimes/embedding (download them yourself; pinned below).
_INSTRUCTION = CONFIG.get("research", {}).get(
    "embedding_instruction",
    "Given a research or engineering question, retrieve passages from documents that answer it")
MODELS = {
    "qwen3-embedding-0.6b": {
        "path": ROOT / "runtimes" / "embedding" / "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "sha256": "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
        "source": "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF (Apache-2.0)",
        "pooling": "last", "dim": 1024,
        "query_prefix": f"Instruct: {_INSTRUCTION}\nQuery: ",
        "doc_prefix": "",
    },
    "nomic-embed-text-v1.5": {
        "path": ROOT / "runtimes" / "embedding" / "nomic-embed-text-v1.5.f16.gguf",
        "sha256": "f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb",
        "source": "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF (Apache-2.0)",
        "pooling": "mean", "dim": 768,
        "query_prefix": "search_query: ", "doc_prefix": "search_document: ",
    },
}  # fmt: skip
PASSAGE_CHARS = 1500
MAX_EMBED_CHARS = 2000
GIB = 2**30
EMBED_FLOOR = 30 * GIB  # do not start the embedder below this MemAvailable

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS passages(
 id INTEGER PRIMARY KEY, doc_id TEXT NOT NULL, page INTEGER NOT NULL, ordinal INTEGER NOT NULL,
 span_ids TEXT NOT NULL, chars INTEGER NOT NULL, priority INTEGER NOT NULL,
 has_equation INTEGER NOT NULL, has_definition INTEGER NOT NULL, text_sha TEXT NOT NULL,
 UNIQUE(doc_id, page, ordinal));
CREATE INDEX IF NOT EXISTS passages_priority ON passages(priority, id);
CREATE TABLE IF NOT EXISTS span_passage(span_id INTEGER PRIMARY KEY, passage_id INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS embeddings(
 passage_id INTEGER PRIMARY KEY REFERENCES passages(id), model TEXT NOT NULL,
 vector BLOB NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS claims(
 id INTEGER PRIMARY KEY, doc_id TEXT NOT NULL, page INTEGER, claim TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('proposed','verified','refuted')),
 verifier TEXT, evidence TEXT, created REAL NOT NULL);
"""
EQUATION = re.compile(r"(=|≤|≥|∑|∫|√|\\frac|\bsum_|\bexp\(|\blog\()")
DEFINITION = re.compile(r"\b(Definition|we define|is defined as|Theorem|Lemma|Proposition)\b")


def _db(path, readonly=False):
    if readonly:
        flags = apsw.SQLITE_OPEN_READONLY
    else:
        flags = apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE
    db = apsw.Connection(str(path), flags=flags)
    db.set_busy_timeout(10000)
    db.set_row_trace(
        lambda c, row: dict(zip([x[0] for x in c.get_description()], row, strict=True))
    )
    return db


def sha256_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def mem_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) * 1024
    return 0


def free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class EmbeddingServer:
    """Platform-owned loopback llama-server in embedding mode (context manager)."""

    def __init__(self, model="qwen3-embedding-0.6b", port=18190, parallel=8, ctx=8192,
                 log: Path | None = None, gpu_layers="all"):  # fmt: skip
        self.name, self.spec = model, MODELS[model]
        self.port, self.parallel, self.ctx = port, parallel, ctx
        # D172: "0" runs the embedder on the CPU (query embeddings beside the pool's decoding,
        # which a GPU embedder halves: ADR-021)
        self.gpu_layers = str(gpu_layers)
        self.log = log or ROOT / "runs" / "library" / f"embedder-{model}.log"
        self.process, self.key = None, secrets.token_hex(24)

    def start(self, timeout=180):
        if sha256_file(self.spec["path"]) != self.spec["sha256"]:
            raise PermissionError("embedding model hash mismatch")
        if self.gpu_layers != "0" and mem_available() < EMBED_FLOOR:
            raise RuntimeError("not enough MemAvailable to start the embedder")
        from .strategic_runtime import _pdeathsig

        key_file = self.log.with_suffix(".key")
        key_file.write_text(self.key)
        key_file.chmod(0o600)
        command = [
            str(SERVER), "-m", str(self.spec["path"]), "--embedding",
            "--pooling", self.spec["pooling"], "-c", str(self.ctx * self.parallel),
            "-np", str(self.parallel), "-b", "4096", "-ub", "4096", "-ngl", self.gpu_layers,
            "--no-webui", "--host", "127.0.0.1", "--port", str(self.port),
            "--api-key-file", str(key_file),
        ]  # fmt: skip
        self.started = time.monotonic()
        with self.log.open("w") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                            preexec_fn=_pdeathsig)  # fmt: skip
        while time.monotonic() - self.started < timeout:
            if self.process.poll() is not None:
                raise RuntimeError(f"embedder exited; see {self.log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2):
                    self.ready_seconds = time.monotonic() - self.started
                    return self
            except OSError:
                time.sleep(0.5)
        self.stop()
        raise RuntimeError("embedder did not become ready")

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    def embed(self, texts, query=False, timeout=300):
        prefix = self.spec["query_prefix"] if query else self.spec["doc_prefix"]
        body = {"input": [prefix + t[:MAX_EMBED_CHARS] for t in texts], "model": self.name}
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/embeddings", json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )  # fmt: skip
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())["data"]
        ordered = sorted(data, key=lambda d: d["index"])
        vectors = np.array([d["embedding"] for d in ordered], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


class SemanticIndex:
    def __init__(self, path: Path = SEMANTIC_DB, library: Path = LIBRARY_DB):
        self.path, self.library_path = path, library
        self.db = _db(path)
        list(self.db.execute("PRAGMA journal_mode=WAL"))
        self.db.execute(SCHEMA)
        self.lib = _db(library, readonly=True)
        self._matrix = None

    def close(self):
        self.db.close()
        self.lib.close()

    # ------------------------------------------------------------ passages
    def build_passages(self):
        """Idempotent: documents that already have passages are skipped."""
        done = {r["doc_id"] for r in self.db.execute("SELECT DISTINCT doc_id FROM passages")}
        docs = [r["id"] for r in self.lib.execute(
            "SELECT id FROM documents WHERE status='extracted' AND duplicate_of IS NULL "
            "ORDER BY id")]  # fmt: skip
        added = 0
        for doc in docs:
            if doc in done:
                continue
            rows = list(self.lib.execute(
                "SELECT id, page, text FROM spans WHERE doc_id=? AND kind='paragraph' "
                "ORDER BY page, ordinal", (doc,)))  # fmt: skip
            passages, current, page = [], [], None
            for r in rows:
                text = r["text"].strip()
                if not text:
                    continue
                size = sum(len(t) for _, t in current)
                if current and (r["page"] != page or size + len(text) > PASSAGE_CHARS):
                    passages.append((page, current))
                    current = []
                page = r["page"]
                current.append((r["id"], text))
            if current:
                passages.append((page, current))
            with self.db:
                for ordinal, (pg, items) in enumerate(passages):
                    text = "\n".join(t for _, t in items)
                    # Priority: early pages of every document first (abstract, introduction).
                    priority = 0 if pg <= 2 else (1 if pg <= 6 else 2)
                    self.db.execute(
                        "INSERT INTO passages(doc_id,page,ordinal,span_ids,chars,priority,"
                        "has_equation,has_definition,text_sha) VALUES(?,?,?,?,?,?,?,?,?)",
                        (doc, pg, ordinal, json.dumps([i for i, _ in items]), len(text), priority,
                         int(len(EQUATION.findall(text)) >= 3), int(bool(DEFINITION.search(text))),
                         hashlib.sha256(text.encode()).hexdigest()),
                    )  # fmt: skip
                    pid = self.db.last_insert_rowid()
                    for span_id, _ in items:
                        self.db.execute("INSERT OR IGNORE INTO span_passage VALUES(?,?)",
                                        (span_id, pid))  # fmt: skip
            added += 1
        return added

    def passage_text(self, pid):
        row = self.db.execute("SELECT span_ids FROM passages WHERE id=?", (pid,)).fetchone()
        ids = json.loads(row["span_ids"])
        marks = ",".join("?" * len(ids))
        spans = {r["id"]: r["text"] for r in self.lib.execute(
            f"SELECT id, text FROM spans WHERE id IN ({marks})", ids)}  # fmt: skip
        return "\n".join(spans[i].strip() for i in ids if i in spans)

    # ------------------------------------------------------------ embeddings
    def embed_pending(self, server: EmbeddingServer, max_passages=None, batch=64,
                      max_seconds=None, progress=None):  # fmt: skip
        model = server.name
        stored = self.db.execute("SELECT value FROM meta WHERE key='model'").fetchone()
        if stored and stored["value"] != model:
            raise ValueError(f"index was built with {stored['value']}, not {model}")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta VALUES('model',?)", (model,))
            self.db.execute("INSERT OR IGNORE INTO meta VALUES('model_sha256',?)",
                            (server.spec["sha256"],))  # fmt: skip
        started, done, chars = time.monotonic(), 0, 0
        while max_passages is None or done < max_passages:
            if max_seconds and time.monotonic() - started > max_seconds:
                break
            n = batch if max_passages is None else min(batch, max_passages - done)
            rows = list(self.db.execute(
                "SELECT p.id FROM passages p LEFT JOIN embeddings e ON e.passage_id=p.id "
                "WHERE e.passage_id IS NULL ORDER BY p.priority, p.id LIMIT ?", (n,)))  # fmt: skip
            if not rows:
                break
            ids = [r["id"] for r in rows]
            texts = [self.passage_text(i) for i in ids]
            vectors = server.embed(texts).astype(np.float16)
            with self.db:
                for pid, vec in zip(ids, vectors, strict=True):
                    self.db.execute("INSERT OR REPLACE INTO embeddings VALUES(?,?,?,?)",
                                    (pid, model, vec.tobytes(), time.time()))  # fmt: skip
            done += len(ids)
            chars += sum(min(len(t), MAX_EMBED_CHARS) for t in texts)
            if progress:
                progress(done, time.monotonic() - started)
        self._matrix = None
        elapsed = time.monotonic() - started
        return {"embedded": done, "seconds": round(elapsed, 1),
                "passages_per_s": round(done / elapsed, 1) if elapsed else None,
                "chars_per_s": round(chars / elapsed) if elapsed else None}  # fmt: skip

    def matrix(self):
        if self._matrix is None:
            rows = list(self.db.execute(
                "SELECT passage_id, vector FROM embeddings ORDER BY passage_id"))  # fmt: skip
            ids = np.array([r["passage_id"] for r in rows], dtype=np.int64)
            if not rows:
                self._matrix = (ids, np.zeros((0, 1), np.float32))
            else:
                flat = np.frombuffer(b"".join(r["vector"] for r in rows), dtype=np.float16)
                self._matrix = (ids, flat.reshape(len(rows), -1).astype(np.float32))
        return self._matrix

    # ------------------------------------------------------------ search
    def _doc_meta(self, doc_ids):
        if not doc_ids:
            return {}
        marks = ",".join("?" * len(doc_ids))
        query = f"SELECT id, path, title, category FROM documents WHERE id IN ({marks})"
        return {r["id"]: r for r in self.lib.execute(query, list(doc_ids))}

    def lexical(self, query, k=200):
        terms = [t for t in re.findall(r"[A-Za-z0-9]+", query) if len(t) > 2]
        if not terms:
            return []
        expr = " OR ".join(f'"{t}"' for t in terms)
        rows = list(self.lib.execute(
            "SELECT s.id FROM spans_fts f JOIN spans s ON s.id=f.rowid WHERE spans_fts MATCH ? "
            "AND s.kind='paragraph' ORDER BY bm25(spans_fts) LIMIT ?", (expr, k)))  # fmt: skip
        ranked, seen = [], set()
        for r in rows:
            p = self.db.execute("SELECT passage_id FROM span_passage WHERE span_id=?",
                                (r["id"],)).fetchone()  # fmt: skip
            if p and p["passage_id"] not in seen:
                seen.add(p["passage_id"])
                ranked.append(p["passage_id"])
        return ranked

    def semantic(self, query_vector, k=200):
        ids, mat = self.matrix()
        if len(ids) == 0:
            return []
        scores = mat @ query_vector.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [int(ids[i]) for i in top]

    def search(self, query, server=None, k=10, mode="hybrid", per_doc=2, category=None,
               path_contains=None, rrf_k=60, exclude_categories=()):  # fmt: skip
        """mode: 'lexical', 'semantic' or 'hybrid' (reciprocal-rank fusion)."""
        lists = []
        if mode in ("lexical", "hybrid"):
            lists.append(self.lexical(query))
        if mode in ("semantic", "hybrid"):
            if server is None:
                raise ValueError("semantic search needs an embedding server")
            lists.append(self.semantic(server.embed([query], query=True)[0]))
        fused = {}
        for ranked in lists:
            for rank, pid in enumerate(ranked):
                fused[pid] = fused.get(pid, 0.0) + 1.0 / (rrf_k + rank + 1)
        order = sorted(fused, key=lambda p: -fused[p])
        rows = {}
        if order:
            marks = ",".join("?" * len(order))
            query_rows = f"SELECT * FROM passages WHERE id IN ({marks})"
            rows = {r["id"]: r for r in self.db.execute(query_rows, order)}
        meta = self._doc_meta({r["doc_id"] for r in rows.values()})
        results, per = [], {}
        for pid in order:
            p = rows[pid]
            m = meta.get(p["doc_id"])
            if m is None:
                continue
            if category and m["category"] != category:
                continue
            if m["category"] in exclude_categories:
                continue
            if path_contains and path_contains.lower() not in m["path"].lower():
                continue
            if per.get(p["doc_id"], 0) >= per_doc:
                continue
            per[p["doc_id"]] = per.get(p["doc_id"], 0) + 1
            results.append({
                "passage_id": pid, "score": round(fused[pid], 5), "doc_id": p["doc_id"],
                "path": m["path"], "title": m["title"], "category": m["category"],
                "page": p["page"], "span_ids": json.loads(p["span_ids"]),
                "has_equation": bool(p["has_equation"]),
                "has_definition": bool(p["has_definition"]),
                "text_sha": p["text_sha"], "excerpt": self.passage_text(pid)[:400],
            })  # fmt: skip
            if len(results) >= k:
                break
        return results

    def verify_citation(self, result):
        """A citation is valid when the cited spans exist on the cited page of the cited
        document and their text still hashes to the recorded passage hash."""
        text = self.passage_text(result["passage_id"])
        ids = result["span_ids"]
        marks = ",".join("?" * len(ids))
        rows = list(self.lib.execute(f"SELECT doc_id, page FROM spans WHERE id IN ({marks})", ids))
        return (
            len(rows) == len(ids)
            and all(r["doc_id"] == result["doc_id"] and r["page"] == result["page"] for r in rows)
            and hashlib.sha256(text.encode()).hexdigest() == result["text_sha"]
        )

    # ------------------------------------------------------------ coverage ledger
    def coverage(self):
        def one(db, query):
            return db.execute(query).fetchone()["n"]

        # Alias rows ('dup:<sha>:<path>', a known document at another path) are not
        # separate documents (2026-11-03: the second library tree added 2,758 of them).
        lib = {r["status"]: r["n"] for r in self.lib.execute(
            "SELECT status, count(*) AS n FROM documents WHERE id NOT LIKE 'dup:%' "
            "GROUP BY status")}  # fmt: skip
        claims = {r["status"]: r["n"] for r in self.db.execute(
            "SELECT status, count(*) AS n FROM claims GROUP BY status")}  # fmt: skip
        return {
            "documents_catalogued": sum(lib.values()),
            "documents_extracted": lib.get("extracted", 0),
            "documents_with_passages": one(
                self.db, "SELECT count(DISTINCT doc_id) AS n FROM passages"
            ),
            "passages": one(self.db, "SELECT count(*) AS n FROM passages"),
            "passages_embedded": one(self.db, "SELECT count(*) AS n FROM embeddings"),
            "documents_partially_embedded": one(self.db,
                "SELECT count(DISTINCT p.doc_id) AS n FROM passages p JOIN embeddings e "
                "ON e.passage_id=p.id"),
            "documents_fully_embedded": one(self.db,
                "SELECT count(*) AS n FROM (SELECT p.doc_id FROM passages p LEFT JOIN embeddings "
                "e ON e.passage_id=p.id GROUP BY p.doc_id HAVING count(e.passage_id)=count(*))"),
            "documents_reviewed_by_agent": one(self.lib,
                "SELECT count(DISTINCT doc_id) AS n FROM reading_events WHERE purpose='review'"),
            "claims_verified": claims.get("verified", 0),
            "claims_proposed": claims.get("proposed", 0),
            "note": "indexed or embedded documents are not reviewed papers",
        }  # fmt: skip


def main(argv):
    """semantic build | embed MODEL MAX_SECONDS | coverage"""
    index = SemanticIndex()
    if argv[0] == "build":
        print(json.dumps({"documents_added": index.build_passages(), **index.coverage()}))
    elif argv[0] == "embed":
        log = ROOT / "runs" / "library" / "embed-progress.jsonl"
        with EmbeddingServer(argv[1]) as server, log.open("a") as out:

            def progress(n, s):
                if n % 2048 == 0:
                    out.write(json.dumps({"t": time.time(), "embedded": n, "seconds": s}) + "\n")
                    out.flush()

            result = index.embed_pending(server, max_seconds=float(argv[2]), progress=progress)
            print(json.dumps({**result, "ready_seconds": round(server.ready_seconds, 1),
                              **index.coverage()}))  # fmt: skip
    elif argv[0] == "coverage":
        print(json.dumps(index.coverage(), indent=2))
    index.close()


if __name__ == "__main__":
    import sys

    os.nice(5)
    main(sys.argv[1:])
