"""Catalog, extraction, FTS retrieval and coverage on a synthetic library (no models)."""

import json
import shutil

import pytest
from pdf_helpers import PAGE1, PAGE2, minimal_pdf

from pipeline_agents.library_catalog import Library

pytestmark = pytest.mark.skipif(
    shutil.which("pdftotext") is None,
    reason="needs poppler-utils (pdftotext)",
)


def test_catalog_extract_search_and_coverage_from_reading_events_only(tmp_path):
    src = tmp_path / "src"
    (src / "Lib" / "01_Systems").mkdir(parents=True)
    pdf = src / "Lib" / "01_Systems" / "p.pdf"
    pdf.write_bytes(minimal_pdf([PAGE1 * 3, PAGE2 * 3]))
    (src / "Lib" / "01_Systems" / "copy.pdf").write_bytes(pdf.read_bytes())
    rows = [
        {"path": "Lib/01_Systems/p.pdf", "sha256": "a" * 64, "category": "01_Systems",
         "media_type": "application/pdf", "bytes": 1, "pages": 2, "text_layer": True},
        {"path": "Lib/01_Systems/copy.pdf", "sha256": "a" * 64, "category": "01_Systems",
         "media_type": "application/pdf", "bytes": 1},
        {"path": "Lib/01_Systems/fig.jpg", "sha256": "b" * 64, "category": "01_Systems",
         "media_type": "image/jpeg", "bytes": 1},
    ]  # fmt: skip
    inv = tmp_path / "inventory.jsonl"
    inv.write_text("\n".join(json.dumps(r) for r in rows))
    lib = Library(tmp_path / "library.db")
    assert lib.catalog(inv, src) == 2
    assert lib.extract_pending(src) == {"extracted": 1, "failed": 0}
    assert lib.extract_pending(src) == {"extracted": 0, "failed": 0}  # resumable, idempotent
    s = lib.summary()
    assert s["documents"] == {"extracted": 1, "skipped": 2} and s["pages_indexed"] == 2
    hits = lib.search("lease", kind="page")
    assert hits and hits[0]["path"] == "Lib/01_Systems/p.pdf" and hits[0]["page"] == 1
    assert lib.coverage("a" * 64) == "indexed"
    page1 = [h["span_id"] for h in lib.search("lease", kind="page")][:1]
    lib.record_reading("s1", page1, "triage")
    assert lib.coverage("a" * 64) == "triaged"
    lib.record_reading("s2", page1, "review")
    assert lib.coverage("a" * 64).startswith("partially_reviewed:1/2")
    page2 = [h["span_id"] for h in lib.search("partitions", kind="page")]
    lib.record_reading("s2", page2, "review")
    assert lib.coverage("a" * 64) == "reviewed"


def test_second_library_tree_records_its_root(tmp_path, monkeypatch):
    import json

    from pipeline_agents import library_catalog
    from pipeline_agents.library_catalog import Library

    legacy, new = tmp_path / "legacy", tmp_path / "new"
    (legacy / "a").mkdir(parents=True)
    (new / "b").mkdir(parents=True)
    (legacy / "a" / "x.txt").write_text("page one\fpage two")
    (new / "b" / "x-moved.txt").write_text("page one\fpage two")  # same bytes, new path
    (new / "b" / "y.txt").write_text("only in the new tree")
    monkeypatch.setattr(library_catalog, "LEGACY_ROOT", legacy.resolve())

    def inv(path, rows):
        path.write_text("\n".join(json.dumps(r) for r in rows))
        return path

    x = {"sha256": "x" * 64, "path": "a/x.txt", "category": "a", "media_type": "text/plain",
         "bytes": 17}  # fmt: skip
    lib = Library(tmp_path / "lib.db")
    assert lib.catalog(inv(tmp_path / "i1.jsonl", [x]), legacy) == 1
    y = {"sha256": "y" * 64, "path": "b/y.txt", "category": "b", "media_type": "text/plain",
         "bytes": 20}  # fmt: skip
    moved = {**x, "path": "b/x-moved.txt", "category": "b"}
    assert lib.catalog(inv(tmp_path / "i2.jsonl", [moved, y]), new) == 1  # only y is new
    assert lib.source_path("x" * 64) == legacy.resolve() / "a/x.txt"  # never re-rooted
    assert lib.source_path("y" * 64) == new / "b/y.txt"
    lib.extract_pending(legacy)  # legacy default root; y uses its recorded root
    rows = {r["id"][:1]: r["status"] for r in lib.db.execute("SELECT id, status FROM documents")}
    assert rows["x"] == "extracted" and rows["y"] == "extracted"


def test_a_notebook_is_extracted_as_its_cell_sources_without_outputs(tmp_path):
    from pipeline_agents.library_catalog import NOTEBOOK, notebook_pages

    nb = {"cells": [
        {"cell_type": "markdown", "source": ["# Fractional differentiation\n", "keeps memory"]},
        {"cell_type": "code", "source": "def frac_diff(series, d):\n    return series",
         "outputs": [{"text": "SECRET OUTPUT"}]},
        {"cell_type": "code", "source": "   "}]}
    path = tmp_path / "n.ipynb"
    path.write_text(json.dumps(nb))
    pages = notebook_pages(path)
    assert len(pages) == 2 and pages[0].startswith("[markdown cell]")
    assert "def frac_diff" in pages[1] and "SECRET OUTPUT" not in "".join(pages)
    lib = Library(tmp_path / "lib.db")
    assert lib._pages(path, NOTEBOOK) == pages
