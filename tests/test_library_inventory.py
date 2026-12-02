"""Library inventory on a synthetic collection (read-only checks; no models)."""

import shutil
import zipfile

import pytest
from pdf_helpers import PAGE1, PAGE2, minimal_pdf

from pipeline_agents.library_inventory import inventory

pytestmark = pytest.mark.skipif(
    shutil.which("pdfinfo") is None or shutil.which("pdftotext") is None,
    reason="needs poppler-utils (pdfinfo, pdftotext)",
)


def test_inventory_is_read_only_and_detects_duplicates_and_zip_integrity(tmp_path):
    root = tmp_path / "Lib"
    paper = root / "Lib" / "01_Systems" / "paper.pdf"
    paper.parent.mkdir(parents=True)
    paper.write_bytes(minimal_pdf([PAGE1 * 4, PAGE2 * 4]))
    (root / "Lib" / "07_Other" / "copy.pdf").parent.mkdir(parents=True)
    (root / "Lib" / "07_Other" / "copy.pdf").write_bytes(paper.read_bytes())
    (root / "Lib" / "07_Other" / "notes é.txt").write_text("hello")
    (root / "Lib" / "07_Other" / "broken.pdf").write_bytes(b"%PDF-1.4\nnot really")
    archive = tmp_path / "lib.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for p in root.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(root.parent))
    (root / "Lib" / "07_Other" / "notes é.txt").write_text("changed after zipping")
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    s = inventory(root, tmp_path / "out", archive)
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    assert before == after
    assert (s["files"], s["pdfs"], s["distinct_pdf_sha256"]) == (4, 3, 2)
    assert (s["exact_duplicate_groups"], s["exact_duplicate_files"]) == (1, 1)
    assert s["pdf_unreadable"] == 1 and s["non_ascii_names"] == 1
    assert s["zip_crc_mismatch"] == 1 and s["not_in_zip"] == 0
    rows = (tmp_path / "out" / "inventory.jsonl").read_text().splitlines()
    assert len(rows) == 4
