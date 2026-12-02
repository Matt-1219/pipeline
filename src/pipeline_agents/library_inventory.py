"""Read-only inventory of the research library (M5 / Phase D1 step 0).

The source collection is never modified: files are opened read-only, and the PDF
tools run in subprocesses with an address-space limit, a CPU limit and a wall
timeout, because PDFs are untrusted input. Output is derived data only:
`inventory.jsonl` (one record per file) and `summary.json`.

Each record holds:
- the path, and whether its name is UTF-8 decodable and pure ASCII;
- size and SHA-256;
- the media type from magic bytes;
- the topic folder;
- for PDFs: `pdfinfo` metadata, and how much text the first two pages yield (to
  detect scanned or damaged files);
- the CRC32 match against the original ZIP's central directory.

Duplicates are exact SHA-256 groups.
"""

import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import unicodedata
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

PDF_TIMEOUT = 30
PDF_MEMORY = 1 << 30
MAGIC = {
    b"%PDF": "application/pdf",
    b"PK\x03\x04": "application/zip",
    b"\x89PNG": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
}
PDF_KEYS = (
    "title", "author", "subject", "creator", "producer", "creationdate", "pages",
    "encrypted", "pdf_version", "page_size",
)  # fmt: skip


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (PDF_MEMORY, PDF_MEMORY))
    resource.setrlimit(resource.RLIMIT_CPU, (PDF_TIMEOUT, PDF_TIMEOUT))
    os.nice(10)


def _run(cmd):
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            timeout=PDF_TIMEOUT,
            preexec_fn=_limits,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return None, "", "timeout"
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def media_type(head: bytes, name: str):
    for magic, kind in MAGIC.items():
        if head.startswith(magic):
            return kind
    if head[:1] in (b"{", b"[") and name.endswith((".json", ".ipynb")):
        return "application/json"
    try:
        head.decode("utf-8")
        return "text/plain"
    except UnicodeDecodeError:
        return "application/octet-stream"


def pdf_facts(path: Path):
    code, out, err = _run(["pdfinfo", str(path)])
    facts = {"pdfinfo_ok": code == 0}
    if code != 0:
        facts["pdfinfo_error"] = (err or "").strip()[:300]
        return facts
    for line in out.splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            key = key.strip().lower().replace(" ", "_")
            if key in PDF_KEYS:
                facts[key] = value.strip()
    if "pages" in facts:
        facts["pages"] = int(facts["pages"]) if facts["pages"].isdigit() else None
    code, out, err = _run(["pdftotext", "-l", "2", "-enc", "UTF-8", str(path), "-"])
    text = " ".join(out.split())
    facts["text_chars_first2"] = len(text)
    facts["text_layer"] = len(text) >= 200
    if code != 0:
        facts["pdftotext_error"] = (err or "").strip()[:300]
    return facts


def zip_crcs(archive: Path):
    """CRC32 and size of every member, from the central directory only."""
    with zipfile.ZipFile(archive) as z:
        return {i.filename: (i.CRC, i.file_size) for i in z.infolist() if not i.is_dir()}


def _hash(path: Path):
    sha, crc, size = hashlib.sha256(), 0, 0
    with path.open("rb") as src:
        head = src.read(8)
        sha.update(head)
        crc, size = zlib.crc32(head), len(head)
        for block in iter(lambda: src.read(1 << 20), b""):
            sha.update(block)
            crc = zlib.crc32(block, crc)
            size += len(block)
    return head, sha.hexdigest(), crc, size


def inventory(source: Path, out: Path, archive: Path | None = None):
    out.mkdir(parents=True, exist_ok=True)
    crcs = zip_crcs(archive) if archive and archive.exists() else {}
    by_suffix = defaultdict(list)
    for member in crcs:
        by_suffix[member.rsplit("/", 1)[-1]].append(member)
    started = time.time()
    records = []
    with (out / "inventory.jsonl").open("w") as f:
        for path in sorted(source.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            raw = os.fsencode(path.relative_to(source))
            rel = raw.decode("utf-8", "replace")
            parts = rel.split("/")
            rec = {
                "path": rel,
                "utf8_name": "�" not in rel,
                "ascii_name": all(c < 128 for c in raw),
                "nfc_name": unicodedata.is_normalized("NFC", rel),
                "category": parts[1] if len(parts) >= 3 else None,
            }
            head, sha, crc, size = _hash(path)
            rec.update(bytes=size, sha256=sha, media_type=media_type(head, rel.lower()))
            if crcs:
                members = [m for m in by_suffix.get(parts[-1], []) if m.endswith(rel)]
                rec["zip_member"] = bool(members)
                rec["zip_crc_match"] = any(crcs[m] == (crc, size) for m in members)
            if rec["media_type"] == "application/pdf":
                rec.update(pdf_facts(path))
            records.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
    summary = summarize(records, crcs)
    summary.update(source=str(source), archive=str(archive) if archive else None)
    summary["seconds"] = time.time() - started
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def summarize(records, crcs=()):
    by_hash = defaultdict(list)
    for r in records:
        by_hash[r["sha256"]].append(r["path"])
    groups = [paths for paths in by_hash.values() if len(paths) > 1]
    pdfs = [r for r in records if r["media_type"] == "application/pdf"]
    return {
        "files": len(records),
        "bytes": sum(r["bytes"] for r in records),
        "by_extension": Counter(Path(r["path"]).suffix.lower() for r in records).most_common(),
        "by_media_type": Counter(r["media_type"] for r in records).most_common(),
        "by_category": Counter(r["category"] for r in records).most_common(),
        "pdfs": len(pdfs),
        "distinct_pdf_sha256": len({r["sha256"] for r in pdfs}),
        "pdf_pages_total": sum(r.get("pages") or 0 for r in pdfs),
        "pdf_unreadable": sum(not r.get("pdfinfo_ok") for r in pdfs),
        "pdf_no_text_layer": sum(
            bool(r.get("pdfinfo_ok")) and not r.get("text_layer") for r in pdfs
        ),
        "pdf_encrypted": sum(str(r.get("encrypted", "no")).startswith("yes") for r in pdfs),
        "distinct_sha256": len(by_hash),
        "exact_duplicate_groups": len(groups),
        "exact_duplicate_files": sum(len(g) - 1 for g in groups),
        "non_utf8_names": sum(not r["utf8_name"] for r in records),
        "non_ascii_names": sum(not r["ascii_name"] for r in records),
        "non_nfc_names": sum(not r["nfc_name"] for r in records),
        "zip_members": len(crcs),
        "zip_crc_mismatch": sum(
            bool(r.get("zip_member")) and not r.get("zip_crc_match") for r in records
        ),
        "not_in_zip": sum(bool(crcs) and not r.get("zip_member") for r in records),
        "duplicate_groups_sample": groups[:25],
    }


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    zip_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    result = inventory(src, dst, zip_path)
    print(json.dumps({k: v for k, v in result.items() if k != "duplicate_groups_sample"}, indent=2))
