"""Original-page access for models (2026-11-03): render a PDF page and let a
vision-enabled pool model transcribe or verify it.

The platform's own models carry hash-pinned CLIP projectors (`pool_runtime.MODELS`,
`ServerSpec(vision=True)`), so no extra OCR code or model is needed to read a page
image. Rendering runs `pdftoppm` in a resource-limited subprocess, because PDFs are
untrusted input. Model output is treated as data and never executed.

- `transcribe`: page → Markdown with LaTeX, exactly as printed (errata kept).
- `verify`: page plus a candidate extraction → a structured list of discrepancies,
  so an agent can check a questionable equation against the original.
"""

import base64
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from .library_inventory import PDF_TIMEOUT, _limits
from .pool_bench import NO_THINK, call

TRANSCRIBE_PROMPT = (
    "Transcribe this document page into Markdown, exactly as printed.\n"
    "Rules:\n"
    "- Write ALL mathematics in LaTeX: inline math in $...$ (including symbols and "
    "short expressions inside sentences), display equations in $$...$$.\n"
    "- Keep every sign, index, subscript, superscript, accent (hat, bar, tilde), "
    "bracket and operand order exactly as printed. Do NOT correct apparent typos, do "
    "not simplify, do not renumber.\n"
    "- Put an equation number at the end of its display equation as \\tag{n}.\n"
    "- Multi-line equations: one $$...$$ block using \\begin{aligned}...\\end{aligned}.\n"
    "- Tables as Markdown tables; algorithms as numbered lines; keep reading order "
    "(left column before right column).\n"
    "- Skip running headers, footers and page numbers. Output only the transcription."
)
VERIFY_PROMPT = (
    "You are checking a machine extraction of the attached page for mathematical "
    "fidelity. Compare each equation in the EXTRACTION with the page image. Report "
    "every difference in signs, indices, subscripts, superscripts, exponents, "
    "fractions, brackets, accents, symbols or operand order. Respond with one JSON "
    'object: {"faithful": true|false, "discrepancies": [{"equation": "...", '
    '"extracted": "...", "printed": "...", "kind": "sign|index|exponent|fraction|'
    'bracket|accent|symbol|missing|other"}]}.\nEXTRACTION:\n'
)


def render_page(pdf: Path, page: int, dpi: int = 150, scale_to: int = 0) -> bytes:
    """PNG bytes of one page, rendered in a memory/CPU-limited subprocess.

    pdftoppm 24.02 does not stream PNG to stdout (with -singlefile an output root of
    '-' becomes a file named '-.png'), so it renders into a private temporary dir."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="pipeline-render-") as tmp:
        root = Path(tmp) / "page"
        r = subprocess.run(
            ["pdftoppm", *(["-scale-to", str(scale_to)] if scale_to else ["-r", str(dpi)]),
             "-f", str(page), "-l", str(page), "-png",
             "-singlefile", str(Path(pdf).resolve()), str(root)],
            capture_output=True, timeout=PDF_TIMEOUT, preexec_fn=_limits,
            stdin=subprocess.DEVNULL, cwd=tmp,
        )  # fmt: skip
        out = root.with_suffix(".png")
        data = out.read_bytes() if out.exists() else b""
    if r.returncode != 0 or not data.startswith(b"\x89PNG"):
        raise RuntimeError(f"render failed: {r.stderr[:200]!r}")
    return data


def _image_message(png: bytes, text: str):
    uri = "data:image/png;base64," + base64.b64encode(png).decode()
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                         {"type": "text", "text": text}]}]  # fmt: skip


# Retry sampling after a degenerate greedy answer: llama.cpp's DRY sampler penalizes
# verbatim continuation of an earlier sequence (the observed `\qquad` loop). It can also
# perturb legitimate repeated math, so retried bands are marked and only trusted through
# two-extractor agreement (math_store).
ANTI_LOOP = {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 6}


def stream_call(base, key, messages, max_tokens, timeout, check_every=400, **extra):
    """Streaming chat completion that aborts as soon as the output degenerates.

    Disconnecting makes llama-server cancel the task, so a repetition loop costs seconds
    rather than the whole token budget (a measured 8,407-token loop took >13 minutes)."""
    import urllib.request

    body = {"messages": messages, "max_tokens": max_tokens, "stream": True, **extra}
    req = urllib.request.Request(
        base + "/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})  # fmt: skip
    content, finish, since = [], None, 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            choice = (chunk.get("choices") or [{}])[0]
            piece = (choice.get("delta") or {}).get("content") or ""
            content.append(piece)
            since += len(piece)
            finish = choice.get("finish_reason") or finish
            if since >= check_every:
                since = 0
                if _RUN.search("".join(content)[-6000:]):
                    finish = "loop_aborted"
                    break  # leaving the context manager closes the connection
    return {"content": "".join(content), "finish_reason": finish}


def transcribe(base, key, png, max_tokens=4096, timeout=900, think=False, sampling=None,
               stream=True):  # fmt: skip
    started = time.monotonic()
    extra = {} if think else dict(NO_THINK)
    extra.update(sampling or {})
    if stream:
        r = stream_call(base, key, _image_message(png, TRANSCRIBE_PROMPT), max_tokens, timeout,
                        temperature=0.0, **extra)  # fmt: skip
        return {**r, "usage": None, "wall_seconds": round(time.monotonic() - started, 2)}
    r = call(base, key, _image_message(png, TRANSCRIBE_PROMPT), max_tokens, timeout,
             temperature=0.0, **extra)  # fmt: skip
    choice = r["choices"][0]
    return {"content": choice["message"].get("content") or "",
            "finish_reason": choice.get("finish_reason"), "usage": r.get("usage"),
            "wall_seconds": round(time.monotonic() - started, 2)}  # fmt: skip


def verify(base, key, png, extraction, max_tokens=4096, timeout=900, think=True):
    started = time.monotonic()
    extra = {} if think else dict(NO_THINK)
    r = call(base, key, _image_message(png, VERIFY_PROMPT + extraction), max_tokens, timeout,
             temperature=0.0, **extra)  # fmt: skip
    content = r["choices"][0]["message"].get("content") or ""
    try:
        start, end = content.index("{"), content.rindex("}") + 1
        parsed = json.loads(content[start:end])
    except ValueError:
        parsed = None
    return {"content": content, "parsed": parsed, "usage": r.get("usage"),
            "wall_seconds": round(time.monotonic() - started, 2)}  # fmt: skip


_RUN = re.compile(r"(.{2,60}?)\1{29,}", re.S)


def degenerate(text, finish_reason=None):
    """Greedy decoding can loop (observed: an endless run of `\\qquad` on a dense page)."""
    return finish_reason in ("length", "loop_aborted") or bool(_RUN.search(text or ""))


def collapse_runs(text):
    return _RUN.sub(lambda m: m.group(1), text or "")


def _png_size(png: bytes):
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


def render_region(pdf: Path, page: int, y0: int, height: int, width: int, dpi: int = 150):
    """PNG of a horizontal band of a page (pixel coordinates at `dpi`)."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="pipeline-render-") as tmp:
        root = Path(tmp) / "band"
        subprocess.run(
            ["pdftoppm", "-r", str(dpi), "-f", str(page), "-l", str(page), "-x", "0",
             "-y", str(y0), "-W", str(width), "-H", str(height), "-png", "-singlefile",
             str(Path(pdf).resolve()), str(root)],
            capture_output=True, timeout=PDF_TIMEOUT, preexec_fn=_limits,
            stdin=subprocess.DEVNULL, cwd=tmp,
        )  # fmt: skip
        out = root.with_suffix(".png")
        data = out.read_bytes() if out.exists() else b""
    if not data.startswith(b"\x89PNG"):
        raise RuntimeError("band render failed")
    return data


def transcribe_page(base, key, pdf: Path, page: int = 1, think=False):
    """Transcribe with a repetition guard: a degenerate answer is retried as two
    overlapping half-page bands; a band that still loops is collapsed and the page is
    marked uncertain (never silently trusted)."""
    png = render_page(pdf, page)
    first = transcribe(base, key, png, think=think)
    record = {"attempts": [{"region": "page", "finish": first["finish_reason"],
                            "usage": first["usage"], "wall_seconds": first["wall_seconds"],
                            "degenerate": degenerate(first["content"], first["finish_reason"])}],
              "uncertain": False}  # fmt: skip
    if not record["attempts"][0]["degenerate"]:
        return first["content"], record
    w, h = _png_size(png)
    parts = []
    for name, y0, hh in (("top", 0, int(h * 0.55)), ("bottom", int(h * 0.45), h - int(h * 0.45))):
        band = transcribe(base, key, render_region(pdf, page, y0, hh, w), max_tokens=3072,
                          think=think, sampling=ANTI_LOOP)
        loop = degenerate(band["content"], band["finish_reason"])
        record["attempts"].append({"region": name, "finish": band["finish_reason"],
                                   "usage": band["usage"], "wall_seconds": band["wall_seconds"],
                                   "degenerate": loop, "sampling": "dry"})  # fmt: skip
        record["uncertain"] |= loop
        parts.append(collapse_runs(band["content"]))
    note = "<!-- page transcribed as two overlapping bands after a degenerate full-page answer"
    note += "; UNCERTAIN: a band still looped -->" if record["uncertain"] else " -->"
    return note + "\n" + "\n\n".join(parts), record


def transcribe_dir(base, key, pdf_dir: Path, out_dir: Path, parallel=2, think=False,
                   method=None):  # fmt: skip
    """Transcribe every single-page PDF in pdf_dir (page 1 of each) into out_dir."""
    from concurrent.futures import ThreadPoolExecutor

    out_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(pdf_dir.glob("*.pdf"))

    def one(pdf):
        t0 = time.monotonic()
        try:
            if method == "olmocr":
                content, record = transcribe_olmocr(base, key, pdf, 1)
            else:
                content, record = transcribe_page(base, key, pdf, 1, think=think)
        except Exception as e:  # recorded per page, never fatal to the batch
            content = f"<!-- TRANSCRIPTION FAILED: {type(e).__name__}: {e} -->"
            record = {"attempts": [], "uncertain": True, "error": str(e)[:300]}
        record["wall_seconds"] = round(time.monotonic() - t0, 2)
        (out_dir / f"{pdf.stem}.md").write_text(content)
        return pdf.stem, record

    with ThreadPoolExecutor(parallel) as pool:
        results = dict(pool.map(one, pdfs))
    (out_dir / "timing.json").write_text(
        json.dumps({k: v["wall_seconds"] for k, v in results.items()}, indent=1))
    (out_dir / "usage.json").write_text(json.dumps(results, indent=1))
    return results


# olmOCR-2 (allenai/olmocr, olmocr/prompts/prompts.py build_no_anchoring_v4_yaml_prompt and
# pipeline.py, read 2026-11-03): the model was fine-tuned on exactly this prompt, text
# before image, pages rendered to 1288 px on the longest side, 8000 max tokens, and
# retries at rising temperature after a degenerate answer. Reproduced here without
# running any of its Python: our llama-server serves the GGUF.
OLMOCR_PROMPT = (
    "Attached is one page of a document that you must process. "
    "Just return the plain text representation of this document as if you were reading it "
    "naturally. Convert equations to LateX and tables to HTML.\n"
    "If there are any figures or charts, label them with the following markdown syntax "
    "![Alt text describing the contents of the figure](page_startx_starty_width_height.png)\n"
    "Return your output as markdown, with a front matter section on top specifying values "
    "for the primary_language, is_rotation_valid, rotation_correction, is_table, and "
    "is_diagram parameters."
)
OLMOCR_DIM, OLMOCR_MAX_TOKENS, OLMOCR_TEMPERATURES = 1288, 8000, (0.1, 0.2, 0.3)


def strip_front_matter(text):
    m = re.match(r"\s*---\n.*?\n---\n?", text or "", re.S)
    return (text or "")[m.end():] if m else (text or "")


def transcribe_olmocr(base, key, pdf: Path, page: int = 1, timeout=900):
    png = render_page(pdf, page, scale_to=OLMOCR_DIM)
    uri = "data:image/png;base64," + base64.b64encode(png).decode()
    messages = [{"role": "user", "content": [{"type": "text", "text": OLMOCR_PROMPT},
                                             {"type": "image_url", "image_url": {"url": uri}}]}]
    record = {"attempts": [], "uncertain": False}
    for temperature in OLMOCR_TEMPERATURES:
        t0 = time.monotonic()
        r = stream_call(base, key, messages, OLMOCR_MAX_TOKENS, timeout, temperature=temperature)
        loop = degenerate(r["content"], r["finish_reason"])
        record["attempts"].append({"temperature": temperature, "finish": r["finish_reason"],
                                   "degenerate": loop,
                                   "wall_seconds": round(time.monotonic() - t0, 2)})
        if not loop:
            return strip_front_matter(r["content"]), record
    record["uncertain"] = True
    note = "<!-- UNCERTAIN: every olmOCR attempt degenerated; repetition collapsed -->\n"
    return note + collapse_runs(strip_front_matter(r["content"])), record


def main(argv):
    """page_vision transcribe MODEL PARALLEL PDF_DIR OUT_DIR [think]
    Starts a guarded vision pool server for MODEL, transcribes, stops it."""
    from .pool_runtime import KEY_FILE, PoolRuntime, ServerSpec

    if argv[0] == "transcribe":
        model, parallel = argv[1], int(argv[2])
        spec = ServerSpec("vision", model, parallel=parallel, ctx_per_slot=16384, vision=True)
        with PoolRuntime([spec], deadline=3 * 3600) as pool:
            base, key = pool.endpoint("vision"), KEY_FILE.read_text().strip()
            t0 = time.monotonic()
            think = len(argv) > 5 and argv[5] == "think"
            method = "olmocr" if model.startswith("olmocr") else None
            results = transcribe_dir(base, key, Path(argv[3]), Path(argv[4]), parallel, think,
                                     method)  # fmt: skip
            print(json.dumps({"pages": len(results),
                              "wall_seconds": round(time.monotonic() - t0, 1),
                              "status": pool.status().get("state")}))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1:])
