"""Budgeted research context for managers (2026-11-03): citations and equations.

ADR-025 gives agents bounded repository packages. This is the library counterpart: for
a research question it assembles, within a character budget,
- **equations** from `math_store` (canonical-trigram match), each with its status, labelled
  for what it is (ADR-032): `agreed` = two extractors agree (consistency, not verification);
  `verified_page` = model-checked against the page (verifier precision unmeasured);
  `single_source` = UNVERIFIED, pointing at the page to check (`page_vision`);
- **passages** from the hybrid library index, with document, page and span ids, so every
  claim is citable and `SemanticIndex.verify_citation` can re-check it.

Passages placed into a pack are recorded as `triage` reading events, so coverage stays
platform-recorded and is never inferred from model claims. Packs are plain data and
render as text for a prompt.
"""

import json
import sys
import uuid

from .math_store import AUTHORITATIVE, STATUS_LABELS

# D195: one authority for what may be relied on (math_store.AUTHORITATIVE: cross-family
# agreement only) and for what each status means; a single model's page check is not evidence
# (precision 0.50, ADR-032 addendum).
TRUSTED = AUTHORITATIVE
LABELS = STATUS_LABELS


def build_pack(query, latex=None, index=None, server=None, store=None, library=None,
               budget_chars=6000, k_passages=6, k_equations=6, session=None,
               mode="hybrid", min_overlap=0.3):  # fmt: skip
    """A research pack for `query` (prose) and optional `latex` (equation search)."""
    session = session or f"research-pack-{uuid.uuid4().hex[:8]}"
    items, used = [], 0
    if store is not None and latex:
        for eq in store.search_equations(latex, k=k_equations):
            if eq["overlap"] < min_overlap:  # weak trigram matches on common tokens
                continue
            trusted = eq["status"] in TRUSTED
            text = eq["latex"]
            if used + len(text) > budget_chars:
                break
            items.append({"kind": "equation", "doc_id": eq["doc_id"], "page": eq["page"],
                          "status": eq["status"], "trusted": trusted, "text": text,
                          "overlap": eq["overlap"]})  # fmt: skip
            used += len(text)
    if index is not None:
        if mode != "lexical" and server is None:
            mode = "lexical"
        results = index.search(query, server, k=k_passages, mode=mode, per_doc=1,
                               exclude_categories=("00_README_AND_INDEX",))  # fmt: skip
        for r in results:
            text = index.passage_text(r["passage_id"])
            if used + len(text) > budget_chars:
                text = text[: max(0, budget_chars - used)]
            if not text:
                break
            items.append({"kind": "passage", "doc_id": r["doc_id"], "page": r["page"],
                          "path": r.get("path"), "title": r.get("title"),
                          "span_ids": r["span_ids"], "text": text})  # fmt: skip
            used += len(text)
            if library is not None:
                library.record_reading(session, r["span_ids"], "triage")
    return {"session": session, "query": query, "latex": latex, "chars": used, "items": items}


def render(pack):
    lines = [f"RESEARCH CONTEXT for: {pack['query']}"]
    for i, it in enumerate(pack["items"], 1):
        where = f"doc {it['doc_id'][:10]} p.{it['page']}"
        if it["kind"] == "equation":
            tag = LABELS.get(it["status"]) or ("UNVERIFIED (" + it["status"]
                                               + "): check the original page before use")
            lines.append(f"[E{i}] {where} {tag}: $${it['text']}$$")
        else:
            title = (it.get("title") or it.get("path") or "")[-90:]
            lines.append(f"[P{i}] {where} {title}\n{it['text']}")
    return "\n".join(lines)


def main(argv):
    """research_context pack QUERY [LATEX]   (lexical passages; no embedding server)"""
    from .math_store import MathStore
    from .semantic import SemanticIndex

    if argv[0] == "pack":
        # Printed for a human, not placed into a model prompt: no reading events.
        index, store = SemanticIndex(), MathStore()
        pack = build_pack(argv[1], argv[2] if len(argv) > 2 else None, index=index,
                          store=store, library=None, mode="lexical")  # fmt: skip
        print(render(pack))
        print(json.dumps({"session": pack["session"], "chars": pack["chars"],
                          "items": len(pack["items"])}))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1:])
