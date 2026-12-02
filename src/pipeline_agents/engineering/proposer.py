"""Research-informed proposals (D172): the strategic model reads the research library and the
target repositories through tools, and proposes objectives whose research basis is quoted
from passages it actually read.

Before this, Flash proposed goals from one prompt holding a digest of the run roots: it had no
access to the research library at all (only the 27B research cycles received library passages,
pushed by the platform, ``research_context.build_pack``), and nothing it said about a paper or
about existing code could be checked. Live 2026-11-17 (n = 3): two of its three proposals added
methods that already existed (the digest then had no API listing) and one was rejected as
ambiguous.

Here the model works in a bounded tool loop (``toolloop.ToolLoop``, the platform's own loop):
- **Library tools.** ``search_library`` (hybrid BM25 + embedding search over the existing index,
  lexical when no embedder is running; the library's own index/manifest files excluded),
  ``read_passage`` (one passage with its document, page and neighbours), and
  ``search_equations`` (the vision-extracted equation store, each equation labelled with its
  extraction status: most are single-source and say so).
- **Repository tools.** ``repo_api`` (the public API of a root's main) and ``repo_source``
  (the source on main of one class, function or method), so a proposal can be checked
  against what exists before it is submitted.
- **Submission.** ``submit_proposals`` screens every proposal deterministically (the same
  ``goalgen.screen`` as every goal) and verifies every citation: the passage must have been
  *read* in this session through ``read_passage`` (platform-recorded, not claimed), the quote
  must occur in it (whitespace- and case-normalised), and the passage's spans and text hash
  must still match the catalogue (``SemanticIndex.verify_citation``). A refused submission is
  answered with every problem; the loop's final-tool grace bounds the corrections.

Every passage placed into the model's context is recorded as a ``triage`` reading event, so
library coverage stays platform-recorded. Nothing here reads a run root's tests or plans.
"""

import ast
import json
import re
import uuid
from pathlib import Path

from .goalgen import MAX_PROPOSALS, _main_sources, public_api, recorded_goals, screen
from .toolloop import Limits, Tool, ToolLoop, ToolResult

LIBRARY_EXCLUDE = ("00_README_AND_INDEX",)  # catalogue CSV/JSON files (ADR-021 addendum 2)
SEARCH_K, MAX_K = 6, 10
QUOTE_MIN, QUOTE_MAX = 25, 600
EXCERPT = 360
# The citation form, declared so a model need not guess it (live 2026-11-18: with an untyped
# array, Flash gave {"locator": ..., "quote": ...})
SOURCES = {"type": "array", "items": {"type": "object", "properties": {
    "passage_id": {"type": "integer"}, "quote": {"type": "string"},
    "supports": {"type": "string"}}, "required": ["passage_id", "quote"]}}
SOURCE_LIMIT = 5000
BACKGROUND_LIMIT = 1600  # characters of verified quotations appended to a goal's description

# Flash is qualified at a 16K context (ADR-010): prompt budget, answer, and one tool result.
FLASH_LIMITS = Limits(max_steps=22, max_seconds=2700.0, max_tokens=4096, call_timeout=1200.0,
                      context_tokens=9000, keep_recent=3, observation_chars=4200,
                      max_silent=2, final_tool="submit_proposals")  # fmt: skip


def _norm(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _alnum(text):
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


FUZZY_MIN = 0.9  # similarity of a quote to its best window of the passage (letters and digits)


def match(quote, text) -> str | None:
    """How a quote occurs in a passage: ``exact`` (whitespace and case normalised),
    ``symbols`` (the same letters and digits: punctuation and garbled symbols differ), ``fuzzy``
    (at least FUZZY_MIN similar to a window of the passage's letters and digits), or None. Live
    2026-11-18: Flash quoted OCR text with its symbols repaired ("α1 + β1" for "or1 + fl1"),
    and the exact check refused 2-4 true quotations per answer."""
    if _norm(quote) in _norm(text):
        return "exact"
    q, t = _alnum(quote), _alnum(text)
    if len(q) < 20:
        return None
    if q in t:
        return "symbols"
    from difflib import SequenceMatcher

    step = max(1, len(q) // 4)
    best = 0.0
    for start in range(0, max(1, len(t) - len(q) + 1), step):
        window = t[start:start + len(q) + len(q) // 10]
        best = max(best, SequenceMatcher(None, q, window, autojunk=False).ratio())
        if best >= FUZZY_MIN:
            return "fuzzy"
    return None


def excerpt(text, query, size=EXCERPT):
    """The window of ``size`` characters of a passage holding the most query words (a
    passage's head is often a running header or chart residue: live smoke test 2026-11-18,
    the DSR paper's best passage began with 400 characters of axis labels)."""
    flat = re.sub(r"\s+", " ", text or "").strip()
    if len(flat) <= size:
        return flat
    words = {w for w in re.findall(r"[a-z0-9]{4,}", query.lower())}
    if not words:
        return flat[:size]
    low = flat.lower()
    hits = sorted(m.start() for w in words for m in re.finditer(re.escape(w), low))
    best, start = -1, 0
    for h in hits:
        lo = max(0, min(h - size // 4, len(flat) - size))
        count = sum(1 for x in hits if lo <= x < lo + size)
        if count > best:
            best, start = count, lo
    cut = flat[start:start + size]
    return ("..." if start else "") + cut + ("..." if start + size < len(flat) else "")


class ResearchDesk:
    """Library access for one strategic session: searches, platform-recorded reads, and
    citations that are checked against what was read."""

    def __init__(self, index, server=None, store=None, library=None, session=None,
                 mode="hybrid"):  # fmt: skip
        self.index, self.server, self.store, self.library = index, server, store, library
        self.session = session or f"strategic-{uuid.uuid4().hex[:8]}"
        self.mode = mode if server is not None else "lexical"
        self.found, self.read_ids, self.log = {}, set(), []
        self.shown = {}  # passage id -> excerpt placed in the model's context by a search

    def _result(self, pid):
        row = self.index.db.execute("SELECT * FROM passages WHERE id=?", (int(pid),)).fetchone()
        if row is None:
            return None
        meta = self.index._doc_meta({row["doc_id"]}).get(row["doc_id"])
        if meta is None:
            return None
        return {"passage_id": int(pid), "doc_id": row["doc_id"], "path": meta["path"],
                "title": meta["title"], "category": meta["category"], "page": row["page"],
                "ordinal": row["ordinal"], "span_ids": json.loads(row["span_ids"]),
                "text_sha": row["text_sha"], "has_equation": bool(row["has_equation"])}

    def search(self, query, k=SEARCH_K, category=None):
        k = max(1, min(int(k), MAX_K))
        mode = self.mode
        try:
            results = self.index.search(query, self.server, k=k, mode=mode, per_doc=1,
                                        category=category or None,
                                        exclude_categories=LIBRARY_EXCLUDE)  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - the embedder failing must not end research
            if mode == "lexical":
                raise
            mode = "lexical"
            self.log.append({"op": "degraded", "reason": f"{type(exc).__name__}: {exc}"[:200]})
            results = self.index.search(query, None, k=k, mode=mode, per_doc=1,
                                        category=category or None,
                                        exclude_categories=LIBRARY_EXCLUDE)  # fmt: skip
        for r in results:
            self.found[r["passage_id"]] = r
        self.log.append({"op": "search", "query": query[:300], "mode": mode,
                         "results": [r["passage_id"] for r in results]})  # fmt: skip
        return results

    def read(self, pid):
        """(result, text) of a passage, recorded as read; None for an unknown passage."""
        result = self._result(pid)
        if result is None:
            return None, ""
        text = self.index.passage_text(result["passage_id"])
        self.read_ids.add(result["passage_id"])
        self.found.setdefault(result["passage_id"], result)
        if self.library is not None:
            self.library.record_reading(self.session, result["span_ids"], "triage")
        self.log.append({"op": "read", "passage": result["passage_id"], "doc": result["doc_id"],
                         "page": result["page"]})  # fmt: skip
        return result, text

    def neighbours(self, result):
        """Ids of the passages just before and after this one in the same document."""
        rows = self.index.db.execute(
            "SELECT id FROM passages WHERE doc_id=? AND (page < ? OR (page = ? AND ordinal < ?)) "
            "ORDER BY page DESC, ordinal DESC LIMIT 1", (result["doc_id"], result["page"],
                                                         result["page"], result["ordinal"]))
        before = [r["id"] for r in rows]
        rows = self.index.db.execute(
            "SELECT id FROM passages WHERE doc_id=? AND (page > ? OR (page = ? AND ordinal > ?)) "
            "ORDER BY page, ordinal LIMIT 1", (result["doc_id"], result["page"], result["page"],
                                               result["ordinal"]))
        return before, [r["id"] for r in rows]

    def equations(self, query, k=5):
        found = []
        found += hand_verified(query, k)  # 2026-11-19: the registry's 99 hand-verified first
        if self.store is not None:
            found += [e for e in self.store.search_equations(query, k=k) if e["overlap"] >= 0.2]
        self.log.append({"op": "equations", "query": query[:200], "results": len(found)})
        return found[:k + 3]

    def resolve(self, source):
        """A verified citation from a source the model gave: by its passage id, or, when it
        gave none (live 2026-11-18: Flash labelled its quotes with a free-text "locator"), the
        passage read in this session that contains the quote. The guarantee is the same: the
        quote is in a passage the platform placed in the model's context."""
        if not isinstance(source, dict):
            raise ValueError("a source is an object {passage_id, quote}")
        quote = source.get("quote")
        pid = source.get("passage_id", source.get("passage", source.get("id")))
        if pid is not None:
            return self.cite(pid, quote)
        q = _norm(quote)
        for read in sorted(self.read_ids):
            if q and match(quote, self.index.passage_text(read)):
                return self.cite(read, quote)
        raise ValueError("no passage_id, and the quote is in no passage read in this session")

    def cite(self, pid, quote):
        """A verified citation, or ValueError naming what is wrong."""
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            raise ValueError(f"passage_id {pid!r} is not a number") from None
        excerpt = self.shown.get(pid)
        if pid not in self.read_ids and not (excerpt and match(quote, excerpt)):
            raise ValueError(f"passage {pid} was not read in this session (read_passage it "
                             f"first; only what you read can be cited)")
        q = _norm(quote)
        if len(q) < QUOTE_MIN:
            raise ValueError(f"the quote from passage {pid} is shorter than {QUOTE_MIN} "
                             f"characters")
        if len(q) > QUOTE_MAX:
            raise ValueError(f"the quote from passage {pid} is longer than {QUOTE_MAX} "
                             f"characters")
        result = self._result(pid)
        text = self.index.passage_text(pid)
        kind = match(quote, text)
        if kind is None:
            raise ValueError(f"the quote is not in passage {pid} (copy it exactly, "
                             f"{QUOTE_MIN}-{QUOTE_MAX} characters)")
        if not self.index.verify_citation(result):
            raise ValueError(f"passage {pid} no longer matches the catalogue")
        if pid not in self.read_ids and self.library is not None:
            # cited from a search excerpt: that excerpt was in the model's context
            self.library.record_reading(self.session, result["span_ids"], "triage")
        return {"passage_id": pid, "doc_id": result["doc_id"], "page": result["page"],
                "title": result["title"], "path": result["path"],
                "text_sha": result["text_sha"], "quote": re.sub(r"\s+", " ", quote).strip(),
                "match": kind, "read": pid in self.read_ids}


def hand_verified(query, k=5) -> list[dict]:
    """Equations of the research registry checked by hand against the printed page
    (``methods`` with extraction status ``verified``: 99 from the math-fidelity ground truth),
    matched by the words of their name and description and the tokens of their LaTeX. Before
    2026-11-19 they were not searchable from the research desk at all."""
    from ..math_store import canon_tokens
    from ..research_registry import REGISTRY, Registry

    if not REGISTRY.exists():
        return []
    words = {w for w in re.findall(r"[a-z]{3,}", str(query).lower())}
    toks = set(canon_tokens(str(query)))
    out = []
    reg = Registry(REGISTRY)
    for m in reg.db.execute("SELECT * FROM methods WHERE extraction_status='verified'"):
        m = dict(m)
        text = f"{m.get('name') or ''} {m.get('description') or ''}".lower()
        shared = words & set(re.findall(r"[a-z]{3,}", text))
        latex = set(canon_tokens(m.get("latex") or ""))
        overlap = (len(shared) / max(1, len(words))) + (
            len(toks & latex) / max(1, len(toks)) if toks else 0.0)
        if overlap >= 0.45:  # below: unrelated pages (2026-11-19 check)
            out.append({"doc_id": m["doc_id"] or "", "page": m["page"], "status": "hand_verified",
                        "latex": m["latex"], "overlap": round(overlap, 3),
                        "name": m.get("name")})  # fmt: skip
    out.sort(key=lambda e: -e["overlap"])
    return out[:k]


def symbol_source(root: Path, name: str, limit=SOURCE_LIMIT) -> str:
    """The source on main of a top-level class or function ``name``, or of a method
    ``Class.method``; a long class is shown as its header and method signatures."""
    name = str(name).strip()
    files = _main_sources(Path(root))
    module = name.removesuffix(".py").replace(".", "/")
    found = [p for p in files if p.removesuffix(".py") == module
             or p.removesuffix("/__init__.py") == module]
    if found:  # a module (live 2026-11-18: Flash asked for "numkit/variance_models")
        return module_outline(found[0], files[found[0]], limit)
    cls, _, method = name.partition(".")
    out = []
    for path, source in sorted(files.items()):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        lines = source.splitlines()
        for node in tree.body:
            if getattr(node, "name", None) != cls:
                continue
            if method and isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if getattr(sub, "name", None) == method:
                        out.append(f"# {path}: {name}\n" + "\n".join(
                            lines[sub.lineno - 1:sub.end_lineno]))
            elif not method:
                segment = "\n".join(lines[node.lineno - 1:node.end_lineno])
                if isinstance(node, ast.ClassDef) and len(segment) > limit:
                    heads = [ast.unparse(s).split("\n", 1)[0] for s in node.body
                             if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
                    segment = (segment[:1500] + "\n    ...\n    # methods: "
                               + "; ".join(h.strip() for h in heads))
                out.append(f"# {path}: {name}\n{segment}")
    text = "\n\n".join(out)
    return text if len(text) <= limit else text[:limit] + "\n...[truncated]"


def module_outline(path, source, limit=SOURCE_LIMIT) -> str:
    """A module whole when short, else its docstring and top-level signatures."""
    if len(source) <= limit:
        return f"# {path}\n{source}"
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return f"# {path}\n{source[:limit]}\n...[truncated]"
    lines = source.splitlines()
    doc = ast.get_docstring(tree) or ""
    heads = [lines[n.lineno - 1] for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    text = f"# {path} (outline: ask repo_source for one name)\n\"\"\"{doc[:800]}\"\"\"\n" + \
        "\n".join(heads)
    return text[:limit]


def roots_overview(roots) -> str:
    """Per root: its target and its goals with their states (titles only). No tests."""
    from .driver import config, load_goal
    from .parking import queue_view

    parts = []
    for root in roots:
        root = Path(root)
        cfg = config(root)
        lines = [f"## run root {root.name}: library {Path(cfg.get('source', '?')).name}"]
        for view in queue_view(root):
            try:
                title = load_goal(root, view["key"]).title
            except (OSError, KeyError, ValueError):
                title = ""
            lines.append(f"- [{view['state']}] {view['key']}: {title}"
                         + (f" -- {view['detail'][:160]}" if view["state"] == "parked" else ""))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


SYSTEM = """You are the strategic General of an autonomous software-engineering platform. Its
workers change Python libraries (isolated copies) through planned objectives: a planner splits
an objective into 1-3 work items, implementers change the code, independent reviewers and a test
gate accept it, and acceptance tests (some hidden from the workers) verify it.

You have tools over the operator's research library (papers, books, technical references and
optionally a code corpus, searchable by keywords) and over the target repositories.
Your job is
to turn research into engineering objectives that are worth doing and that the workers can
complete. Work in this order:
1. Look at the repositories you may target (repo_api, repo_source): what exists, its style.
2. Search the library for methods that would fill a real gap (search_library with descriptive
   queries; you do not know file names). Read the passages that matter (read_passage); use
   search_equations for formulas, and note its status labels: SINGLE SOURCE means unverified.
3. Check that what you propose does not exist yet (repo_api, repo_source).
4. Submit with submit_proposals.

Each objective must:
- have a clear engineering purpose for that library (say it in "rationale"), not merely be
  mentioned in a paper;
- be small: 1-3 work items, at most about 150 changed lines;
- be specified as observable behaviour of the public API in 3-7 numbered requirements that are
  self-contained: state every formula, convention (sample vs population, annualisation, edge
  cases, input validation and the exception raised) in the requirement itself, so that an
  engineer who never sees the paper implements exactly one behaviour, and give at least one
  worked numeric example where a number is computed;
- be testable with fast deterministic pytest tests (no network, subprocesses, files outside a
  temporary directory, sleeps, or third-party packages the library does not already use);
- be consistent with the conventions every objective receives (appended to it after you submit;
  a requirement may override one only by saying so explicitly):
{conventions}
- cite its research basis in "sources": quotes copied exactly from passages you read
  (25-600 characters each). Only what you read can be cited; a quote that is not in the passage
  is refused. Do not claim anything about a paper that you did not read.
"""

TASK = """Propose at most {n} objectives{targets}.

Run roots, their targets and their goals (do not repeat or overlap a recorded, running, parked
or verified goal):

{overview}

submit_proposals takes {{"proposals": [{{"key": "lowercase-with-dashes", "root": "<run root
name>", "title": "...", "description": "Feature request: ...\\n\\nRequirements:\\n1. ...\\n2. ...",
"rationale": "...", "max_items": 1-3, "sources": [{{"passage_id": N, "quote": "exact text",
"supports": "what this quote establishes"}}]}}]}}."""


def _system():
    """The proposer's instructions with the D180 conventions it must write against (live
    2026-11-18: proposals that said "raise ValueError" for every bad input were rejected for
    contradicting the conventions appended after them)."""
    from .goalgen import CONVENTIONS

    lines = CONVENTIONS.split("\n", 1)[1]
    return SYSTEM.replace("{conventions}", "\n".join("  " + x for x in lines.splitlines()))


def proposal_tools(desk: ResearchDesk, roots, require_sources=True, n=3):
    """The tools of a research-informed proposal session; the last submission is in
    ``tools.submitted`` (also the finish result)."""
    names = {Path(r).name: Path(r) for r in roots}
    recorded = recorded_goals(roots)
    out = _Tools()

    def search_library(args):
        results = desk.search(args["query"], args.get("k", SEARCH_K), args.get("category"))
        if not results:
            return ToolResult("no passages found; try other words")
        lines = []
        for r in results:
            flags = " [equation]" if r.get("has_equation") else ""
            title = (r.get("title") or Path(r["path"]).name)[:110]
            shown = excerpt(desk.index.passage_text(r["passage_id"]), args["query"])
            desk.shown[r["passage_id"]] = shown
            lines.append(f"passage {r['passage_id']} | {r['category']} | {title} | p.{r['page']}"
                         f"{flags}\n  {shown}")
        return ToolResult("\n".join(lines))

    def read_passage(args):
        result, text = desk.read(args["passage_id"])
        if result is None:
            return ToolResult(f"no passage {args['passage_id']}", error=True)
        before, after = desk.neighbours(result)
        nav = (f"(previous passage: {before[0] if before else 'none'}; next passage: "
               f"{after[0] if after else 'none'})")
        title = result.get("title") or Path(result["path"]).name
        return ToolResult(f"passage {result['passage_id']} | {title} | {result['category']} | "
                          f"p.{result['page']} {nav}\nText extracted from a PDF: formulas may "
                          f"be garbled; check search_equations or say what is unclear.\n\n"
                          f"{text}")

    def search_equations(args):
        found = desk.equations(args["query"])
        if not found:
            return ToolResult("no extracted equations match (only some pages have extracted "
                              "equations; read the passages instead)")
        from ..math_store import STATUS_LABELS

        labels = {"hand_verified": "HAND-VERIFIED AGAINST THE PRINTED PAGE", **STATUS_LABELS}
        return ToolResult("\n".join(
            f"doc {e['doc_id'][:10]} p.{e['page']} [{labels.get(e['status'], e['status'])}]"
            + (f" {e['name'][:80]}" if e.get("name") else "")
            + f" $${e['latex']}$$" for e in found))

    def repo_api(args):
        root = names.get(args["root"])
        if root is None:
            return ToolResult(f"unknown root; one of {sorted(names)}", error=True)
        return ToolResult(public_api(root))

    def repo_source(args):
        root = names.get(args["root"])
        if root is None:
            return ToolResult(f"unknown root; one of {sorted(names)}", error=True)
        text = symbol_source(root, args["name"])
        return ToolResult(text or f"no top-level class, function or method {args['name']!r} on "
                                  f"main of {args['root']} (it does not exist)")

    def submit(args):
        proposals = args.get("proposals")
        if not isinstance(proposals, list) or not proposals:
            return ToolResult("proposals must be a non-empty list", error=True)
        problems, accepted = [], []
        for i, p in enumerate(proposals[:n], 1):
            if not isinstance(p, dict):
                problems.append(f"proposal {i}: not an object")
                continue
            label = f"proposal {i} ({p.get('key')})"
            problems += [f"{label}: {x}" for x in screen(p, roots, recorded)]
            citations = []
            for s in p.get("sources") or []:
                try:
                    citation = desk.resolve(s)
                except ValueError as exc:
                    where = s.get("passage_id") if isinstance(s, dict) else s
                    problems.append(f"{label}: source {where}: {exc}")
                    continue
                citations.append({**citation, "supports": str(s.get("supports", ""))[:300]})
            if require_sources and not citations:
                problems.append(f"{label}: no verified source (quote what you read)")
            accepted.append({k: p.get(k) for k in ("key", "root", "title", "description",
                                                   "rationale", "max_items")}
                            | {"sources": citations})  # fmt: skip
        if len(proposals) > n:
            problems.append(f"at most {n} proposals")
        if problems:
            return ToolResult("REFUSED; fix these and submit again:\n- " + "\n- ".join(problems),
                              error=True)
        out.submitted = accepted
        return ToolResult("submitted", finish={"proposals": accepted})

    string, integer = {"type": "string"}, {"type": "integer"}
    tools = [
        Tool("search_library", "Search the research library by meaning and keywords. Returns "
             "passage ids, document titles, pages and short excerpts.",
             {"type": "object", "properties": {"query": string, "k": integer,
                                               "category": string}, "required": ["query"]},
             search_library),
        Tool("read_passage", "Read one passage in full (about 1,500 characters), with the ids of "
             "the passages before and after it in the same document.",
             {"type": "object", "properties": {"passage_id": integer},
              "required": ["passage_id"]}, read_passage),
        Tool("search_equations", "Search the extracted equations (LaTeX or words), each with its "
             "extraction status.", {"type": "object", "properties": {"query": string},
                                    "required": ["query"]}, search_equations),
        Tool("repo_api", "The public API (classes, methods, functions with arguments) of a run "
             "root's main.", {"type": "object", "properties": {"root": string},
                              "required": ["root"]}, repo_api),
        Tool("repo_source", "The source on main of a class, function, method (Class.method), or "
             "module (pkg/module.py).",
             {"type": "object", "properties": {"root": string, "name": string},
              "required": ["root", "name"]}, repo_source),
        Tool("submit_proposals", "Submit the objectives (ends the session when accepted).",
             {"type": "object", "properties": {"proposals": {"type": "array", "items": {
                 "type": "object", "properties": {
                     "key": string, "root": string, "title": string, "description": string,
                     "rationale": string, "max_items": integer, "sources": SOURCES},
                 "required": ["key", "root", "title", "description", "max_items"]}}},
              "required": ["proposals"]}, submit),
    ]  # fmt: skip
    if not require_sources:  # the baseline arm: repository tools only
        tools = [t for t in tools if t.name not in ("search_library", "read_passage",
                                                    "search_equations")]
    out.extend(tools)
    return out


class _Tools(list):
    submitted = None


def run_session(folder: Path, roots, client, desk: ResearchDesk, n=3, targets=None,
                require_sources=True, limits: Limits = FLASH_LIMITS):
    """One research-informed proposal session. Returns (outcome, proposals, desk log)."""
    n = max(1, min(int(n), MAX_PROPOSALS))
    tools = proposal_tools(desk, roots, require_sources, n)
    system = _system()
    if not require_sources:
        system = system.split("You have tools over a research library")[0] + (
            "You have tools over the target repositories. Look at what exists (repo_api, "
            "repo_source), then submit objectives with submit_proposals. Each objective must "
            "have a clear engineering purpose, be small (1-3 work items), and be specified in "
            "3-7 self-contained numbered requirements testable with fast deterministic tests, "
            "consistent with these conventions (appended to every objective):\n"
            + _system().split("conventions every objective receives")[1].split("- cite")[0]
            + "Give \"sources\": [] (no library is available).")
    task = TASK.format(n=n, overview=roots_overview(roots),
                       targets=f" for {', '.join(targets)}" if targets else "")
    loop = ToolLoop(client, tools, system, task, Path(folder), limits)
    outcome = loop.run()
    proposals = (outcome.result or {}).get("proposals") or []
    return outcome, proposals, desk.log


def background(sources, limit=BACKGROUND_LIMIT) -> str:
    """The verified quotations of a proposal, as a bounded block for the goal's description.
    Each on one line (never a numbered line, so the requirement count is unchanged)."""
    if not sources:
        return ""
    lines = ["Research background (verbatim quotations verified against the library; context "
             "only: the numbered requirements above are what is binding):"]
    for i, s in enumerate(sources, 1):
        title = (s.get("title") or Path(s.get("path", "")).name or s["doc_id"])[:100]
        line = f"[S{i}] {title}, p.{s['page']}: \"{s['quote']}\""
        if sum(len(x) + 1 for x in lines) + len(line) > limit:
            lines.append(f"[S{i}-] further sources omitted ({len(sources) - i + 1})")
            break
        lines.append(line)
    return "\n".join(lines)
