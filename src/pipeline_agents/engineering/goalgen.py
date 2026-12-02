"""Generated goals (D167, prototype): the platform proposes its own objectives, and an isolated
evaluation process writes and validates the tests that will judge them.

A human wrote every specification, reference implementation and hidden test so far. This is
the controlled prototype of the supply side, with one responsibility per stage and nothing
flowing backwards:

1. **Propose** (Flash, the strategic General; operator-initiated only, ADR-014): from a digest
   of the run roots (targets, queues, parked objectives and why, the architecture of each
   target), up to N objectives as feature requests with numbered, observable requirements.
   The digest holds no test of any objective.
2. **Screen** (deterministic) and **review** (a 27B in a fresh context, specification only):
   key and target valid, 3-7 requirements, bounded size, not a duplicate of a recorded goal,
   no network/subprocess/filesystem-outside-tmp behaviour, independently testable through
   the public API. The review may only accept or reject, with reasons.
3. **Author the evaluation** (a 27B implementation session in an isolated folder,
   ``runs/goalgen/<run>/protected/<key>/``): a reference implementation of the specification
   and ``tests/test_goalgen_<key>.py`` with tests named ``test_r<N>_...`` per requirement.
   Its transcript and products are never shown to the objective's planners, implementers or
   reviewers (they live outside every run root; ``driver audit-holdout`` covers the roots).
4. **Validate** (deterministic, the sandbox): a test is kept only if it fails on the base and
   passes on the reference in two runs; the repository's own tests must not break on the
   reference; at least MIN_TESTS kept, covering at least 60% of the requirements, at least
   two visible and two hidden. The kept tests are split per requirement into the visible part
   and the holdout (HIDDEN_MARKER), as the operator's goals are.
5. **Admit**: the goal JSON (with ``generated`` provenance) is staged in
   ``runs/goalgen/<run>/admitted/``. Only ``driver goalgen admit RUN KEY ROOT`` (an operator)
   puts it in a root's queue, refused when the root already has MAX_QUEUED queued goals or
   the key or a near-identical title exists.

Nothing here runs unattended: scheduler-initiated proposals stay disabled
(``models.STRATEGIC_INITIATORS``), and admission is an operator command.
"""

import ast
import json
import re
import time
from pathlib import Path

from ..context_pack import HIDDEN_MARKER
from ..durable import atomic_json

KEY_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,48}$")
REQ_RE = re.compile(r"^\s*(\d+)\.\s+\S", re.M)
UNSAFE = re.compile(r"\b(network|socket|http|https|urllib|requests\.|subprocess|os\.system|"
                    r"download|internet|email|smtp|ssh|sudo|daemon|background thread)\b", re.I)
MIN_TESTS, MAX_QUEUED, MAX_PROPOSALS = 4, 3, 5
TITLE_OVERLAP = 0.6

PROPOSE_SYSTEM = """You are the strategic General of an autonomous software-engineering platform.
Its workers change open-source Python libraries (isolated copies) through planned objectives:
a planner splits an objective into 1-3 work items, implementers change the code, independent
reviewers and a test gate accept it, and an operator's acceptance tests (some hidden) verify it.

Propose useful new objectives for the repositories below. Each must:
- be a feature or a fix a real user of that library would ask for, fitting the library's design;
- be small: 1-3 work items of at most about 150 changed lines in total;
- be specified as observable behaviour of the public API, as 3-7 numbered requirements, each
  testable with fast deterministic pytest tests (no network, no subprocesses, no files outside
  a temporary directory, no sleeping longer than 0.1 s, no threads that outlive a test);
- not repeat or overlap an objective listed as recorded, running, parked or verified;
- avoid what the parked objectives show the workers cannot yet do, unless smaller.
max_items is 1 when the objective changes one function or one file (a validated one-item goal may
skip the 27B planner, D191); 2-3 only for separable parts.

Answer with one JSON array in a ```json block and nothing after it. Each element:
{"key": "lowercase-with-dashes", "root": "<run root name>", "title": "...",
 "description": "Feature request: ...\\n\\nRequirements:\\n1. ...\\n2. ...",
 "rationale": "why this is useful now", "max_items": 1-3, "protected": []}"""

REVIEW_SYSTEM = """You review a proposed engineering objective before any work or test exists.
Decide only whether the specification is fit to be implemented and independently tested:
- coherent and unambiguous: two careful engineers would implement the same observable behaviour;
- roles and quantifiers are explicit: where participants play different roles (the caller that
  started a computation and the callers that joined it, a writer and its readers, the first
  and later entries), a requirement about "a", "one", "any" or "the other" participant says
  which roles it covers; otherwise it is ambiguous;
- each numbered requirement is observable through the public API with fast deterministic tests;
- small enough for 1-3 work items; consistent with the library's existing design and names;
- safe: no network, subprocesses, files outside a temporary directory, or long waits;
- a "Conventions" block is part of the specification: what it settles is not ambiguous;
- when it quotes research (verbatim quotations, verified to be in the cited documents), the
  requirements agree with the quotations and can be implemented without reading the paper;
- behaviour the specification leaves unspecified is not ambiguity: the Conventions say tests must
  not depend on it, and the evaluation author tests only what is stated. Reject only when a
  stated requirement contradicts another or the Conventions, when a stated requirement's own
  meaning is unclear (including which roles or cases it covers), or when stated behaviour cannot
  be tested without settling something left unstated. Do not reject because an input class or
  an edge case is left unspecified (D193).
Answer with one JSON object in a ```json block:
{"verdict": "accept" or "reject", "reasons": ["..."]}"""

AUTHOR_TASK = """EVALUATION AUTHOR (isolated). You write the reference implementation of the
specification below and the acceptance tests that will judge other engineers' implementations
of it. Nobody who implements this objective later sees your work.

SPECIFICATION ({key}):
{description}

Do both in this one change:
1. Implement the specification in the repository: the smallest correct implementation; every
   existing test must still pass.
2. Create {test_file}: pytest tests through the public API only; at least one test per numbered
   requirement, named test_r<N>_<what> where N is the requirement's number; deterministic and
   fast (each under one second; no network, subprocesses, sleeps over 0.1 s, or files outside
   tmp_path).
   The tests are run later as one file outside the repository's tests directory: do not use
   fixtures or helpers from the repository's conftest.py files; only pytest's built-in
   fixtures (tmp_path, monkeypatch, capsys) are available. Build what a test needs (a
   database, a schema) in the file itself, with a helper function or a fixture defined there.
   Test only what the specification states (its requirements and its conventions): behaviour
   it leaves unspecified must not decide any test.
Run the tests (run_tests {test_file}), then submit."""


# ---- 1. propose


def _main_sources(root: Path, commit=None) -> dict:
    """The library's own Python sources on a run root's main, or at ``commit`` (no tests,
    setup or docs)."""
    from .driver import config, git, layout_of
    from .workspace import load_tree

    files = load_tree(Path(root) / "repo.git", git(Path(root) / "repo.git", "rev-parse",
                                                   commit or "refs/heads/main"),
                      layout_of(config(root)))
    return {path: text for path, text in files.items()
            if path.endswith(".py") and "test" not in path.split("/")[0]
            and "/tests/" not in path and not path.startswith(("setup", "docs/"))}


def named_source(root: Path, proposal: dict, limit=16000, whole=3000, commit=None) -> str:
    """The source on main of what a proposal names, for its review: a top-level class or
    function named in the title or description (a capitalised name, a name with an
    underscore, or one written as a call), whole when it is short, and otherwise its header
    with the methods the text names (``.name`` or ``name(``). Live 2026-11-18: given only the
    public API, the review rejected two seeded proposals twice on conjecture about existing
    behaviour ("FIFOCache may not move a re-assigned key"; it does) that the source settles."""
    text = f"{proposal.get('title', '')}\n{proposal.get('description', '')}"
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))

    def named(name):
        return name in words and len(name) >= 4 and (
            name[0].isupper() or "_" in name.strip("_") or f"{name}(" in text)

    def method_named(name):
        return f".{name}" in text or f"{name}(" in text

    parts = []
    for path, source in sorted(_main_sources(root, commit).items()):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        lines = source.splitlines()
        for node in tree.body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) \
                    or not named(node.name):
                continue
            segment = "\n".join(lines[node.lineno - 1:node.end_lineno])
            if isinstance(node, ast.ClassDef) and len(segment) > whole:
                body = [n for n in node.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                head = lines[node.lineno - 1:(body[0].lineno - 1) if body else node.end_lineno]
                chosen = ["\n".join(lines[n.lineno - 1:n.end_lineno]) for n in body
                          if method_named(n.name)]
                segment = "\n".join(head[:12]) + "\n    ...\n" + "\n\n".join(chosen)
            parts.append((text.find(node.name), f"# {path}: {node.name}\n{segment}",
                          _outline(node, lines, path)))
    return _fit(sorted(parts), limit)


def _outline(node, lines, path) -> str:
    """A part's signatures only: its own first line, and for a class each method's."""
    head = f"# {path}: {node.name} (signatures only: the whole source did not fit)\n"
    out = [lines[node.lineno - 1]]
    if isinstance(node, ast.ClassDef):
        out += [lines[n.lineno - 1] for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return head + "\n".join(out)


def _fit(parts, limit) -> str:
    """Whole parts in order of first mention while they fit; a part that does not fit is
    shown as its signatures, so every named part is represented (D174: live 2026-11-18, the
    hard cut at the limit dropped SchemaError and create_dataclass_schema, both named in
    voluptuous-defaults' requirement 4, from the review's view)."""
    chosen, used = [], 0
    for i, (_, whole, outline) in enumerate(parts):
        rest = sum(len(o) + 2 for _, _, o in parts[i + 1:])  # keep room for later outlines
        if used + len(whole) + rest <= limit:
            chosen.append(whole)
            used += len(whole) + 2
        else:
            chosen.append(outline if used + len(outline) <= limit else outline[:200])
            used += len(chosen[-1]) + 2
    out = "\n\n".join(chosen)
    return out if len(out) <= limit + 400 else out[:limit] + "\n...[truncated]"


def public_api(root: Path, limit=6000, commit=None) -> str:
    """The public API of a run root's main (classes with their public methods, public
    functions, with signatures), compact. Live 2026-11-17: given only an architecture excerpt,
    Flash proposed Table.upsert and a cachedmethod clear(), both of which exist."""
    files = _main_sources(root, commit)
    lines = []
    for path in sorted(files):
        try:
            tree = ast.parse(files[path])
        except SyntaxError:
            continue

        def sig(node):
            args = [a.arg for a in node.args.args if a.arg not in ("self", "cls")]
            return f"{node.name}({', '.join(args)})"

        names = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and \
                    not node.name.startswith("_"):
                names.append(sig(node))
            elif isinstance(node, ast.ClassDef):
                methods = [sig(n) for n in node.body
                           if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and (not n.name.startswith("_") or n.name == "__init__")]
                # a private class's public methods are public behaviour too (cachetools'
                # wrappers get cache_clear and cache_info from a private base class)
                if not node.name.startswith("_") or any(not m.startswith("__init__")
                                                        for m in methods):
                    names.append(f"class {node.name}: " + ", ".join(methods))
        if names:
            lines.append(f"{path}: " + "; ".join(names))
    text = "\n".join(lines)
    return text if len(text) <= limit else text[:limit] + "\n...[truncated]"


def project_digest(roots, limit=2500) -> str:
    """What the proposer sees: per root, the target, its goals and their states (titles only),
    parked objectives with their reasons, and the architecture of main (bounded). No tests."""
    from .driver import architecture_map, config, load_goal
    from .parking import queue_view

    parts = []
    for root in roots:
        root = Path(root)
        cfg = config(root)
        lines = [f"## run root {root.name}: {Path(cfg.get('source', '?')).name} "
                 f"(commit {str(cfg.get('commit', ''))[:12]})"]
        for view in queue_view(root):
            try:
                title = load_goal(root, view["key"]).title
            except (OSError, KeyError, ValueError):
                title = ""
            lines.append(f"- [{view['state']}] {view['key']}: {title}"
                         + (f" -- {view['detail'][:200]}" if view["state"] == "parked" else ""))
        try:
            lines.append("Public API of main (do not propose what exists):\n" + public_api(root))
        except Exception as exc:  # noqa: BLE001 - a digest without it is still useful
            lines.append(f"(public API unavailable: {type(exc).__name__})")
        try:
            arch = architecture_map(root)
        except Exception as exc:  # noqa: BLE001 - a digest without the map is still useful
            arch = f"(architecture unavailable: {type(exc).__name__})"
        lines.append("Architecture of main (excerpt):\n" + arch[:limit])
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def flash_chat(initiator="operator", context=16384):
    """A chat callable on a guarded Flash session (the caller stops ``chat.runtime``).
    Raises PermissionError for any initiator ADR-014 does not authorize (``scheduler``)."""
    from ..strategic_runtime import StrategicRuntime

    runtime = StrategicRuntime(purpose="operational", initiator=initiator, context=context)
    runtime.start()

    def chat(messages, max_tokens=12000):
        # a bounded reasoning budget (as the operator's Flash windows use): live 2026-11-17 a
        # proposal without one spent all 8,192 tokens reasoning and wrote no answer
        response = runtime.chat(messages, max_tokens=max_tokens, timeout=1800,
                                extra={"reasoning_budget_tokens": 4096})
        choice = response["choices"][0]
        chat.last = {"content": choice["message"].get("content") or "",
                     "reasoning": choice["message"].get("reasoning_content") or "",
                     "finish_reason": choice.get("finish_reason"),
                     "usage": response.get("usage"), "timings": response.get("timings")}
        return chat.last["content"]

    chat.runtime = runtime
    return chat


def _json_block(text, kind):
    found = re.findall(r"```(?:json)?\s*(.*?)```", text or "", re.S)
    for candidate in reversed(found or [text or ""]):
        try:
            value = json.loads(candidate.strip())
        except ValueError:
            continue
        if isinstance(value, kind):
            return value
    raise ValueError(f"no JSON {kind.__name__} in the answer")


def propose(chat, digest, n=3, record=None) -> list[dict]:
    """Proposals from the strategic model; ``record`` (a path) keeps the raw answer whatever
    happens next (live 2026-11-17: an unparsable answer was lost)."""
    n = max(1, min(int(n), MAX_PROPOSALS))
    answer = chat([{"role": "system", "content": PROPOSE_SYSTEM},
                   {"role": "user", "content": f"Propose at most {n} objectives.\n\n{digest}"}])
    if record is not None:
        atomic_json(Path(record), getattr(chat, "last", None) or {"content": answer})
    items = _json_block(answer, list)
    return [i for i in items if isinstance(i, dict)][:n]


# ---- 2. screen and review


def _words(text):
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if len(w) > 2}


def recorded_goals(roots) -> list[dict]:
    out = []
    for root in roots:
        for path in sorted((Path(root) / "goals").glob("*.json")):
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            out.append({"root": Path(root).name, "key": data.get("key", path.stem),
                        "title": data.get("title", "")})
    return out


def screen(proposal: dict, roots, recorded=None) -> list[str]:
    """Deterministic problems of a proposal ([] when it may go to review)."""
    names = {Path(r).name: Path(r) for r in roots}
    recorded = recorded_goals(roots) if recorded is None else recorded
    problems = []
    key, title = str(proposal.get("key", "")), str(proposal.get("title", ""))
    description = str(proposal.get("description", ""))
    if not KEY_RE.match(key):
        problems.append(f"key {key!r} is not lowercase-with-dashes (3-49 characters)")
    if proposal.get("root") not in names:
        problems.append(f"unknown run root {proposal.get('root')!r}")
    if not 10 <= len(title) <= 120:
        problems.append("the title must be 10-120 characters")
    numbers = [int(n) for n in REQ_RE.findall(description)]
    if not 3 <= len(numbers) <= 7 or numbers != list(range(1, len(numbers) + 1)):
        problems.append("the description needs 3-7 requirements numbered 1., 2., ...")
    try:
        items = int(proposal.get("max_items") or 0)
    except (TypeError, ValueError):
        items = 0
    if not 1 <= items <= 3:
        problems.append("max_items must be 1-3")
    unsafe = sorted({m.group(0).lower() for m in UNSAFE.finditer(description)})
    if unsafe:
        problems.append(f"behaviour outside the sandbox: {', '.join(unsafe)}")
    for goal in recorded:
        if goal["key"] == key:
            problems.append(f"the key exists in {goal['root']}")
            continue
        a, b = _words(title), _words(goal["title"])
        if a and b and len(a & b) / len(a | b) >= TITLE_OVERLAP:
            problems.append(f"overlaps the recorded goal {goal['key']} ({goal['title']})")
    return problems


def review(complete, proposal: dict, api: str = "", source: str = "") -> dict:
    """The 27B's verdict on the specification (``complete``: messages -> text), with the
    target's public API so that it can see what already exists, and the source of what the
    proposal names so that it can check what the proposal says about existing behaviour."""
    text = (f"TARGET: run root {proposal['root']}\nKEY: {proposal['key']}\nTITLE: "
            f"{proposal['title']}\n\n{proposal['description']}")
    if api:
        text += ("\n\nPUBLIC API OF THE TARGET TODAY (an objective that adds what already exists, "
                 "or changes an existing method's behaviour without saying so, is to be "
                 "rejected):\n" + api)
    if source:
        text += ("\n\nSOURCE ON MAIN OF WHAT THE PROPOSAL NAMES (check every statement about "
                 "existing behaviour against it; a doubt this source settles is not a reason "
                 "to reject):\n" + source)
    answer = complete([{"role": "system", "content": REVIEW_SYSTEM},
                       {"role": "user", "content": text}])
    try:
        verdict = _json_block(answer, dict)
    except ValueError:
        return {"verdict": "reject", "reasons": ["the review gave no verdict"]}
    if verdict.get("verdict") not in ("accept", "reject"):
        return {"verdict": "reject", "reasons": ["the review gave no valid verdict"]}
    return {"verdict": verdict["verdict"], "reasons": [str(r)[:400] for r in
                                                      verdict.get("reasons") or []][:8]}


MAX_REVISIONS = 2  # D178: rewordings of a rejected specification before it is given up
REVISE_SYSTEM = """You revise the specification of a proposed engineering objective that an
independent review rejected. Resolve every finding by making the specification precise: state
the exact accepted inputs, the exception raised in each case and which check comes first, exact
tolerances and the exact behaviour in each edge case the finding names. Keep the objective, its
key, its title and its scope: do not add features, and drop a requirement rather than widen
it. Keep 3-7 numbered requirements, each observable through the public API. Keep worked
numeric examples exact. If a finding shows that the objective's capability already exists, or
that it cannot be made precise without becoming a different objective, give it up instead:
{"abandon": "why"}. Otherwise answer with one JSON object in a ```json block:
{"description": "Feature request: ...\\n\\nRequirements:\\n1. ...", "changes": ["..."]}"""
# D178: findings that no rewording can fix (live 2026-11-18: a duplicate of sharpe_ci was
# "revised" into a re-specification of the existing functions, and rejected again)
UNREVISABLE = re.compile(r"\balready (exists?|includes?|provides?|implements?|has|offers?|"
                         r"supports?|exposes?)\b|\bduplicat", re.I)


def revise(complete, proposal: dict, reasons, api: str = "", source: str = "") -> dict | None:
    """D178: a reworded specification answering a review's findings (``complete``: messages ->
    text; a fresh context). None when the answer is unusable. The research background, if any,
    is kept verbatim (it is verified text, not the reviser's to change)."""
    from .proposer import background

    block = background(proposal.get("sources") or [])
    own = proposal["description"].replace(block, "").replace(CONVENTIONS, "").rstrip()
    text = (f"KEY: {proposal['key']}\nTITLE: {proposal['title']}\n\nSPECIFICATION:\n{own}\n\n"
            "REVIEW FINDINGS:\n" + "\n".join(f"- {r}" for r in reasons))
    if CONVENTIONS in proposal["description"]:
        text += "\n\nCONVENTIONS (part of the specification, kept as is; do not restate them):\n" \
            + CONVENTIONS
    if block:
        text += "\n\nRESEARCH BACKGROUND (context, kept as is):\n" + block
    if api:
        text += "\n\nPUBLIC API OF THE TARGET TODAY:\n" + api
    if source:
        text += "\n\nSOURCE ON MAIN OF WHAT THE PROPOSAL NAMES:\n" + source
    if any(UNREVISABLE.search(str(r)) for r in reasons):
        return None
    try:
        answer = _json_block(complete([{"role": "system", "content": REVISE_SYSTEM},
                                       {"role": "user", "content": text}]), dict)
    except ValueError:
        return None
    if answer.get("abandon"):
        return None
    description = str(answer.get("description") or "").strip()
    if not description or not REQ_RE.search(description):
        return None
    if CONVENTIONS in proposal["description"]:
        description = description.replace(CONVENTIONS, "").rstrip() + "\n\n" + CONVENTIONS
    if block:
        description += "\n\n" + block
    return {**proposal, "description": description,
            "revisions": list(proposal.get("revisions") or []) + [
                {"reasons": list(reasons), "changes": [str(c)[:300] for c in
                                                       answer.get("changes") or []][:10]}]}


# ---- 3. author the evaluation (isolated)

SALVAGEABLE = ("timeout", "stuck", "steps")  # D210: author endings judged by validation
AUTHOR_SECONDS = 3600  # D181: charged seconds of an evaluation author (implementers: 2,400)
AUTHOR_STEPS = 50


def AUTHOR_LIMITS(base):  # noqa: N802 - a limits constructor, named like the constants it replaces
    """D181: an evaluation author writes a reference implementation and a test suite in one
    session; live 2026-11-18 two of four accepted goals were lost when their authors used the
    implementers' 2,400 charged seconds without submitting (the two that submitted used 893 s
    and 1,239 s)."""
    from dataclasses import replace

    return replace(base, max_seconds=max(base.max_seconds, AUTHOR_SECONDS),
                   max_steps=max(base.max_steps, AUTHOR_STEPS))


REFERENCE_NOTE = """

REFERENCE ALREADY IN THE WORKSPACE (D210): Flash Next wrote and ran a reference implementation of
this specification; it has been placed in the workspace as {paths}. Start from it: check it against
every numbered requirement (it is context, not authority: correct it where it disagrees with the
specification), then write the acceptance tests. Do not rewrite it from scratch."""
_REF_HEADER = re.compile(r"^# ([A-Za-z_][\w./-]*\.py)$", re.M)


def reference_files(proposal: dict, main_sources: dict, windows: Path | None = None) -> dict:
    """D210: the library files of Flash's executed reference (``try_code``) for a proposal: from
    the try record (``proposal["reference"]``: window and try id) when there is one, else from
    the reference block the desk appended to the description. Only new library modules that
    compile are seeded (never tests, never a file main already has: no wholesale rewrites)."""
    files = {}
    ref = proposal.get("reference") or {}
    if ref.get("window") and ref.get("try"):
        from ..strategy.authority import WINDOWS

        path = Path(windows or WINDOWS) / str(ref["window"]) / f"try-{ref['try']}.json"
        try:
            files = dict(json.loads(path.read_text()).get("files") or {})
        except (OSError, ValueError):
            files = {}
    if not files:
        text = str(proposal.get("description") or "")
        start = text.find("Reference implementation (written by Flash Next")
        if start >= 0:
            block = text[text.find("\n", start) + 1:]
            heads = list(_REF_HEADER.finditer(block))
            for i, m in enumerate(heads):
                end = heads[i + 1].start() if i + 1 < len(heads) else len(block)
                files[m.group(1)] = block[m.end() + 1:end].rstrip() + "\n"
    out = {}
    for path, source in files.items():
        name = Path(path).name
        if path in main_sources or path.startswith("tests/") or "/tests/" in path:
            continue
        if name.startswith("test_") or name == "conftest.py" or not path.endswith(".py"):
            continue
        try:
            compile(source, path, "exec", dont_inherit=True)
        except SyntaxError:
            continue  # truncated in the description, or broken: not seeded
        out[path] = source
    return out


def degeneracy_check(root: Path, package: dict) -> dict:
    """D215: the degeneracy probe of an evaluation package (``rejectability.check``)."""
    from .driver import service
    from .rejectability import check

    try:
        return check(service(root), package["base"], package.get("files") or {},
                     package.get("tests") or "")  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - the probe informs; it never fails validation
        return {"ran": False, "why": f"{type(exc).__name__}: {exc}"[:300], "invariant": []}


def test_file_of(key) -> str:
    return f"tests/test_goalgen_{key.replace('-', '_')}.py"


def _set_aside_stale_session(session: Path, base: str):
    """D232: an author session checkpointed on an older main cannot resume (live 11-21: the
    restore raised and every evaluation round of the pass exited 1). Its folder is kept, renamed
    ``session-<old base>-<n>``, and the author starts fresh on the current main."""
    checkpoint = session / "checkpoint.json"
    try:
        old = json.loads(checkpoint.read_text())["workspace"]["base_commit"]
    except (OSError, ValueError, KeyError, TypeError):
        return
    if old == base:
        return
    n = 1
    while (session.parent / f"session-{str(old)[:10]}-{n}").exists():
        n += 1
    session.rename(session.parent / f"session-{str(old)[:10]}-{n}")


def author(root: Path, proposal: dict, client, folder: Path) -> dict:
    """An isolated 27B implementation session writes the reference and the tests. Returns
    {"status", "files": {path: text}, "tests": source, "base": commit, ...}."""
    from .adapter import MANAGER_LIMITS
    from .driver import config, git, layout_of, service
    from .session import EngineeringTask, EngineerSession
    from .workspace import Workspace

    cfg = config(root)
    base = git(root / "repo.git", "rev-parse", "refs/heads/main")
    ws = Workspace.from_repo(root / "repo.git", base, layout=layout_of(cfg),
                             protected=tuple(proposal.get("protected") or ()))  # fmt: skip
    test_file = test_file_of(proposal["key"])
    issue = AUTHOR_TASK.format(key=proposal["key"], test_file=test_file,
                               description=proposal["description"])
    seeded = reference_files(proposal, _main_sources(root, base))
    for path, text in seeded.items():  # D210: start from Flash's executed reference
        ws.create(path, text)
    if seeded:
        issue += REFERENCE_NOTE.format(paths=", ".join(sorted(seeded)))
    task = EngineeringTask(issue=issue, targets=(test_file,))
    folder.mkdir(parents=True, exist_ok=True)
    _set_aside_stale_session(folder / "session", base)
    session = EngineerSession(ws, client, folder / "session", task, service(root, cfg),
                              AUTHOR_LIMITS(MANAGER_LIMITS), commit=base)  # fmt: skip
    result = session.run()
    files = dict(result.files)
    tests = files.pop(test_file, "")
    package = {"status": result.status, "files": files, "tests": tests, "base": base,
               "test_file": test_file, "summary": result.summary,
               "seeded": sorted(seeded)}  # fmt: skip
    atomic_json(folder / "package.json", package)
    return package


# ---- 4. validate


def _test_functions(tree):
    return [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name.startswith("test")]  # fmt: skip


# pytest's own fixtures: available to a test file run on its own
BUILTIN_FIXTURES = frozenset({
    "tmp_path", "tmp_path_factory", "tmpdir", "tmpdir_factory", "monkeypatch", "capsys",
    "capsysbinary", "capfd", "capfdbinary", "caplog", "recwarn", "request", "pytestconfig",
    "cache", "record_property", "record_testsuite_property", "subtests"})


def undefined_fixtures(source: str) -> list[str]:
    """Parameters of the test functions that neither pytest, nor a fixture or a parametrize
    of the file itself provides (2026-11-17: every test of an authored goal used the
    repository's ``db`` fixture from tests/conftest.py, absent where the goal's tests run)."""
    tree = ast.parse(source)
    defined = set(BUILTIN_FIXTURES)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                "fixture" in ast.unparse(d) for d in node.decorator_list):
            defined.add(node.name)
    missing = set()
    for fn in _test_functions(tree):
        params = set()
        for d in fn.decorator_list:
            if isinstance(d, ast.Call) and "parametrize" in ast.unparse(d.func) and d.args \
                    and isinstance(d.args[0], ast.Constant) and isinstance(d.args[0].value, str):
                params |= {x.strip() for x in d.args[0].value.split(",")}
        for a in fn.args.args + fn.args.kwonlyargs:
            if a.arg not in defined and a.arg not in params:
                missing.add(a.arg)
    return sorted(missing)


def _segment(source, node):
    lines = source.splitlines()
    start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
    return "\n".join(lines[start - 1:node.end_lineno])


def split(tests_source: str, keep: list[str]) -> tuple[str, str, dict]:
    """(visible part, hidden part, {name: "visible"|"hidden"}): the module header (imports,
    helpers, fixtures) and about half the kept tests are visible; per requirement the first
    test of an odd-numbered requirement is visible and of an even one hidden, further tests
    alternate. Tests that were not kept are left out."""
    tree = ast.parse(tests_source)
    tests = {n.name: n for n in _test_functions(tree)}
    header = [n for n in tree.body if n not in tests.values()]
    by_req = {}
    for name in sorted(keep):
        found = re.match(r"test_r(\d+)_", name)
        by_req.setdefault(int(found.group(1)) if found else 0, []).append(name)
    side = {}
    for req, names in sorted(by_req.items()):
        for i, name in enumerate(names):
            side[name] = "visible" if (req + i) % 2 else "hidden"
    visible = "\n".join(_segment(tests_source, n) for n in header)
    visible += "\n\n\n" + "\n\n\n".join(_segment(tests_source, tests[k]) for k in sorted(side)
                                        if side[k] == "visible")  # fmt: skip
    hidden = "\n\n\n".join(_segment(tests_source, tests[k]) for k in sorted(side)
                           if side[k] == "hidden")  # fmt: skip
    return visible.strip() + "\n", hidden.strip() + "\n", side


def validate(root: Path, proposal: dict, package: dict, tests_service=None) -> dict:
    """The deterministic evaluation of an evaluation package (see the module docstring)."""
    from .driver import service

    tests = tests_service or service(root)
    source, base = package.get("tests", ""), package["base"]
    report = {"ok": False, "problems": [], "kept": [], "dropped": {}}
    try:
        names = [n.name for n in _test_functions(ast.parse(source))]
        compile(source, "<goal tests>", "exec", dont_inherit=True)
    except SyntaxError as exc:
        report["problems"].append(f"the tests do not compile: {exc.msg}")
        return report
    if package.get("status") != "submitted":
        # D210: a package whose author ran out of time or got stuck after writing a reference
        # and tests is judged by the deterministic validation below (tests fail on the base, pass
        # twice on the reference, distinguish them, cover the requirements); the submit call is
        # only the model's claim. Live 2026-11-20: spanning-incremental-t was stuck after its own
        # tests passed and was rejected unexamined.
        if package.get("status") in SALVAGEABLE and package.get("files") and source.strip():
            report["salvaged"] = package["status"]
        else:
            report["problems"].append(
                f"the evaluation author did not submit ({package['status']})")
    missing = undefined_fixtures(source)
    if missing:
        report["problems"].append(f"the tests use fixtures the file does not define: "
                                  f"{', '.join(missing)} (a repository conftest.py is not "
                                  f"available where the goal's tests run)")  # fmt: skip
    checks = {"test_goal.py": source}
    on_base = tests.run(base, None, [], checks)
    on_ref = [tests.run(base, package["files"], [], checks) for _ in range(2)]
    if not (on_base.reported and all(r.reported for r in on_ref)):
        report["problems"].append("a validation run did not report")
        return report
    def outcome(report, name):
        # a parametrized test passes only when every case does; none reported: did not run
        node = f"checks/test_goal.py::{name}"
        found = [o for t, o in report.outcomes.items() if t == node or t.startswith(node + "[")]
        if not found:
            return None
        if all(o == "pass" for o in found):
            return "pass"
        return "error" if any(o == "error" for o in found) else "fail"

    for name in names:
        before = outcome(on_base, name)
        after = [outcome(r, name) for r in on_ref]
        if after != ["pass", "pass"]:
            report["dropped"][name] = f"does not pass on the reference ({after})"
        elif before == "pass":
            report["dropped"][name] = "passes on the base (does not distinguish)"
        else:
            report["kept"].append(name)
    evaluation = tests.evaluate(base, package["files"], None, None)
    broken = list(evaluation.regression.broken) if evaluation.regression else []
    if broken:
        report["problems"].append(f"the reference breaks repository tests: {broken[:5]}")
    requirements = {int(n) for n in REQ_RE.findall(proposal["description"])}
    covered = {int(m.group(1)) for k in report["kept"] if (m := re.match(r"test_r(\d+)_", k))}
    report["coverage"] = f"{len(covered & requirements)} of {len(requirements)} requirements"
    if len(report["kept"]) < MIN_TESTS:
        report["problems"].append(f"only {len(report['kept'])} tests distinguish the reference "
                                  f"from the base (at least {MIN_TESTS})")
    if requirements and len(covered & requirements) < 0.6 * len(requirements):
        report["problems"].append(f"the kept tests cover {report['coverage']}")
    if not report["problems"]:
        visible, hidden, side = split(source, report["kept"])
        counts = {s: list(side.values()).count(s) for s in ("visible", "hidden")}
        if min(counts.values()) < 2:
            report["problems"].append(f"too few tests for both parts: {counts}")
        report.update(split=side, visible=visible, hidden=hidden)
    report["ok"] = not report["problems"]
    return report


# ---- 5. admit


# D180: conventions every generated goal shares, stated once. Live 2026-11-18: 3 of 4 review
# rejections of generated goals named the same unstated details (int and float subclasses,
# bool, non-list iterables, which check comes first, tolerances); each round of rewording drew
# the next one. The conventions settle them for every goal, the review reads them as part of
# the specification, and the evaluation author tests nothing they leave open.
CONVENTIONS_V1 = """\
Conventions (part of this specification; a numbered requirement may override them):
- "int" and "float" include their subclasses; bool is not a number. "A number" is an int or a float.
- "A sequence" is a list or a tuple; other iterables are rejected with TypeError.
- When several arguments are invalid, every TypeError check comes before any ValueError check;
  among checks of the same exception type the order is unspecified.
- Floating-point results are compared with a relative tolerance of 1e-9 unless stated.
- Behaviour no requirement or convention states is unspecified: tests must not depend on it."""
# D192 (2026-11-19): non-finite floats were named in 9 of 53 recorded review rejections (5 goals)
CONVENTIONS = CONVENTIONS_V1.replace(
    "\n- \"A sequence\"",
    "\n- NaN and positive or negative infinity are floats but not valid numbers: an input holding "
    "one is\n  rejected with ValueError (a value check) unless a requirement says otherwise.\n"
    "- \"A sequence\"", 1)


def with_conventions(proposal: dict) -> dict:
    """D180: the conventions block, once, after the requirements (never a numbered line); a
    description carrying the earlier block gets the current one in its place (D192)."""
    text = proposal.get("description", "")
    if CONVENTIONS in text:
        return proposal
    if CONVENTIONS_V1 in text:
        return {**proposal, "description": text.replace(CONVENTIONS_V1, CONVENTIONS, 1)}
    return {**proposal, "description": text.rstrip() + "\n\n" + CONVENTIONS}


def with_background(proposal: dict) -> dict:
    """D172: a research-informed proposal's verified quotations, appended to its description
    as a bounded background block, so the review, the evaluation author and later the
    planners and implementers see the research the objective rests on, labelled as context
    (the numbered requirements stay what is binding)."""
    from .proposer import background

    block = background(proposal.get("sources") or [])
    if not block or block in proposal.get("description", ""):
        return proposal
    return {**proposal, "description": proposal["description"].rstrip() + "\n\n" + block}


def goal_record(proposal: dict, report: dict, run_id: str) -> dict:
    acceptance = report["visible"] + "\n\n" + HIDDEN_MARKER + "\n" + report["hidden"]
    return {"key": proposal["key"], "title": proposal["title"],
            "description": proposal["description"], "acceptance": acceptance,
            "protected": list(proposal.get("protected") or []),
            "max_items": int(proposal.get("max_items") or 2),
            "generated": {"run": run_id,
                          "proposer": proposal.get("proposer", "flash (operator-initiated)"),
                          **({"provenance": proposal["provenance"]}
                             if proposal.get("provenance") else {}),
                          "reviewer": "qwen3.8:27b (fresh context)",
                          "evaluation_author": "qwen3.8:27b (isolated session)",
                          "kept_tests": len(report["kept"]), "coverage": report["coverage"],
                          "revisions": len(proposal.get("revisions") or []),
                          "sources": [{k: c.get(k) for k in ("doc_id", "page", "path", "title",
                                                              "passage_id", "quote")}
                                      for c in proposal.get("sources") or []],
                          "validated": time.time()},
            # 2026-11-19: a strategic work package keeps its order (goals it waits for) and
            # its place in the plan hierarchy (initiative, milestone, package, window)
            **({"after": [str(a) for a in proposal["after"]]} if proposal.get("after") else {}),
            **({"strategy": dict(proposal["strategy"])} if proposal.get("strategy") else {})}
    # fmt: skip


def admit(run_dir: Path, key: str, root: Path) -> Path:
    """An operator puts a staged, validated goal into a root's queue (bounded, deduplicated)."""
    from .parking import queue_view

    root = Path(root)
    goal = json.loads((Path(run_dir) / "admitted" / f"{key}.json").read_text())
    if (root / "goals" / f"{key}.json").exists():
        raise FileExistsError(f"{root.name} already has a goal {key}")
    queued = [v for v in queue_view(root) if v["state"] in ("queued", "waiting")]
    if len(queued) >= MAX_QUEUED:
        raise PermissionError(f"{root.name} already has {len(queued)} queued goals")
    problems = screen(goal | {"root": root.name}, [root])
    if problems:
        raise ValueError("; ".join(problems))
    target = root / "goals" / f"{key}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(target, goal)
    return target


# ---- the pipeline (operator-run stages)


def run_dir(main: Path, run_id=None) -> Path:
    run_id = run_id or time.strftime("%Y%m%dT%H%M%S")
    path = Path(main) / "runs" / "goalgen" / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def stage_propose(folder: Path, roots, chat, n=3) -> list[dict]:
    digest = project_digest(roots)
    (folder / "digest.md").write_text(digest)
    proposals = propose(chat, digest, n, record=folder / "answer.json")
    recorded = recorded_goals(roots)
    for p in proposals:
        p["screen"] = screen(p, roots, recorded)
    atomic_json(folder / "proposals.json", proposals)
    (folder / "evaluate.pending").write_text("flagged by the propose stage (D177)\n")
    return proposals


def withdraw_proposal(folder: Path, key: str, reason: str, by: str) -> dict:
    """D262: take a proposal out of its run's evaluation, recorded as stage ``withdrawn`` (the
    evaluation skips recorded proposals). Taken under the run's evaluation lock: refused while
    the run is being evaluated, or once the proposal is staged (reserved or admitted)."""
    import fcntl

    folder = Path(folder)
    keys = [p.get("key") for p in json.loads((folder / "proposals.json").read_text())]
    if key not in keys:
        raise KeyError(f"no proposal {key!r} in {folder.name}")
    with (folder / "evaluate.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"run {folder.name} is being evaluated now; withdraw after it "
                               "ends") from None  # fmt: skip
        record_path = folder / "record.json"
        record = json.loads(record_path.read_text()) if record_path.exists() else {}
        stage = (record.get(key) or {}).get("stage")
        if stage == "staged":
            raise ValueError(f"{key} is already staged (reserved or admitted): withdraw the goal")
        if stage == "withdrawn":
            return record[key]
        record[key] = {"stage": "withdrawn", "reason": str(reason)[:1000], "by": by,
                       "time": time.time(), "previous": stage}  # fmt: skip
        atomic_json(record_path, record)
        if all(k in record for k in keys) and not (folder / "waiting.json").exists():
            atomic_json(folder / "evaluate.done", {"run": folder.name, "withdrawn": [key]})
        return record[key]


def stage_evaluate(folder: Path, roots, complete, client, only=None, also_recorded=(),
                   revisions=True, on_staged=None) -> dict:
    """Review, author and validate every screened proposal; stage the validated ones."""
    names = {Path(r).name: Path(r) for r in roots}
    proposals = json.loads((folder / "proposals.json").read_text())
    record_path = folder / "record.json"
    out = json.loads(record_path.read_text()) if record_path.exists() else {}
    waiting = {}
    for p in proposals:
        key = p.get("key")
        if (only and key not in only) or key in out:
            continue  # resumable: a finished proposal is not evaluated again
        from . import evaldeps

        implied = evaldeps.effective_after(p, proposals, names.get(p.get("root")))
        if implied != list(p.get("after") or []):
            # D234: the implied edges are the proposal's own from here on, so the dependency
            # check and the admitted goal (planning waits on its ``after``) both carry them
            p = {**p, "after": implied}
        if p.get("after") and p.get("root") in names:  # D206: prerequisites first
            deps = evaldeps.check(names[p["root"]], p, proposals, out)
            if deps["state"] == "waiting":
                waiting[key] = deps["waiting"]
                continue
            if deps["state"] == "blocked":
                out[key] = {"stage": "dependency", "problems": deps["problems"]}
                atomic_json(record_path, out)
                continue
        p = with_background(with_conventions(p))
        # the stored screen is the proposer stage's; a proposal written by hand (an operator's
        # seeded goal) may carry an empty one: screen it again here, before any model time
        # (live 2026-11-18: a seeded goal was authored and validated, then refused at admission)
        problems = list(p.get("screen") or [])
        # D177: also against the reserve (validated goals not yet admitted), before model time
        recorded = recorded_goals(roots) + [g for g in also_recorded if g.get("key") != key]
        problems += [x for x in screen(p, roots, recorded) if x not in problems]
        if problems:
            out[key] = {"stage": "screen", "problems": problems}
        else:
            try:
                api = public_api(names[p["root"]])
            except Exception:  # noqa: BLE001 - the review still runs without it
                api = ""
            try:
                source = named_source(names[p["root"]], p)
            except Exception:  # noqa: BLE001 - the review still runs without it
                source = ""
            verdict = review(complete, p, api, source)
            atomic_json(folder / "review" / f"{key}.json", verdict)
            # D178: a rejected specification is reworded against the findings and reviewed
            # again in a fresh context (bounded); the review still has to accept it
            for n in range(1, (MAX_REVISIONS if revisions else 0) + 1):
                if verdict["verdict"] == "accept":
                    break
                revised = revise(complete, p, verdict["reasons"], api, source)
                if revised is None or screen(revised, roots, recorded):
                    break
                p = revised
                atomic_json(folder / "review" / f"{key}.revision-{n}.json",
                            {"description": p["description"], **p["revisions"][-1]})
                verdict = review(complete, p, api, source)
                atomic_json(folder / "review" / f"{key}.json", verdict)
            if verdict["verdict"] != "accept":
                out[key] = {"stage": "review", "reasons": verdict["reasons"],
                            "revisions": len(p.get("revisions") or [])}
            else:
                package = author(names[p["root"]], p, client, folder / "protected" / key)
                report = validate(names[p["root"]], p, package)
                atomic_json(folder / "protected" / key / "validation.json", report)
                public = {k: v for k, v in report.items()
                          if k not in ("visible", "hidden", "split")}  # fmt: skip
                atomic_json(folder / "validation" / f"{key}.json", public)
                if report["ok"]:
                    # D215: can the tests reject? A statistic the reference computes that keeps
                    # its value for every varied input makes a requirement unable to fail
                    degeneracy = degeneracy_check(names[p["root"]], package)
                    atomic_json(folder / "protected" / key / "degeneracy.json", degeneracy)
                    public["degeneracy"] = {k: degeneracy.get(k) for k in (
                        "ran", "invariant", "size_only", "edge", "why")}
                    atomic_json(folder / "validation" / f"{key}.json", public)
                    if degeneracy.get("invariant"):
                        from .rejectability import describe

                        report["ok"] = False
                        report["problems"] = [
                            "a statistic of the reference cannot vary (D215): " + line
                            for line in describe(degeneracy)]
                if not report["ok"]:
                    out[key] = {"stage": "validation", "problems": report["problems"]}
                else:
                    atomic_json(folder / "admitted" / f"{key}.json",
                                goal_record(p, report, folder.name))  # fmt: skip
                    out[key] = {"stage": "staged", "kept": len(report["kept"]),
                                "coverage": report["coverage"]}
                    if on_staged is not None:  # D177: reserved at once, not after the round
                        try:
                            out[key]["reserved"] = str(on_staged(key, p))
                        except (ValueError, PermissionError) as exc:
                            out[key]["reserve_refused"] = str(exc)[:300]
        atomic_json(record_path, out)
    from . import evaldeps

    evaldeps.write_waiting(folder, waiting)  # D206
    return out
