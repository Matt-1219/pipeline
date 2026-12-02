"""A strategic window (2026-11-19): one bounded Flash Next session over the whole program.

Order, every step recorded under ``runs/strategy/windows/<id>/``:

1. **Authority.** The initiator is checked (``authority.problem``): the operator, or the
   session's supervisor under a recorded, expiring user authorization. ``window.json`` is
   written before Flash starts, so the authorization's window count holds across crashes.
2. **Memory first.** The registry is synced from every root (incremental snapshots,
   capabilities, package/milestone/initiative states) and messages are ingested and settled,
   so Flash starts from what the platform knows now, not from what it last said.
3. **The session.** Flash starts under its unchanged guards (residency lock, memory floor,
   swap, wall cap; the 27B pool must be stopped first: the caller's job). The system prompt is
   the master prompt assembled for this context (``directive.assemble``, recorded in
   ``prompt.json``) with deployment facts the platform verifies at the start; the task is a
   briefing of changes, plans, inbox and architecture; the tools are the strategic desk.
4. **After.** Flash stops; the registry and plans are synced again; ``window.json`` records the
   outcome, the packages delegated, the messages resolved, the decisions, the session's token
   and time accounting, and the prompt record.

A window that fails before or during the session records why; nothing it delegated is lost
(packages are written as they are accepted) and nothing is half-applied (each tool's effect
is one transaction).
"""

import json
import os
import sqlite3
import time
from pathlib import Path

from ..durable import atomic_json
from ..engineering.toolloop import Limits, PoolClient, ToolLoop
from . import authority, directive, messages, registry
from .desk import MAX_PACKAGES, StrategicDesk
from .store import ROOT, StrategyStore

RUNS = ROOT / "runs"

WINDOWS = authority.WINDOWS
FLASH_CONTEXT = 16384  # ADR-010 qualified context

# 16K context: about 3K of system prompt (core mode), 2-3K of tool schemas, the briefing, and
# the recent tool results; 4K answer. The wall time stays under the guard's one-hour cap.
WINDOW_LIMITS = Limits(max_steps=28, max_seconds=2700.0, max_tokens=4096, call_timeout=1200.0,
                       context_tokens=11500, keep_recent=3, observation_chars=3200,
                       max_silent=2, final_tool="finish", elide_arguments=True,
                       commit_tools=("delegate", "define_initiative", "resolve_message"),
                       commit_at=0.6, commit_offer=("find_existing", "plans", "try_code",
                                                    "record_decision", "allow_alternative",
                                                    "read_directive"))  # fmt: skip


def best_context() -> int:
    """The largest context Flash is qualified for (strategic_runtime.qualified_args)."""
    from ..strategic_runtime import qualified_args

    try:
        qualified_args(32768)
        return 32768
    except ValueError:
        return FLASH_CONTEXT


# D196 (2026-11-20): a study window's work is its explanations. With the strategic commit tools
# (delegate, define_initiative, resolve_message) the commit phase stayed open after six
# explanations, told Flash it had "not committed", and from call 22 removed ``explain`` itself;
# Flash then called resolve_message on an empty inbox and define_initiative without its Section IV
# checks (live, window 20261119T222909-ope), and the page it had read went unexplained.
RESEARCH_COMMIT = {"commit_tools": ("explain",),
                   "commit_offer": ("read_page", "study", "record_decision", "read_directive")}


# D243 (live 11-22, job 37, window 20261122T060120-ope): a verification window had the strategic
# commit tools, so from call 22 only delegate/resolve_message/... ran; answer_question (Flash meant
# to record answers at the end) and read_source were refused; 0 of 11 answers were recorded and
# Flash put them in its summary. Its work is answers, and answering needs reading; 28 calls do not
# cover 11 questions (about three reads and an answer each).
VERIFY_COMMIT = {"commit_tools": ("answer_question",),
                 "commit_offer": ("read_source", "search_code", "module_detail", "repo_source",
                                  "search_library", "read_passage", "read_directive"),
                 "max_steps": 120}  # D257 (job 46: 60 calls answered 5 of 11, all correct)


def limits_for(context: int, kind: str = "strategic") -> Limits:
    """The window's loop limits for the served context: at 32K the whole master prompt (about
    6K tokens) and the tool schemas still leave about 18K for the work."""
    from dataclasses import replace

    limits = WINDOW_LIMITS
    if context >= 32768:
        limits = replace(limits, context_tokens=26000, observation_chars=6000, keep_recent=4,
                         max_tokens=6144)  # fmt: skip
    if kind == "research":
        limits = replace(limits, **RESEARCH_COMMIT)
    if kind == "verify":
        limits = replace(limits, **VERIFY_COMMIT)
    return limits


# D198: the fixed prompt's share of the loop's budget: above WARN it is recorded as tight (the
# 16K fallback measured 72% in the tests' windows; the 32K windows about 47%), above MAX refused
PREFLIGHT_WARN_SHARE, PREFLIGHT_MAX_SHARE = 0.6, 0.8


def preflight(system: str, tools, task: str, limits: Limits, chars_per_token=3.2) -> dict:
    """D198: the fixed part of a window's prompt (master prompt, tool schemas, briefing) against
    the loop's context budget, recorded in window.json. A window whose fixed part leaves under
    20% for the work is refused, with the sizes: the master prompt is never cut to fit."""
    sizes = {"system_chars": len(system), "task_chars": len(task),
             "tools_chars": sum(len(json.dumps(t.schema())) for t in tools)}  # fmt: skip
    tokens = sum(sizes.values()) / chars_per_token
    share = tokens / max(1, limits.context_tokens)
    problem = None
    if share > PREFLIGHT_MAX_SHARE:
        problem = (f"context preflight: the fixed prompt is about {int(tokens)} tokens, "
                   f"{share:.0%} of the {limits.context_tokens}-token budget (sizes {sizes}); "
                   "shorten the briefing or raise the context, never the master prompt")
    return {**sizes, "fixed_tokens_est": int(tokens), "budget_tokens": limits.context_tokens,
            "share": round(share, 3), "tight": share > PREFLIGHT_WARN_SHARE, "problem": problem}


def deployment_facts(roots, context, initiator, kind) -> str:
    """What is true of this deployment now, read from the platform (not from memory)."""
    from .. import models
    from ..engineering.driver import config, engineering_topology

    limits = limits_for(context, kind)  # D257: the limits of this window's kind
    lines = [f"- You: {models.ROLES['strategic'].model} on llama.cpp, context {context} tokens, "
             f"this window {kind}, {initiator}-initiated, at most {limits.max_steps} tool "
             f"calls and {int(limits.max_seconds // 60)} minutes; the 27B pool is "
             "stopped while you run (memory: you and the pool cannot be resident together)."]
    try:
        for spec in engineering_topology():
            role = ("the two 27B managers: two concurrent fresh-context sessions of one server "
                    "(planning, plan review, goal review, evaluation authoring, code review, "
                    "adjudication, harder implementation)") if spec["model"] == models.PRIMARY \
                else "Ornith coding workers (bounded implementation of planned items)"
            lines.append(f"- {spec['model']}: {spec['parallel']} slots x {spec['ctx_per_slot']} "
                         f"tokens: {role}.")
    except Exception:  # noqa: BLE001 - the facts are informative; the window still runs
        pass
    lines.append("- Work packages you delegate become goals. The platform's pipeline then runs "
                 "them, and you never see their acceptance tests (part of them stays hidden "
                 "from every model): fresh-context review of the specification (a rejected one "
                 "is revised up to 2 times), an isolated author writes visible and hidden "
                 "tests, deterministic validation, reserve, admission into the root's queue, "
                 "planning into 1-3 items by a 27B planner checked by a 27B plan reviewer, "
                 "implementation (Ornith or 27B), test gate with fault probes, fresh-context "
                 "code review, integration, then verification against all acceptance tests. "
                 "Measured 2026-11-18: a small goal took 1.5-4 hours from proposal to "
                 "verification; planning is the 27B's largest cost.")
    for root in roots:
        cfg = config(Path(root))
        lines.append(f"- root {Path(root).name}: target {Path(cfg.get('source', '?')).name}"
                     + (" (research root: cite the library)" if cfg.get("research") else ""))
    try:
        lib = sqlite3.connect(f"file:{RUNS / 'library' / 'library.db'}?mode=ro",
                              uri=True)  # fmt: skip
        from .desk import CODE_CORPUS

        corpus = f"%{CODE_CORPUS}%"
        n = lib.execute("SELECT COUNT(*) FROM documents WHERE duplicate_of IS NULL AND "
                        "status='extracted' AND path NOT LIKE ?", (corpus,)).fetchone()[0]
        code = lib.execute("SELECT COUNT(*) FROM documents WHERE duplicate_of IS NULL AND path "
                           "LIKE ?", (corpus,)).fetchone()[0]
        lib.close()
        math = sqlite3.connect(f"file:{RUNS / 'library' / 'math.db'}?mode=ro",
                               uri=True)  # fmt: skip
        eq = dict(math.execute("SELECT status, COUNT(*) FROM equations GROUP BY status"))
        math.close()
        lines.append(f"- Library: {n} papers/books/references with extracted text, plus {code} "
                     "files of the library's code corpus. Structured "
                     f"equations: {sum(eq.values())} ({eq.get('agreed', 0)} agreed by readers "
                     "of two model families; the others are uncertain transcriptions) "
                     "on a few pages only; elsewhere formulas exist as PDF text, which can "
                     "garble notation.")
    except sqlite3.Error:
        pass
    return "\n".join(lines)


BRIEFING = """STRATEGIC WINDOW {window} ({initiator}-initiated). Trigger: {trigger}

CHANGES SINCE THE LAST SYNC:
{changes}

YOUR PLANS:
{plans}

INBOX: {inbox}

STUDY (equations read from page images, explained by you; see study, read_page, explain):
{study}

ARCHITECTURE (call architecture or module_detail for detail):
{architecture}

WHAT THIS WINDOW IS FOR (in this order; you have {steps} tool calls):
1. Every open message addressed to you gets an outcome (inbox, read_message, resolve_message).
2. If a milestone is READY, delegate its next work packages (at most {max_packages} in this
   window), after checking what exists (find_existing, architecture, repo_api/repo_source).
3. If no initiative is active, or the active ones are done or blocked for good: establish what
   exists, research what the system should build next (library tools), define an initiative with
   its construction plan and milestones (define_initiative), then delegate the first milestone.
4. Record decisions with their evidence; finish with a summary and the next dependency-aware step.
Direct engineering help (Section XIX.4): for a package that is mathematically demanding, or for
work that failed before, write a reference implementation with tests and run it with try_code;
attach it to the package (reference_try) or to a resolution. It is context for the implementers:
their change still passes review, tests and hidden-test verification. Routine work: delegate.

A work package is a goal for one root: key (lowercase-with-dashes), title, description
("Feature request: ...\\n\\nRequirements:\\n1. ...", 3-7 numbered, self-contained requirements of
observable public behaviour, every formula and convention stated, at least one worked numeric
example where a number is computed), rationale (how it advances the milestone), max_items (1-3;
small: at most about 150 changed lines; use 1 when the package changes one function or one file:
a validated one-item package may skip the 27B planner, which took 39 minutes a goal on average,
D191; use 2-3 only for separable parts), reuse, duplication, sources (quotes of passages you read;
required on research roots), after (keys it waits for), supersedes (the rejected packages of the
milestone it replaces: a milestone is done when its packages are verified or superseded).
These conventions are appended to every package; a requirement may override one only by saying
so:
{conventions}"""


STUDY_BRIEFING = """STUDY WINDOW {window} ({initiator}-initiated). Trigger: {trigger}

Pages read from their images by readers of different model families, waiting for your explanation:
{study}

Work ONE PAGE AT A TIME: read_page one page, explain its equations, and only then read the next
page. Older tool results are elided from your context after a few calls: a page read earlier is no
longer visible, so explain while it is. read_page shows the transcription and every equation with
its id and status. Only AGREED equations (the same reading from two model families) are references.
Explain those; explain an UNCERTAIN one only if the page's argument needs it (it is recorded as
provisional); a DISPUTED one (the readers differ) cannot be explained. For each:
1. Find what every symbol means where the paper defines it: read_passage the page's passages and the
   ones before it (definitions are often earlier), and other pages of the same paper (study them if
   they are not read yet).
2. explain it: meaning (what it computes or states), symbols (every symbol, exactly as the paper
   defines it), assumptions (what must hold for it), idea (the reasoning that produced it and its
   place in the paper's argument), limitations (where it fails or only approximates; all eight
   are required: where the paper states none, say so), relations (to the equations around it),
   applicability (where it could serve this platform's work, or why not), verification (how a use
   of it would be checked: a numerical reference, a limit case, a simulation); sources: quotes of
   the passages you read that establish these (every quote is checked against its passage).
Accuracy over coverage: an explanation must not state what the paper does not say. Where the paper
leaves something undefined, say so. You have {steps} tool calls; finish with what you explained and
what remains."""


VERIFY_BRIEFING = """VERIFICATION WINDOW {window} (initiator: {initiator}).

The operator's verification of your access to the platform's sources (the user's directive of
2026-11-20, section 23.3). Answer each question below from what you read with your tools
(read_source, search_code, module_detail, repo_source, search_library, read_passage), never
from memory. Work one question at a time: read its sources, then at once call answer_question
with the id, a precise answer, and the exact citations (root, path:line or path:start-end; for
the library, doc_id and page), before you read for the next one. Older tool results leave your
context as you read, so an answer kept for the end loses its evidence. Only answer_question
records an answer: answers written in the finish summary are not recorded. If a question cannot
be answered from the sources, record that with answer_question. Then finish.

QUESTIONS:
{questions}"""


def verify_questions(trigger: str) -> str:
    """D218: the public part of a sealed question set named by the trigger (``verify:PATH``)."""
    path = Path(trigger.split(":", 1)[1]) if trigger.startswith("verify:") else None
    if path is None or not path.exists():
        raise ValueError("a verification window needs trigger verify:<questions.json>")
    items = json.loads(path.read_text())
    return "\n".join(f"- {q['id']} (root {q['root']}): {q['question']}" for q in items)


def briefing(desk: StrategicDesk, trigger: str, changes: dict, roots, kind="strategic") -> str:
    if kind == "verify":
        return VERIFY_BRIEFING.format(window=desk.window, initiator=desk.initiator,
                                      questions=verify_questions(trigger))  # fmt: skip
    if kind == "research":
        return STUDY_BRIEFING.format(window=desk.window, initiator=desk.initiator,
                                     trigger=trigger, study=desk.study_text(4000),
                                     steps=limits_for(0, "research").max_steps)  # D257
    from ..engineering.goalgen import CONVENTIONS

    inbox = desk.store.inbox("flash")
    arch = []
    for root in roots:
        name = Path(root).name
        caps = desk.store.capabilities(name)
        states = {}
        for c in caps:
            states[c["status"]] = states.get(c["status"], 0) + 1
        arch.append(f"- {name}: {len(desk.store.components(name))} modules, "
                    f"{len(desk.store.symbols(name))} public symbols; goals "
                    + ", ".join(f"{k} {v}" for k, v in sorted(states.items())))
    return BRIEFING.format(
        window=desk.window, initiator=desk.initiator, trigger=trigger,
        changes=_changes_text(changes), plans=desk.plans_text(3500),
        inbox=(f"{len(inbox)} open: " + "; ".join(f"#{m['id']} [{m['kind']}] {m['subject'][:90]}"
                                                 for m in inbox[:8])) if inbox else "empty",
        architecture="\n".join(arch), steps=WINDOW_LIMITS.max_steps, max_packages=MAX_PACKAGES,
        study=desk.study_text(),
        conventions="\n".join("  " + x for x in CONVENTIONS.splitlines()[1:]))  # fmt: skip


def _changes_text(changes: dict) -> str:
    lines = []
    for s in changes.get("snapshots", []):
        lines.append(f"- {s['root']}: main is now {str(s.get('commit', '?'))[:10]}"
                     + (f" (modules added {s['added']})" if s.get("added") else "")
                     + (f" ERROR {s['error']}" if s.get("error") else ""))
    for root, keys in (changes.get("capabilities") or {}).items():
        lines.append(f"- {root}: goals changed state: {', '.join(keys[:12])}")
    for p in changes.get("packages", []):
        lines.append(f"- package {p['id']}: {p['before']} -> {p['after']}")
    for k in ("milestones_done", "milestones_blocked", "initiatives_done"):
        if changes.get(k):
            lines.append(f"- {k.replace('_', ' ')}: {', '.join(changes[k])}")
    for mid in changes.get("messages", []):
        lines.append(f"- new message #{mid}")
    return "\n".join(lines) or "- nothing"


def run_window(main: Path, roots, initiator: str, trigger: str, *, kind="strategic",
               client=None, research=None, context=None, store=None,
               windows: Path | None = None, limits: Limits | None = None) -> dict:  # fmt: skip
    """One strategic window. ``client`` (tests) replaces the guarded Flash session and
    ``research`` the library desk; otherwise Flash and the embedder are started here."""
    main, roots = Path(main), [Path(r) for r in roots]
    context = int(context or (best_context() if client is None else FLASH_CONTEXT))
    limits = limits or limits_for(context, kind)
    problem = authority.problem(initiator)
    if problem:
        raise PermissionError(problem)
    wid = f"{time.strftime('%Y%m%dT%H%M%S')}-{initiator[:3]}"
    folder = Path(windows or authority.WINDOWS) / wid
    folder.mkdir(parents=True, exist_ok=True)
    record = {"window": wid, "initiator": initiator, "trigger": trigger, "kind": kind,
              "started": time.time(), "roots": [r.name for r in roots], "pid": os.getpid(),
              "context": context, "state": "starting"}  # fmt: skip
    atomic_json(folder / "window.json", record)
    own_store = store is None
    store = store or StrategyStore()
    runtime = embedder = None
    try:
        changes = registry.sync(store, main, roots)
        changes["messages"] = messages.ingest(store, roots)
        messages.settle(store, roots)
        record["changes"] = changes
        if client is None:
            from ..engineering.goalgen import flash_chat
            from ..strategic_runtime import PORT

            chat = flash_chat(initiator, context)
            runtime = chat.runtime
            record["switch_in_seconds"] = getattr(runtime, "switch_in_seconds", None)
            client = PoolClient(f"http://127.0.0.1:{PORT}", runtime.key, temperature=0.3,
                                reasoning_budget=1536, ctx_per_slot=context)  # fmt: skip
        if research is None:
            research, embedder = _research_desk(wid)
        desk = StrategicDesk(store, main, roots, research, folder, initiator, wid)
        desk.kind = kind  # D218: a verification window offers answer_question
        if kind == "verify":  # D245: finish waits (once) for every question's answer
            desk.expected_answers = len(json.loads(Path(trigger.split(":", 1)[1]).read_text()))
        assembly = directive.assemble(kind, context, deployment_facts(roots, context, initiator,
                                                                      kind))  # fmt: skip
        directive.save(folder, assembly)
        tools = desk.tools() + [directive.directive_tool(assembly, folder)]
        task = briefing(desk, trigger, changes, roots, kind)
        (folder / "briefing.md").write_text(task)
        record["preflight"] = preflight(assembly.text, tools, task, limits)
        if record["preflight"]["problem"]:
            raise RuntimeError(record["preflight"]["problem"])
        record["state"] = "running"
        atomic_json(folder / "window.json", record)
        loop = ToolLoop(client, tools, assembly.text, task, folder / "session", limits)
        loop.commit_hint = desk.commit_hint  # D250
        outcome = loop.run()
        record.update(state="finished", outcome=outcome.as_record(),
                      result=outcome.result or {}, packages=desk.packages,
                      resolved=desk.resolved, tries=list(desk.tries),
                      decisions=desk.decisions, checks=len(desk.checks),
                      answers=getattr(desk, "answers", None),
                      goalgen_run=str(desk.run.relative_to(main / "runs" / "goalgen"))
                      if desk.run else None, prompt=assembly.record())  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - the record says why; the caller decides
        record.update(state="failed", error=f"{type(exc).__name__}: {exc}"[:600])
        raise
    finally:
        if embedder is not None:
            try:
                embedder.stop()
            except Exception:  # noqa: BLE001
                pass
        if runtime is not None:
            record["flash_final"] = runtime.stop()
        try:
            record["after"] = registry.sync_plans(store, main, roots)
        except Exception as exc:  # noqa: BLE001
            record["after"] = {"error": str(exc)[:300]}
        record["ended"] = time.time()
        atomic_json(folder / "window.json", record)
        if own_store:
            store.close()
    return record


def _research_desk(session):
    """The library desk with the embedder when it starts (hybrid search), lexical otherwise."""
    from ..engineering.proposer import ResearchDesk
    from ..library_catalog import Library
    from ..math_store import MathStore
    from ..semantic import LIBRARY_DB, EmbeddingServer, SemanticIndex

    embedder = None
    try:
        embedder = EmbeddingServer(parallel=2, ctx=2048).start()
    except Exception:  # noqa: BLE001 - lexical search still works
        embedder = None
    desk = ResearchDesk(SemanticIndex(), embedder, MathStore(), Library(LIBRARY_DB),
                        session=f"strategic-{session}")  # fmt: skip
    return desk, embedder


def last_window(windows: Path | None = None) -> dict | None:
    found = []
    for f in Path(windows or authority.WINDOWS).glob("*/window.json"):
        try:
            found.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return max(found, key=lambda w: w.get("started", 0)) if found else None
