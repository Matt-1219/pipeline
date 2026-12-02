"""Hierarchical, budgeted, auditable task-context packages (ADR-025).

No agent receives a repository dump. Each role has a byte budget:
- An Ornith **worker** receives exactly the package its manager's assignment defines:
  - the bounded specification, its permitted paths and their current source;
  - the acceptance checks;
  - every repository module that the owned files, the checks, the dependency tasks and
    the manager's selection import, plus their transitive closure;
  - the interfaces of modules that import the owned files;
  - manager-supplied examples and escalation conditions;
  - a bounded slice of revision feedback.
  It has no repository tools. It may only ask its manager for more context
  (``ContextRequested``).
- A 27B **manager** receives a curated package of the same kind, plus a bounded repository
  outline, its curated versioned memory, and read-only retrieval tools
  (``read_file``/``search_repo``/``list_paths``) with a retrieval budget.
- A fresh-context **reviewer** receives the specification, checks, candidate, the base
  source of the changed files and of the candidate's imports, and importer interfaces. It
  gets no feedback history, no implementer summary and no memory (goldfish isolation).

When a package exceeds its budget it degrades explicitly and in a fixed order, and every
degradation is recorded. Importer interfaces are dropped first. Transitive sources then
become interfaces. Then old feedback is dropped, then transitive interfaces. As a last
resort, direct sources become interfaces, flagged ``semantics_degraded``. A file is never
cut mid-text. If the required core does not fit (specification, checks, owned source,
direct interfaces, examples), ``ContextTooLarge`` is raised. A worker task then
escalates to its 27B manager, and a manager task is blocked with that reason. The worker's
context is never silently enlarged.
"""

import hashlib
import json
import math
import re
import uuid
from dataclasses import asdict, dataclass

from .contracts import MODEL_FIELDS, Context

# Conservative bytes per token for code and JSON-escaped source; calibrated against the
# pool tokenizer in ADR-025, so estimates are upper bounds.
BYTES_PER_TOKEN = 3.0
PROMPT_CAP = 24_000  # adapter hard limit on a whole prompt (unchanged; not raised)
TEXT_SUFFIXES = (".py", ".md", ".toml", ".json", ".txt", ".cfg", ".ini", ".yaml", ".yml")
# Acceptance checks may end with a platform holdout (ADR-030: reference implementations,
# seeded differential tests, properties). It executes in the sandbox but is never rendered
# into an implementer's or reviewer's prompt, so it cannot be copied or argued with.
HIDDEN_MARKER = "# ==== PLATFORM HOLDOUT: hidden from implementers and reviewers ===="


def visible_checks(checks):
    """The part of acceptance checks that may be shown to a model."""
    head, sep, _ = (checks or "").partition(HIDDEN_MARKER)
    return head.rstrip() + "\n" if sep else checks


def splice_visible(checks, visible):
    """``checks`` with its visible part replaced by ``visible`` (D94: an amended planned
    test); the hidden part, marker included, is kept byte for byte."""
    head, sep, tail = (checks or "").partition(HIDDEN_MARKER)
    if not sep:
        return visible
    return visible.rstrip() + "\n\n\n" + sep + tail


@dataclass(frozen=True)
class Budget:
    package_bytes: int  # rendered model-facing package (prompt minus instructions)
    feedback_items: int
    feedback_item_bytes: int
    memory_bytes: int
    outline_bytes: int
    retrieval_bytes: int  # cumulative read-only tool output; 0 means no repository tools
    full_depth: int  # transitive depth that keeps full source before interfaces
    relevant_bytes: int  # interfaces of lexically relevant existing modules (reuse, no dups)
    # D50: module names of the owned directories. Workers have no repository tools; on the
    # recorded runs they asked for whole directories ('numkit', 'tests') or guessed module
    # names that did not exist, and each such request escalated the task to the 27B.
    listing_bytes: int = 0


BUDGETS = {
    "worker": Budget(18_000, 3, 1_200, 0, 0, 0, 2, 1_500, listing_bytes=1_500),
    # D56: the same listing for 27B implementers. On the 23 recorded cycles 30 of 326 27B
    # retrieval turns only listed paths (22 sessions began that way), at a median 210 s per turn.
    "manager": Budget(20_000, 5, 2_500, 2_000, 1_500, 16_000, 1, 3_000, listing_bytes=1_500),
    "reviewer": Budget(20_000, 0, 0, 0, 1_000, 16_000, 1, 1_000),
}
ACCESS = {"worker": "package", "manager": "manager", "reviewer": "reviewer"}
NO_FEEDBACK_ROLES = ("reviewer",)


class ContextTooLarge(ValueError):
    def __init__(self, role, required, budget, detail):
        super().__init__(
            f"Context package exceeds the {role} budget: required core {required} > {budget} "
            f"bytes ({detail}); split the task or escalate"
        )
        self.role, self.required, self.budget = role, required, budget


def estimate_tokens(n_bytes: int) -> int:
    return math.ceil(n_bytes / BYTES_PER_TOKEN)


def in_scope(path, scopes):
    return any(path == s or path.startswith(s.rstrip("/") + "/") for s in scopes)


def _cost(path, text):
    return len(json.dumps(text)) + len(path) + 6


def render_model_context(context: Context) -> str:
    """The exact model-facing text of a context (``execution`` is never included)."""
    return json.dumps({k: getattr(context, k) for k in MODEL_FIELDS}, default=list)


def _feedback(items, budget, role):
    if role in NO_FEEDBACK_ROLES or not items:
        return [], {"included": 0, "omitted": len(items), "truncated": 0}
    chosen, truncated = [], 0
    for item in reversed(items):
        if len(chosen) >= budget.feedback_items:
            break
        text = str(item)
        raw = text.encode()
        if len(raw) > budget.feedback_item_bytes:
            # Head and tail: a check failure states what failed first and the traceback
            # last; a head-only cut (until 2026-11-09) dropped every traceback.
            half = budget.feedback_item_bytes // 2
            head = raw[:half].decode(errors="ignore")
            tail = raw[len(raw) - half:].decode(errors="ignore")
            dropped = len(raw) - len(head.encode()) - len(tail.encode())
            text = f"{head} ...[truncated {dropped} bytes; full text in task history]... {tail}"
            truncated += 1
        chosen.append(text)
    chosen.reverse()
    omitted = len(items) - len(chosen)
    if omitted:
        chosen.insert(0, f"[{omitted} earlier feedback items omitted; see task history]")
    return chosen, {"included": len(chosen) - (1 if omitted else 0), "omitted": omitted,
                    "truncated": truncated}  # fmt: skip


def _compact_memory(memory, limit):
    """Drop the oldest list entries until it fits; never a partial JSON value."""
    if not memory:
        return None, []
    mem = json.loads(json.dumps(memory))
    dropped = 0
    while len(json.dumps(mem)) > limit:
        lists = [v for v in mem.get("content", {}).values() if isinstance(v, list) and v]
        if not lists:
            return None, ["memory_dropped"]
        max(lists, key=lambda v: len(json.dumps(v))).pop(0)
        dropped += 1
    return mem, ([f"memory_trimmed:{dropped}"] if dropped else [])


_DOTTED = re.compile(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)")
_PATH = re.compile(r"(?<![\w./])((?:[A-Za-z_]\w*/)+[A-Za-z_]\w*\.py)\b")
_FORBIDS = re.compile(r"\b(?:not|never|without)\s+(?:import|use|call|copy|re-?export)|"
                      r"\bindependent(?:ly)?\b", re.I)  # fmt: skip
MAX_OBJECTIVE_REFERENCES = 6


def objective_references(snap, objective, owned=()):
    """Existing non-test modules the objective names, as `pkg.mod[.symbol]` or `pkg/mod.py`,
    in order of first mention (at most MAX_OBJECTIVE_REFERENCES). A sentence that forbids
    importing or asks for an independent implementation contributes nothing: a cross-check
    twin must not receive the module it re-implements."""
    out = []
    for sentence in re.split(r"(?<=[.;:])\s+|\n", objective or ""):
        if _FORBIDS.search(sentence):
            continue
        found = [m[1] for m in _PATH.finditer(sentence)]
        for m in _DOTTED.finditer(sentence):
            parts = m[1].split(".")
            for k in range(len(parts), 1, -1):  # longest existing module prefix
                path = "/".join(parts[:k]) + ".py"
                if snap.exists(path):
                    found.append(path)
                    break
        for p in found:
            if (p not in out and p not in owned and not p.startswith("tests/")
                    and snap.exists(p)):  # fmt: skip
                out.append(p)
    return out[:MAX_OBJECTIVE_REFERENCES]


def build_package(
    snap, *, role, task_id, objective, paths, checks="", feedback=(), selection=None,
    grants=(), dependency_paths=(), candidate=None, memory=None, capabilities=None,
    kind="implement",
):  # fmt: skip
    """Return (Context, manifest, rendered). ``snap`` is a repomap.MapSnapshot at the base."""
    budget = BUDGETS[role]
    checks = visible_checks(checks)  # the holdout runs in the sandbox only
    selection = selection or {}
    paths = tuple(paths)
    owned = sorted(p for p in snap.entries if in_scope(p, paths) and p.endswith(TEXT_SUFFIXES))
    owned_text = snap.read(owned)
    reasons, depth, missing = {}, {}, []

    def add(path, reason, d):
        if path in owned_text or not snap.exists(path):
            return
        if path not in depth or d < depth[path]:
            depth[path], reasons[path] = d, reason

    for p in dependency_paths:
        add(p, "dependency_task", 1)
    for p in selection.get("files", ()):
        if snap.exists(p):
            add(p, "manager_selected", 1)
        else:
            missing.append({"path": p, "reason": "selected_not_on_base"})
    for p in grants:
        if snap.exists(p):
            add(p, "granted", 1)
        else:
            missing.append({"path": p, "reason": "granted_not_on_base"})
    if checks:
        for p in snap.source_deps("checks/test_acceptance.py", checks):
            add(p, "check_import", 1)
    for path, source in candidate.files.items() if candidate else ():
        if path.endswith(".py"):
            for p in snap.source_deps(path, source):
                add(p, "candidate_import", 1)
    for p in owned:
        for d in snap.deps(p):
            add(d, "import", 1)
    for p, d in snap.closure(set(depth) | set(owned)).items():
        add(p, "transitive", d + 1 if p not in depth else d)
    # D47: modules the objective tells the agent to use. A new module has no imports and the
    # checks import only the target, so these were never packaged: on the Nov 4-7 run 51 of
    # 175 27B read_file calls (36 of 81 sessions) fetched a module the objective names, each
    # costing a whole 4-10 minute turn. Depth 2 with full source: under budget pressure they
    # are the first to degrade to interfaces and then to be omitted, before any dependency.
    referenced = set()
    for p in objective_references(snap, objective, set(owned_text)):
        if p not in depth:
            add(p, "objective_reference", 2)
            referenced.add(p)
    importers = set()
    for p in owned:
        importers |= snap.importers(p)
    importers -= set(owned_text) | set(depth)
    # Existing functionality the task text points at (duplicate avoidance), interfaces only.
    relevant, used = [], 0
    for p, _score in snap.search(objective, k=8, exclude=set(owned_text) | set(depth) | importers):
        cost = sum(len(x) + 4 for x in snap.interface(p))
        if cost and used + cost <= budget.relevant_bytes:
            relevant.append(p)
            used += cost

    modes = {p: ("full" if depth[p] <= max(1, budget.full_depth) or p in referenced
                 else "interface") for p in depth}  # fmt: skip
    texts = snap.read(sorted(depth))
    interfaces = {p: snap.interface(p) for p in set(depth) | importers | set(relevant)}
    symbols, examples = {}, list(selection.get("examples", ()))
    for ref in selection.get("interfaces", ()):
        path, _, name = str(ref).partition(":")
        if modes.get(path) == "full" or path in owned_text:
            continue
        source = snap.symbol_source(path, name) if snap.exists(path) else None
        if source is None:
            missing.append({"path": ref, "reason": "selected_symbol_not_found"})
        else:
            symbols[ref] = source
    fb, fb_stats = _feedback(list(feedback), budget, role)
    mem, notes = (_compact_memory(memory, budget.memory_bytes) if budget.memory_bytes
                  else (None, []))  # fmt: skip
    outline = snap.outline(budget.outline_bytes) if budget.outline_bytes else ""
    listing = []
    if budget.listing_bytes:
        from pathlib import PurePosixPath

        # the owned files' own directories, never the repository root (ADR-025: no
        # repository dump; a root listing would name every top-level module)
        dirs = {str(PurePosixPath(p).parent) if PurePosixPath(p).suffix else p for p in paths}
        dirs = {d for d in dirs if d.strip("/") not in ("", ".")}
        listing = snap.module_listing(dirs, budget.listing_bytes,
                                      [p for p, _ in snap.search(objective, k=12)])  # fmt: skip
    included = set(owned_text) | set(depth)
    caps = {}
    for name, cap_paths in (capabilities or {}).items():
        listed = json.loads(cap_paths) if isinstance(cap_paths, str) else list(cap_paths)
        if any(x in included or in_scope(x, paths) for x in listed):
            caps[name] = cap_paths
    escalation = selection.get("escalation", "")
    degradations, omitted = list(notes), list(missing)
    state = {"importers": bool(importers), "outline": outline, "memory": mem,
             "relevant": bool(relevant), "listing": listing}  # fmt: skip
    if snap.repo is None:  # in-memory snapshot (referees): execute the composed files
        execution = {"overlay": dict(snap.read(list(snap.entries))),
                     "duplicate_index": snap.duplicate_index()}  # fmt: skip
    else:
        execution = {"repo": str(snap.repo), "commit": snap.commit,
                     "duplicate_index": snap.duplicate_index()}  # fmt: skip

    def briefing():
        b = {}
        if examples:
            b["examples"] = examples
        if escalation:
            b["escalation"] = escalation
        if symbols:
            b["selected_symbols"] = symbols
        if state["outline"]:
            b["repository_outline"] = state["outline"]
        if state["listing"]:
            b["package_listing"] = state["listing"]
        if state["memory"]:
            b["curated_memory"] = state["memory"]
        if ACCESS[role] == "package":
            b["tools"] = ("No repository access. If a needed definition is missing, call "
                          "request_context(paths, reason); your manager decides.")  # fmt: skip
        else:
            b["tools"] = ("read_file(path, start_line, end_line), search_repo(text), "
                          "list_paths(prefix): read-only at the base commit, "
                          f"{budget.retrieval_bytes} bytes in total")  # fmt: skip
        b["context_note"] = (
            f"Curated package selected from a {snap.stats['files']}-file repository map; "
            "unrelated files are deliberately excluded."
        )
        return json.dumps(b)

    def assemble():
        files = {p: owned_text[p] for p in owned}
        files.update({p: texts[p] for p in sorted(depth) if modes[p] == "full"})
        lines = [x for p in sorted(depth) if modes[p] == "interface" for x in interfaces[p]]
        if state["relevant"]:
            lines += [x for p in relevant for x in interfaces[p]]
        if state["importers"]:
            lines += [f"[imports an owned module] {x}" for p in sorted(importers)
                      for x in interfaces[p]]  # fmt: skip
        return Context(
            task_id, objective, paths, snap.commit, files, caps, tuple(fb), checks,
            tuple(lines), briefing(), ACCESS[role], execution,
        )  # fmt: skip

    extra = sum(_cost(p, t) for p, t in candidate.files.items()) if candidate else 0
    limit = budget.package_bytes - extra

    def size():
        return len(render_model_context(assemble()).encode())

    current = size()
    if current > limit and state["listing"]:  # orientation only: dropped before any source
        state["listing"] = None
        degradations.append("listing_dropped")
        current = size()
    if current > limit and state["relevant"]:
        state["relevant"] = False
        degradations.append("relevant_interfaces_dropped")
        current = size()
    if current > limit and state["importers"]:
        state["importers"] = False
        degradations.append("importer_interfaces_dropped")
        current = size()
    for p in sorted((p for p in depth if depth[p] > 1 and modes[p] == "full"),
                    key=lambda p: (-depth[p], p)):  # fmt: skip
        if current <= limit:
            break
        modes[p] = "interface"
        degradations.append(f"transitive_to_interface:{p}")
        current = size()
    for key in ("outline", "memory"):
        if current > limit and state[key]:
            state[key] = None
            degradations.append(f"{key}_dropped")
            current = size()
    while current > limit and len(fb) > 1:
        fb.pop(0)
        degradations.append("feedback_item_dropped")
        current = size()
    for p in sorted((p for p in depth if depth[p] > 1), key=lambda p: (-depth[p], p)):
        if current <= limit:
            break
        modes[p] = "omitted"
        omitted.append({"path": p, "reason": "transitive_over_budget", "depth": depth[p]})
        current = size()
    for p in sorted((p for p in depth if depth[p] == 1 and modes[p] == "full"),
                    key=lambda p: (-len(texts[p]), p)):  # fmt: skip
        if current <= limit:
            break
        modes[p] = "interface"
        degradations.append(f"semantics_degraded:direct_to_interface:{p}")
        current = size()
    if current > limit:
        direct = len([p for p in depth if depth[p] == 1])
        detail = f"{len(owned)} owned files, {direct} direct dependencies"
        raise ContextTooLarge(role, current + extra, budget.package_bytes, detail)

    context = assemble()
    rendered = render_model_context(context)
    items = [{"path": p, "mode": "full", "reason": "owned", "depth": 0,
              "bytes": len(owned_text[p].encode()), "blob": snap.entries[p][0]}
             for p in owned]  # fmt: skip
    for p in sorted(depth):
        if modes[p] != "omitted":
            n = len(texts[p].encode()) if modes[p] == "full" else len("\n".join(interfaces[p]))
            items.append({"path": p, "mode": modes[p], "reason": reasons[p], "depth": depth[p],
                          "bytes": n, "blob": snap.entries[p][0]})  # fmt: skip
    if state["relevant"]:
        items += [{"path": p, "mode": "interface", "reason": "relevant_existing", "depth": -2,
                   "bytes": len("\n".join(interfaces[p])), "blob": snap.entries[p][0]}
                  for p in relevant]  # fmt: skip
    if state["importers"]:
        items += [{"path": p, "mode": "interface", "reason": "importer", "depth": -1,
                   "bytes": len("\n".join(interfaces[p])), "blob": snap.entries[p][0]}
                  for p in sorted(importers)]  # fmt: skip
    total = len(rendered.encode()) + extra
    manifest = {
        "package_id": uuid.uuid4().hex,
        "task_id": task_id,
        "role": role,
        "kind": kind,
        "base_commit": snap.commit,
        "map": dict(snap.stats),
        "budget": asdict(budget),
        "items": items,
        "selected_symbols": sorted(symbols),
        "examples": len(examples),
        "omitted": omitted,
        "degradations": degradations,
        "feedback": fb_stats,
        "memory_version": (state["memory"] or {}).get("version"),
        "candidate_bytes": extra,
        "bytes": total,
        "estimated_tokens": estimate_tokens(total),
        "sha256": hashlib.sha256(rendered.encode()).hexdigest(),
    }
    return context, manifest, rendered


def pack_files(snap, paths, budget_bytes):
    """Full source of ``paths`` in order while it fits, then interfaces; omissions listed."""
    files, interfaces, omitted, used = {}, [], [], 0
    for p in paths:
        if not snap.exists(p):
            continue
        text = snap.read([p])[p]
        cost = _cost(p, text)
        if used + cost <= budget_bytes:
            files[p], used = text, used + cost
            continue
        lines = snap.interface(p)
        cost = sum(len(x) + 4 for x in lines)
        if used + cost <= budget_bytes:
            interfaces += lines
            used += cost
            omitted.append({"path": p, "reason": "source_over_budget_interface_shown"})
        else:
            omitted.append({"path": p, "reason": "over_budget"})
    return files, interfaces, omitted


def planning_brief(snap, objective, budget_bytes=6_000, k=12):
    """Bounded repository brief for planning prompts: an outline plus the most relevant
    module interfaces, with an explicit count of what is not shown."""
    outline = snap.outline(min(2_000, budget_bytes // 3))
    used, shown = len(outline), []
    for p, _score in snap.search(objective, k=k):
        lines = snap.interface(p) or [f"{p}: (no public interface)"]
        cost = sum(len(x) + 4 for x in lines)
        if used + cost > budget_bytes:
            break
        shown += lines
        used += cost
    modules = {x.split(":")[0] for x in shown}
    return {
        "repository": {k: snap.stats[k] for k in ("files", "python", "lines")},
        "outline": outline,
        "relevant_interfaces": shown,
        "not_shown": f"{snap.stats['python'] - len(modules)} other python modules "
                     "(retrievable through the repository map)",
    }  # fmt: skip


def bounded_listing(paths, focus=(), cap=60):
    """File names for a prompt, nearest to ``focus`` first, with an explicit count of what
    is not listed (never the whole tree of a large repository)."""
    from pathlib import PurePosixPath

    paths = sorted(paths)
    dirs = {str(PurePosixPath(p).parent) for p in focus}
    first = [p for p in paths if p in focus or str(PurePosixPath(p).parent) in dirs]
    shown = (first + [p for p in paths if p not in set(first)])[:cap]
    more = len(paths) - len(shown)
    return shown + ([f"... {more} more files not listed (repository map)"] if more else [])


def provided_paths(context) -> set:
    """Paths a package already shows: full files, interface lines and selected symbols."""
    provided = set(context.files)
    for line in context.interfaces:
        line = line.split("] ", 1)[1] if line.startswith("[") else line
        provided.add(line.split(":", 1)[0])
    try:
        provided |= {k.split(":", 1)[0] for k in json.loads(context.briefing or "{}")
                     .get("selected_symbols", {})}  # fmt: skip
    except ValueError:
        pass
    return provided


def request_path(path):
    """The repository path of one requested item. The package lists interfaces as
    `path:signature`, and workers request in that notation ("numkit/x.py:def f(p)", Nov 4-7
    cycle 1): such a request matched no file and the task escalated to the 27B."""
    path = str(path).strip()
    head, sep, _ = path.partition(":")
    return head.strip() if sep and re.search(r"\.\w+$", head.strip()) else path


def classify_request(context, paths):
    """Split a worker's context request (ctx-compare-1: 7 of the failed hierarchical runs
    asked for files already in the package or for their own target file)."""
    paths = list(dict.fromkeys(request_path(p) for p in paths))
    provided = provided_paths(context)
    own = [p for p in paths if in_scope(p, tuple(context.paths))]
    already = [p for p in paths if p in provided and p not in own]
    rest = [p for p in paths if p not in provided and p not in own]
    # D50: what the package's module listing already answers. A directory is never granted
    # (a grant adds specific files), and a module missing from a complete listing of its
    # directory does not exist on the base: both escalated to the 27B before.
    try:
        rows = json.loads(context.briefing or "{}").get("package_listing") or []
    except ValueError:
        rows = []
    complete = not any(r.startswith("... ") for r in rows)
    listed = {r.split(":", 1)[0] for r in rows if not r.startswith("... ")}
    listed_dirs = {p.rpartition("/")[0] for p in listed}
    # A path without a file suffix is a directory here (the managed repositories hold no
    # suffix-less files): the scheduler can never grant one, so it is answered in-session
    # even when no listing covers it (cycle 13's ['numkit', 'tests']).
    directory = [p for p in rest if not re.search(r"\.\w+$", p)]
    absent = [p for p in rest if p.endswith(".py") and complete and p not in listed
              and p.rpartition("/")[0] in listed_dirs]  # fmt: skip
    missing = [p for p in rest if p not in directory and p not in absent]
    return {"own": own, "already": already, "missing": missing, "listed": directory,
            "absent": absent}


def redundant_request_reply(split):
    parts = []
    if split["already"]:
        parts.append(f"Already in your package (read it above): {split['already']}.")
    if split["own"]:
        parts.append(f"These are the files you must create or change: {split['own']}; "
                     "nobody else will provide them.")  # fmt: skip
    if split.get("listed"):
        parts.append(f"Directories are not granted: {split['listed']}. Request a specific "
                     "file by its exact path only if you need its source; package_listing "
                     "names the modules of your own directories.")  # fmt: skip
    if split.get("absent"):
        parts.append(f"Not on the base commit: {split['absent']}. package_listing names every "
                     "existing module in that directory.")  # fmt: skip
    return " ".join(parts) + (" Nothing is missing. Continue implementing now and do not "
                              "request these again.")  # fmt: skip
