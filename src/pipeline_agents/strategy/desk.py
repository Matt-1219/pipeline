"""The strategic desk (2026-11-19): what Flash Next can see and do in a strategic window.

Every tool reads platform records or changes them through a validated, recorded path; none
writes to a repository, and nothing Flash produces bypasses the goal pipeline or the gates:

- **See.** ``architecture`` and ``module_detail`` (the registry, from each root's main),
  ``find_existing`` (the duplicate search: public symbols, goals of every state, work
  packages), ``plans`` (programs, initiatives, milestones, packages with their pipeline states,
  the ready milestones, recent decisions), ``inbox`` and ``read_message`` (escalations,
  disagreements, failures addressed to Flash), ``experiments`` (the research registry), the
  research library (``search_library``, ``read_passage``, ``search_equations``, D172) and the
  repositories (``repo_api``, ``repo_source``), and ``read_directive`` (the master prompt).
- **Decide.** ``define_initiative`` (a program, an initiative with its construction plan and
  its milestones), ``delegate`` (work packages of a milestone: each becomes a goal proposal of
  one root, screened, citation-checked and duplicate-checked here, then evaluated by the
  unchanged pipeline: fresh-context review, isolated evaluation author with hidden tests,
  validation, reserve, admission, planning by the 27B managers, implementation, review,
  integration, hidden-test verification), ``resolve_message`` (an outcome of the six for each
  message; a resume of a parked objective goes through the bounded operator grants),
  ``record_decision``, ``allow_alternative``.
- **Engineer.** ``try_code`` runs Flash's own reference implementation and tests against a
  root's main in the sandbox (the repository's tests of the touched modules included), so a
  reference attached to a work package or a resolution comes with its executed result. It is
  context for the implementers; their change still passes every gate.

Section IV is enforced, not only stated: ``define_initiative`` and ``delegate`` are refused until
``find_existing`` has been used in the window, and a package that matches an existing or
in-flight capability, or names an existing public symbol without saying it extends it, is
refused unless it is declared an intentional alternative with its reason (recorded).
"""

import hashlib
import json
import re
import time
from pathlib import Path

from ..config import CONFIG as _CONFIG
from ..durable import atomic_json
from ..engineering.toolloop import Tool, ToolResult
from . import messages, registry
from .store import OUTCOMES, StrategyStore, tokens

MAX_PACKAGES = 3  # per window: each costs a review, an author and a plan on the 27B
MAX_MILESTONES = 8
MAX_TRIES = 4
TRY_FILES, TRY_CHARS, TEST_CHARS = 3, 12000, 8000  # each call stays in the context
DUP_SHARE = 0.6
LIVE_STATES = ("verified", "running", "planning", "queued", "waiting", "replanning",
               "admitted", "reserved", "evaluating", "proposed", "done")  # fmt: skip
PROPOSER = {"supervisor": "flash (strategic window, supervisor-initiated)",
            "operator": "flash (strategic window, operator-initiated)"}
# A path fragment marking documents of a code corpus (source and notebooks, not papers) in the
# research library (``research.code_corpus``); empty: no code corpus.
CODE_CORPUS = _CONFIG.get("research", {}).get("code_corpus", "") or "\x00no-code-corpus\x00"
PLAN_KEYS = ("scientific_basis", "architecture", "reuse", "completion_criteria", "recovery")
STRING, INTEGER = {"type": "string"}, {"type": "integer"}


def _decoded(text):
    """Source a model sent JSON-encoded a second time (live 2026-11-19: a test file arrived as
    one quoted string with literal \\n, collected nothing and reported 0 tests)."""
    t = str(text)
    if t.strip().startswith('"') and t.strip().endswith('"'):
        try:
            inner = json.loads(t.strip())
        except ValueError:
            return t
        if isinstance(inner, str):
            return inner
    return t


def _obj(required, **props):
    return {"type": "object", "properties": props, "required": list(required)}


FINISHED_GOAL_STATES = ("failed", "verified", "abandoned", "withdrawn")  # D260
FINISHED_PACKAGE_STATES = ("rejected", "failed", "abandoned", "verified")  # D260


class StrategicDesk:
    def __init__(self, store: StrategyStore, main: Path, roots, research=None, folder=None,
                 initiator="operator", window="w"):  # fmt: skip
        self.store, self.main = store, Path(main)
        self.roots = [Path(r) for r in roots]
        self.names = {r.name: r for r in self.roots}
        self.research = research  # proposer.ResearchDesk or None
        self.folder = Path(folder) if folder else None
        self.initiator, self.window = initiator, window
        self.by = PROPOSER.get(initiator, f"flash ({initiator})")
        self.checks, self.packages, self.tries, self.resolved = [], [], {}, []
        self.decisions, self.run = [], None
        self.summary = None
        if research is not None and hasattr(research, "read"):
            self._record_equation_reads(research)

    def _record_equation_reads(self, research):
        """Section VII: a page with an equation that Flash read is queued for structured
        extraction (only some pages have it; PDF text garbles notation)."""
        original = research.read

        def read(pid):
            result, text = original(pid)
            if result and result.get("has_equation") and CODE_CORPUS not in str(
                    result.get("path", "")):  # code files are not pages to extract
                try:
                    self.store.request_equation(result["doc_id"], result["page"],
                                                result["passage_id"], self.by)  # fmt: skip
                except Exception:  # noqa: BLE001 - a queue entry must not fail a reading
                    pass
            return result, text

        research.read = read

    # ---- seeing

    def plans_text(self, limit=4500) -> str:
        s, lines = self.store, []
        for prog in s.rows("programs"):
            lines.append(f"PROGRAM {prog['id']} [{prog['status']}]: {prog['title']} -- "
                         f"{prog['purpose'][:200]}")
            for ini in s.rows("initiatives", "program_id=?", (prog["id"],)):
                plan = ini["plan"] if isinstance(ini["plan"], dict) else {}
                lines.append(f"  INITIATIVE {ini['id']} [{ini['status']}] roots "
                             f"{','.join(ini['roots'])}: {ini['title']}; completion: "
                             f"{str(plan.get('completion_criteria', ''))[:200]}")
                for m in s.milestones(ini["id"]):
                    after = f" after {','.join(m['depends'])}" if m["depends"] else ""
                    lines.append(f"    M{m['ordinal']} {m['id']} [{m['status']}]{after}: "
                                 f"{m['title']} -- criteria: {m['criteria'][:200]}")
                    for p in s.packages(m["id"]):
                        detail = f" -- {p['detail'][:200]}" if p["detail"] else ""
                        lines.append(f"      - {p['id']} [{p['status']}] {p['title'][:90]}{detail}")
        if not lines:
            lines.append("(no program or initiative is recorded yet)")
        ready = s.ready_milestones()
        lines.append("READY MILESTONES (prerequisites done, nothing in flight): "
                     + (", ".join(m["id"] for m in ready) or "none"))
        recent = s.decisions()[-6:]
        if recent:
            lines.append("RECENT DECISIONS:")
            lines += [f"- [{d['decided_by']}] {d['subject']}: {d['decision'][:160]}"
                      for d in recent]
        text = "\n".join(lines)
        return text if len(text) <= limit else text[:limit] + "\n...[truncated]"

    def _architecture(self, args):
        root = args.get("root")
        roots = [self.names[root]] if root in self.names else self.roots
        text = registry.overview(self.store, roots, limit=6000)
        alts = self.store.alternatives(root if root in self.names else None)
        if alts:
            text += "\n\nINTENTIONAL ALTERNATIVES:\n" + "\n".join(
                f"- {a['root']}: {a['subject']} beside {a['existing']}: {a['reason'][:160]}"
                for a in alts[-10:])
        return ToolResult(text)

    def _module_detail(self, args):
        root, path = args.get("root"), str(args.get("path", "")).strip()
        comps = [c for c in self.store.components(root) if c["path"] == path]
        if not comps:  # a unique suffix match (live 2026-11-19: "range_vol.py", "range_vol")
            want = path if path.endswith(".py") else path + ".py"
            comps = [c for c in self.store.components(root)
                     if c["path"].endswith("/" + want) or c["path"] == want]
            comps = comps if len(comps) == 1 else []
            if comps:
                path = comps[0]["path"]
        if not comps:
            near = [c["path"] for c in self.store.components(root)
                    if path.rsplit("/", 1)[-1].removesuffix(".py") in c["path"]][:8]
            return ToolResult(f"no module {path!r} in {root}; similar: {near}", error=True)
        c = comps[0]
        syms = [s for s in self.store.symbols(root) if s["path"] == path]
        lines = [f"{root}:{path} layer {c['layer']}, {c['lines']} lines, first seen "
                 f"{(c['first_commit'] or '')[:10]}, last {(c['last_commit'] or '')[:10]}",
                 f"summary: {c['summary']}", f"imports: {', '.join(c['depends']) or '-'}",
                 f"imported by: {', '.join(c['dependents']) or '-'}",
                 f"tests mentioning it: {', '.join(c['tests']) or '-'}", "public symbols:"]
        lines += [f"- {s['signature']}: {s['doc']}" for s in syms]
        return ToolResult("\n".join(lines)[:6000])

    def _find_existing(self, args):
        text = str(args.get("description", ""))
        if len(text.strip()) < 8:
            return ToolResult("describe the functionality to look for", error=True)
        hits = self.store.similar(text, args.get("root") or None, k=10,
                                  extra_names=args.get("names") or ())  # fmt: skip
        self.checks.append({"query": text[:300], "hits": [h["where"] for h in hits[:5]]})
        if not hits:
            return ToolResult("nothing similar is recorded (registry, goals, packages)")
        return ToolResult("\n".join(
            f"{h['kind']:10} {h['where']}  score {h['score']}"
            f"{'  EXACT NAME' if h['exact_name'] else ''}  shared: {', '.join(h['shared'])}"
            f"\n           {h['detail']}" for h in hits))

    def _experiments(self, args):
        from ..research_registry import REGISTRY, Registry

        if not REGISTRY.exists():
            return ToolResult("the research registry is empty")
        reg = Registry(REGISTRY)
        q = set(tokens(args.get("query", "")))
        out = []
        for table, label in (("hypotheses", "statement"), ("experiments", "config"),
                             ("methods", "name")):  # fmt: skip
            for row in reg.db.execute(f"SELECT * FROM {table}"):
                row = dict(row)
                text = " ".join(str(v) for v in row.values())
                if q and not (q & set(tokens(text))):
                    continue
                status = row.get("status") or row.get("extraction_status")
                out.append(f"{table[:-1]} {row['id']} [{status}]: "
                           f"{str(row.get(label) or '')[:180]}")
        try:
            from . import experiments as exp

            out += exp.render(exp.ExperimentStore(), args.get("query", ""))
        except Exception:  # noqa: BLE001 - the compositional registry is optional here
            pass
        return ToolResult("\n".join(out[:40]) or "nothing matches")

    # ---- deciding

    def commit_hint(self) -> str:
        """D250 (live 11-22: two windows lost their only delegation at the last call, one to a
        taken key, one to the Section IV check never run): what delegate still needs."""
        if getattr(self, "kind", "strategic") != "strategic":
            return ""
        parts = []
        if not self.checks:
            parts.append("Before delegate or define_initiative: call find_existing for the "
                         "functionality (and architecture for the roots) first, or the call is "
                         "refused (Section IV).")  # fmt: skip
        try:
            unresolved = [m["id"] for m in self.store.inbox("flash", ("open", "answered"))
                          if m["id"] not in self.resolved]  # fmt: skip
        except Exception:  # noqa: BLE001 - a hint never stops the window
            unresolved = []
        if unresolved:
            # D252 (live 11-23: a summary said "RESOLVED BY ACTION" for two messages that were
            # never resolved, so both stayed open)
            parts.append("Messages still open: " + ", ".join(f"#{i}" for i in unresolved)
                         + ". Close each you have acted on with resolve_message (outcome and "
                         "evidence); a summary saying it is resolved records nothing.")
        return " ".join(parts)

    def _need_checks(self):
        if not self.checks:
            return ToolResult("REFUSED: first establish what exists (find_existing for the "
                              "functionality, architecture for the roots): Section IV.",
                              error=True)  # fmt: skip
        return None

    def _define_initiative(self, args):
        refused = self._need_checks()
        if refused:
            return refused
        problems = []
        program = args.get("program") or {}
        pid = args.get("program_id") or program.get("id")
        if not pid:
            problems.append("program_id (existing) or program {id, title, purpose} (new)")
        existing = {p["id"] for p in self.store.rows("programs")}
        if pid and pid not in existing and not (program.get("title") and program.get("purpose")):
            problems.append(f"program {pid} does not exist: give its title and purpose")
        plan = args.get("plan") or {}
        for k in PLAN_KEYS:
            if len(str(plan.get(k, "")).strip()) < 20:
                problems.append(f"plan.{k} (at least a sentence)")
        roots = args.get("roots") or []
        if not roots or any(r not in self.names for r in roots):
            problems.append(f"roots must be among {sorted(self.names)}")
        ms = args.get("milestones") or []
        if not 1 <= len(ms) <= MAX_MILESTONES:
            problems.append(f"1-{MAX_MILESTONES} milestones")
        ids = set()
        for i, m in enumerate(ms, 1):
            if not isinstance(m, dict) or not m.get("id") or len(str(m.get("criteria", ""))) < 15:
                problems.append(f"milestone {i}: id, title and verifiable criteria")
                continue
            for d in m.get("depends") or []:
                if d not in ids:
                    problems.append(f"milestone {m['id']}: depends on {d}, which is not an "
                                    "earlier milestone of this initiative")
            ids.add(m["id"])
        if problems:
            return ToolResult("REFUSED:\n- " + "\n- ".join(problems), error=True)
        try:
            if pid not in existing:
                self.store.add_program(pid, program["title"], program["purpose"], self.by)
            self.store.add_initiative(args["id"], pid, args.get("title", args["id"]),
                                      args.get("purpose", ""), plan, roots, self.by)
            for i, m in enumerate(ms, 1):
                self.store.add_milestone(m["id"], args["id"], i, m.get("title", m["id"]),
                                         m["criteria"], m.get("depends") or [], self.by)
        except (ValueError, KeyError, FileExistsError) as exc:
            return ToolResult(f"REFUSED: {exc}", error=True)
        self.decisions.append(self.store.decide(
            f"initiative:{args['id']}", f"defined with {len(ms)} milestone(s)",
            str(args.get("purpose", "")) or "(no purpose)", self.by,
            {"plan": plan, "window": self.window, "checks": self.checks[-3:]}))  # fmt: skip
        return ToolResult(f"initiative {args['id']} recorded with milestones "
                          f"{', '.join(m['id'] for m in ms)}; delegate the first milestone's "
                          "work packages next")

    def _duplicates(self, p) -> list[str]:
        title_words = set(tokens(p.get("title", "")))
        hits = self.store.similar(p.get("title", "") + " " + p.get("description", "")[:600],
                                  p.get("root"), k=8,
                                  extra_names=self._names_in(p))  # fmt: skip
        found = []
        for h in hits:
            state = h["where"].rsplit("[", 1)[-1].rstrip("]") if "[" in h["where"] else ""
            if h["kind"] in ("capability", "package") and state in LIVE_STATES and title_words:
                share = len(title_words & set(tokens(h["detail"]))) / len(title_words)
                if share >= DUP_SHARE:
                    found.append(f"{h['kind']} {h['where']} ({h['detail'][:90]}) shares "
                                 f"{share:.0%} of the title's words")
            if h["exact_name"]:
                text = (p.get("description", "") + " " + p.get("duplication", "")).lower()
                if "extend" not in text and "existing" not in text:
                    found.append(f"{h['where']} already exists under that name ({h['detail']}):"
                                 " say that the package extends the existing one")
        return found

    @staticmethod
    def _names_in(p):
        text = p.get("title", "") + " " + p.get("description", "")
        return set(re.findall(r"`([A-Za-z_][A-Za-z0-9_.]*)", text)) | set(
            re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\(", p.get("title", "")))

    def _run_folder(self) -> Path:
        if self.run is None:
            from ..engineering import goalgen

            self.run = goalgen.run_dir(self.main, f"{time.strftime('%Y%m%dT%H%M%S')}-strategic-"
                                       f"{self.window}")
        return self.run

    def _free_key(self, p) -> str:
        """The key itself, or, when a package of that root and key exists and is finished
        (abandoned, rejected, failed), the next free ``<key>-vN``. A live package keeps the
        collision (it is refused as before)."""
        key, root = str(p.get("key") or ""), p.get("root")
        if not key or not root:
            return key
        rows = self.store.rows("packages", "id=?", (f"{root}/{key}",))
        if not rows or rows[0]["status"] not in ("abandoned", "rejected", "failed"):
            return key
        base = re.sub(r"-v\d+$", "", key)
        n = 2
        while self.store.rows("packages", "id=?", (f"{root}/{base}-v{n}",)):
            n += 1
        return f"{base}-v{n}"

    def _delegate(self, args):
        from ..engineering import goalgen
        from ..engineering.driver import config

        refused = self._need_checks()
        if refused:
            return refused
        mid = args.get("milestone")
        try:
            m = self.store._one("milestones", mid)
            ini = self.store.initiative(m["initiative_id"])
        except KeyError as exc:
            return ToolResult(f"REFUSED: {exc}", error=True)
        if ini["status"] not in ("active", "blocked") or m["status"] in ("done", "abandoned"):
            return ToolResult(f"REFUSED: milestone {mid} is {m['status']} in a {ini['status']} "
                              "initiative", error=True)  # fmt: skip
        packages = args.get("packages") or []
        room = MAX_PACKAGES - len(self.packages)
        if not packages or len(packages) > room:
            return ToolResult(f"REFUSED: 1-{room} packages are left in this window "
                              f"(at most {MAX_PACKAGES} per window)", error=True)  # fmt: skip
        recorded = goalgen.recorded_goals(self.roots) + self._this_window()
        problems, ready = [], []
        renamed = []
        for i, p in enumerate(packages, 1):
            label = f"package {i} ({p.get('key')})"
            if not isinstance(p, dict):
                problems.append(f"{label}: not an object")
                continue
            free = self._free_key(p)
            if free != p.get("key"):
                # D249 (live 11-22: window 20261122T114205-sup lost its only delegation to
                # "package .../spanning-report exists", an abandoned package, at its last call)
                renamed.append(f"{p.get('key')} -> {free}")
                p = packages[i - 1] = {**p, "key": free}
                label = f"package {i} ({free})"
            if p.get("root") not in ini["roots"]:
                problems.append(f"{label}: root must be one of the initiative's {ini['roots']}")
                continue
            replaced = {str(x).split("/", 1)[-1] for x in p.get("supersedes") or []}
            problems += [f"{label}: {x}" for x in goalgen.screen(
                p, self.roots, [g for g in recorded if g.get("key") not in replaced])]
            if len(str(p.get("reuse", "")).strip()) < 10:
                problems.append(f"{label}: reuse (the existing components it builds on)")
            if len(str(p.get("duplication", "")).strip()) < 20:
                problems.append(f"{label}: duplication (what find_existing showed and why "
                                "this is not a duplicate)")
            dups = self._duplicates(p)
            alt = str(p.get("alternative_reason", "")).strip()
            if dups and len(alt) < 30:
                problems += [f"{label}: possible duplicate: {d}; change the package, or give "
                             "alternative_of and alternative_reason (benchmark, comparison, "
                             "reliability)" for d in dups]
            citations = []
            for s in p.get("sources") or []:
                if self.research is None:
                    break
                try:
                    citations.append({**self.research.resolve(s),
                                      "supports": str(s.get("supports", ""))[:300]})
                except (ValueError, AttributeError) as exc:
                    problems.append(f"{label}: source: {exc}")
            research = bool(config(self.names[p["root"]]).get("research"))
            engineering_only = len(str(p.get("engineering_only_reason", "")).strip()) >= 20
            if research and self.research is not None and not engineering_only:
                papers = [c for c in citations if CODE_CORPUS not in str(c.get("path", ""))]
                if not citations:
                    problems.append(f"{label}: {p['root']} is a research root: cite what you "
                                    "read (sources), or give engineering_only_reason")
                elif not any(c.get("read") for c in papers):
                    # live 2026-11-19 (window 1): all four citations were search excerpts, two
                    # of them from the code corpus (Section VI: an excerpt is not a reading)
                    problems.append(f"{label}: read in full (read_passage) at least one passage "
                                    "of a paper or book that you cite: a search excerpt is not a "
                                    "reading, and the code corpus is not a scientific source")
            for a in p.get("after") or []:
                known = (self.names[p["root"]] / "goals" / f"{a}.json").exists() or any(
                    x["key"] == a and x["root"] == p["root"] for x in self._this_window()
                    + [dict(x, key=x["key"]) for x in self.store.packages(root=p["root"])])
                if not known:
                    problems.append(f"{label}: after {a}: no such goal or package of "
                                    f"{p['root']}")
            ref = p["reference_try"] = self._try_id(p.get("reference_try"))
            if ref and (ref not in self.tries or self.tries[ref]["root"] != p["root"]):
                problems.append(f"{label}: reference_try {ref} is not a try_code run on "
                                f"{p['root']} in this window")
            ready.append((p, citations, dups, alt))
        if problems:
            return ToolResult("REFUSED; fix these and delegate again:\n- " + "\n- ".join(problems),
                              error=True)  # fmt: skip
        folder = self._run_folder()
        path = folder / "proposals.json"
        proposals = json.loads(path.read_text()) if path.exists() else []
        made = []
        for p, citations, dups, alt in ready:
            pid = f"{p['root']}/{p['key']}"
            description = p["description"].rstrip()
            ref = p.get("reference_try")
            if ref:
                t = self.tries[ref]
                description += (
                    "\n\nReference implementation (written by Flash Next and run against main "
                    f"in the sandbox: {t['counts']}; context for the implementer, not a "
                    "requirement; the numbered requirements are binding):\n"
                    + "\n".join(f"# {path}\n{text}" for path, text in t["files"].items()))[:9000]
            proposal = {"key": p["key"], "root": p["root"], "title": p["title"],
                        "description": description, "rationale": p.get("rationale", ""),
                        "max_items": int(p.get("max_items") or 2), "sources": citations,
                        "proposer": self.by, "after": list(p.get("after") or []),
                        "reference": {"window": self.window, "try": ref} if ref else None,
                        "strategy": {"initiative": ini["id"], "milestone": mid, "package": pid,
                                     "window": self.window},
                        "screen": []}  # fmt: skip
            proposals.append(proposal)
            self.store.add_package(mid, p["root"], p["key"], p["title"],
                                   [f"{p['root']}/{a}" for a in p.get("after") or []
                                    if self.store.rows("packages", "id=?",
                                                       (f"{p['root']}/{a}",))],
                                   goalgen_run=str(folder.relative_to(
                                       self.main / "runs" / "goalgen")), by=self.by)
            for old in p.get("supersedes") or []:  # a re-specification replaces a package
                rows = self.store.rows("packages", "id=?", (old,))
                if rows and rows[0]["milestone_id"] == mid and rows[0]["status"] in (
                        "rejected", "failed", "parked"):  # fmt: skip
                    self.store.set_state("packages", old, "abandoned",
                                         f"superseded by {pid}", by=self.by)  # fmt: skip
            if dups and alt:
                self.store.allow_alternative(p["root"], p["key"],
                                             p.get("alternative_of") or "; ".join(dups)[:300],
                                             alt, self.by)  # fmt: skip
            self.decisions.append(self.store.decide(
                f"package:{pid}", "delegated", p.get("rationale") or p["title"], self.by,
                {"reuse": p.get("reuse"), "duplication": p.get("duplication"),
                 "sources": len(citations), "window": self.window}))  # fmt: skip
            self.packages.append(pid)
            made.append(pid)
        atomic_json(path, proposals)
        (folder / "evaluate.pending").write_text(f"flagged by strategic window {self.window}\n")
        note = (f" (keys taken by finished packages, renamed: {'; '.join(renamed)})"
                if renamed else "")
        return ToolResult(f"delegated {', '.join(made)}{note}: the goal pipeline evaluates them "
                          "when the pool is back (review, isolated test author, validation, "
                          "reserve, admission); their states appear in plans")

    def _this_window(self):
        if self.run is None or not (self.run / "proposals.json").exists():
            return []
        return json.loads((self.run / "proposals.json").read_text())

    def _try_code(self, args):
        from ..engineering.driver import service

        root = self.names.get(args.get("root"))
        files = {k: _decoded(v) for k, v in (args.get("files") or {}).items()} if isinstance(
            args.get("files"), dict) else args.get("files")
        tests = _decoded(str(args.get("tests") or ""))
        # live 2026-11-19 (window 5): four tries resending whole files filled the context and
        # ended the window; a try may start from an earlier one and send only what changes
        base = self.tries.get(self._try_id(args.get("base_try")) or "")
        if base is not None and isinstance(files, dict):
            files = {**base["files"], **files}
            tests = tests or base["tests"]
            args = {**args, "root": args.get("root") or base["root"]}
            root = self.names.get(args["root"])
        problems = []
        if root is None:
            problems.append(f"root must be one of {sorted(self.names)}")
        if len(self.tries) >= MAX_TRIES:
            problems.append(f"at most {MAX_TRIES} try_code runs per window")
        if not isinstance(files, dict) or not 1 <= len(files) <= TRY_FILES:
            problems.append(f"files: 1-{TRY_FILES} {{path: full content}}")
        else:
            for path, text in files.items():
                if not str(path).endswith(".py") or ".." in str(path) or str(path).startswith("/"):
                    problems.append(f"{path}: a relative .py path inside the repository")
                if "test" in str(path).split("/")[0] or str(path).split("/")[-1].startswith(
                        "test_"):  # fmt: skip
                    problems.append(f"{path}: a test file: put its source in the `tests` "
                                    "argument (one pytest module), not in `files`")
                elif len(str(text)) > TRY_CHARS:
                    problems.append(f"{path}: at most {TRY_CHARS} characters")
        if "def test" not in tests or len(tests) > TEST_CHARS:
            problems.append(f"tests: pytest functions, at most {TEST_CHARS} characters")
        if problems:
            return ToolResult("REFUSED:\n- " + "\n- ".join(problems), error=True)
        commit = registry.main_commit(root)
        touched = {p for p in files}
        existing = sorted({t for c in self.store.components(root.name) if c["path"] in touched
                           for t in c["tests"]})[:5]  # fmt: skip
        overlay = dict(files) | {"tests/test_flash_reference.py": tests}
        try:
            report = service(root).run(commit, overlay,
                                       files=["tests/test_flash_reference.py", *existing])
        except Exception as exc:  # noqa: BLE001 - a sandbox failure is reported, not raised
            return ToolResult(f"the sandbox run failed: {type(exc).__name__}: {exc}"[:600],
                              error=True)  # fmt: skip
        counts = report.counts  # TestReport properties (live 2026-11-19: called as methods)
        if not sum(counts.values()):
            return ToolResult("no test ran: your test file collected nothing (is it Python source, "
                              "not a quoted string? every test a top-level def test_...)\n"
                              + report.output[-1500:], error=True)  # fmt: skip
        tid = hashlib.sha256(json.dumps([sorted(files.items()), tests]).encode()).hexdigest()[:8]
        failing = list(report.failing)[:12]
        self.tries[tid] = {"root": root.name, "files": dict(files), "tests": tests,
                           "counts": counts, "commit": commit, "failing": failing,
                           "existing_tests": existing}  # fmt: skip
        if self.folder is not None:
            atomic_json(self.folder / f"try-{tid}.json", self.tries[tid])
        causes = "\n".join(f"- {k}: {v.get('message', '')[:240]}"
                           for k, v in list(report.causes.items())[:6])  # fmt: skip
        return ToolResult(f"try {tid} on {root.name} main {commit[:10]}: {counts} "
                          f"(your tests plus {len(existing)} existing test file(s) of the "
                          f"touched modules)" + (f"\nfailing: {failing}\n{causes}" if failing
                                                 else ""))  # fmt: skip

    def _resolve(self, args):
        from ..engineering import parking

        # D196: say which messages exist to be resolved (live 2026-11-19: Flash tried ids 0 and 1
        # on an empty inbox after a nudge named resolve_message among the commit tools)
        open_ids = [x["id"] for x in self.store.inbox("flash", ("open", "answered"))]
        listed = (f"open messages addressed to you: {', '.join(f'#{i}' for i in open_ids)}"
                  if open_ids else "your inbox is empty: there is no message to resolve, so "
                  "this window needs no resolve_message")  # fmt: skip
        try:
            m = self.store.message(int(args.get("id")))
        except (KeyError, TypeError, ValueError):
            return ToolResult(f"no message {args.get('id')!r}; {listed}. resolve_message closes "
                              "only a message listed by inbox.", error=True)  # fmt: skip
        if m["to_role"] != "flash" or m["status"] not in ("open", "answered"):
            return ToolResult(f"message {m['id']} is not open for you (to {m['to_role']}, "
                              f"{m['status']}); {listed}.", error=True)  # fmt: skip
        outcome, text = args.get("outcome"), str(args.get("resolution", "")).strip()
        if outcome not in OUTCOMES:
            return ToolResult(f"outcome must be one of {OUTCOMES}", error=True)
        if len(text) < 40:
            return ToolResult("the resolution states what was decided and the evidence",
                              error=True)  # fmt: skip
        instructions = str(args.get("instructions", "")).strip()
        ref = self._try_id(args.get("reference_try"))
        if ref:
            if ref not in self.tries:
                return ToolResult(f"reference_try {ref} is not a try_code run of this window",
                                  error=True)  # fmt: skip
            t = self.tries[ref]
            instructions += ("\nReference implementation from Flash Next (run against main: "
                             f"{t['counts']}):\n" + "\n".join(f"# {p}\n{x}" for p, x in
                                                               t["files"].items()))[:6000]
        if outcome == "escalation":
            child = self.store.escalate(m["id"], self.by, text)
            self.resolved.append(m["id"])
            return ToolResult(f"escalated to the operator as message {child}")
        applied = ""
        root = self.names.get(m["root"] or "")
        finished = root is not None and (
            self._queue_state(root, m["objective"]) in FINISHED_GOAL_STATES
            or self._package_state(root.name, m["objective"]) in FINISHED_PACKAGE_STATES)
        if (outcome == "revised_plan" and finished
                and not any(p.startswith(f"{root.name}/") for p in self.packages)):
            # D260 (live 11-23, message 50: "replaced by two packages" on numkit, both
            # delegations refused, so no package existed): a revised plan for a finished goal
            # is a delegation in this window
            state = (self._queue_state(root, m["objective"])
                     or self._package_state(root.name, m["objective"]))
            return ToolResult(
                f"REFUSED: {m['objective']} on {root.name} is {state}, and nothing was "
                "delegated for "
                f"{root.name} in this window, so there is no revised plan to record. Delegate the "
                "replacement first (then resolve), or choose deferral, rejection or escalation.",
                error=True)  # fmt: skip
        if outcome == "revised_plan" and m["kind"] == "assistance_request" and \
                root is not None and self._parked(root, m["objective"]):
            # only a parked objective is resumed (live 2026-11-19, window 2: a request about an
            # experiment, whose "objective" is a label, failed with KeyError twice)
            if self._failed_hidden_verification(root, m["objective"]):
                return ToolResult(
                    "REFUSED: this objective failed its verification against acceptance tests "
                    "the hierarchy never sees; a resume from that signal is the operator's "
                    "decision (D164). Choose deferral, rejection or escalation, or delegate a "
                    "new, re-specified package.", error=True)  # fmt: skip
            try:
                parking.resume(root, m["objective"], f"{self.by}, window {self.window}: {text}",
                               instructions, by=self.by)  # fmt: skip
            except (ValueError, PermissionError) as exc:
                return ToolResult(f"REFUSED by the resume path: {exc}", error=True)
            applied = " The objective is resumed (one bounded replan) with your instructions."
        try:
            self.store.resolve(m["id"], self.by, outcome, text + (
                f"\nINSTRUCTIONS: {instructions}" if instructions else ""))
        except (ValueError, PermissionError) as exc:
            return ToolResult(f"REFUSED: {exc}", error=True)
        self.resolved.append(m["id"])
        return ToolResult(f"message {m['id']} closed: {outcome}.{applied}")

    def _try_id(self, value):
        """The id of a try_code run of this window named in ``value`` (live 2026-11-19: Flash
        wrote a sentence beginning with "try c8eb3181 on ..."), else the value itself."""
        text = str(value or "").strip()
        if not text or text in self.tries:
            return text or None
        found = [t for t in self.tries if t in text]
        return found[0] if len(found) == 1 else text

    def _withdraw_package(self, args):
        """D262 (live 11-23, message 52: Flash resolved "withdraw both" for two packages in the
        goal pipeline with no means to do it; they stayed `evaluating`)."""
        from ..engineering import goalgen, parking

        pid, reason = str(args.get("id", "")).strip(), str(args.get("reason", "")).strip()
        if len(reason) < 30:
            return ToolResult("give the reason (a sentence: why it should not be built)",
                              error=True)  # fmt: skip
        rows = self.store.rows("packages", "id=?", (pid,))
        if not rows:
            return ToolResult(f"no package {pid!r} (use root/key, as plans lists them)",
                              error=True)  # fmt: skip
        row = rows[0]
        if row["status"] not in ("proposed", "evaluating", "reserved", "admitted"):
            return ToolResult(f"package {pid} is {row['status']}: only a package not yet "
                              "planned can be withdrawn", error=True)  # fmt: skip
        root = self.names.get(row["root"])
        try:
            if row["status"] == "admitted" and root is not None:
                parking.withdraw(root, row["key"], f"{self.by}: {reason}", by=self.by)
            elif row.get("goalgen_run"):
                folder = Path(self.main) / "runs" / "goalgen" / row["goalgen_run"]
                goalgen.withdraw_proposal(folder, row["key"], reason, self.by)
        except (KeyError, ValueError, RuntimeError, PermissionError) as exc:
            return ToolResult(f"REFUSED: {exc}", error=True)
        self.store.set_state("packages", pid, "abandoned", f"withdrawn by {self.by}: {reason}",
                             by=self.by)  # fmt: skip
        return ToolResult(f"package {pid} withdrawn: it will not be evaluated or planned.")

    def _package_state(self, root_name: str, key) -> str | None:
        """The strategy store's state of package ``root/key`` (None when there is none)."""
        rows = self.store.rows("packages", "id=?", (f"{root_name}/{key}",)) if key else []
        return rows[0]["status"] if rows else None

    @staticmethod
    def _queue_state(root: Path, key) -> str | None:
        """The goal queue's state of ``key`` on ``root`` (None for a label that is no goal)."""
        from ..engineering import parking

        if not key:
            return None
        try:
            return next((v["state"] for v in parking.queue_view(Path(root)) if v["key"] == key),
                        None)  # fmt: skip
        except (OSError, ValueError):
            return None

    @staticmethod
    def _parked(root: Path, key) -> bool:
        from ..engineering.driver import objectives

        if not key or not (Path(root) / "objectives.db").exists():
            return False
        obj = objectives(root)
        try:
            row = obj.objective(key, missing_ok=True)
            return row is not None and row["state"] == "parked"
        finally:
            obj.close()

    @staticmethod
    def _failed_hidden_verification(root: Path, key) -> bool:
        from ..engineering.driver import objectives

        obj = objectives(root)
        try:
            last = obj.verification(key) if obj.objective(key, missing_ok=True) else None
            return last is not None and not last["verified"]
        finally:
            obj.close()

    def _decide(self, args):
        try:
            did = self.store.decide(str(args.get("subject", ""))[:200],
                                    str(args.get("decision", ""))[:2000],
                                    str(args.get("rationale", "")), self.by,
                                    {"evidence": args.get("evidence"), "window": self.window})
        except ValueError as exc:
            return ToolResult(f"REFUSED: {exc}", error=True)
        self.decisions.append(did)
        return ToolResult(f"decision {did} recorded")

    def _alternative(self, args):
        try:
            aid = self.store.allow_alternative(args.get("root"), args.get("subject", ""),
                                               args.get("existing", ""), args.get("reason", ""),
                                               self.by)  # fmt: skip
        except ValueError as exc:
            return ToolResult(f"REFUSED: {exc}", error=True)
        return ToolResult(f"alternative {aid} recorded")

    def _finish(self, args):
        if getattr(self, "kind", "") == "verify" and not getattr(self, "_finish_refused", False):
            # D245 (live 11-22, jobs 37 and 44: Flash read for 60 calls and wrote its answers into
            # the summary; none was recorded): finishing with unrecorded answers is refused once
            answered = len(getattr(self, "answers", None) or {})
            expected = getattr(self, "expected_answers", 0)
            if answered < expected:
                self._finish_refused = True
                atomic_json(self.folder / "finish-refused.json",  # the summary is kept either way
                            {"summary": str(args.get("summary", ""))[:6000],
                             "next_step": str(args.get("next_step", ""))[:2000],
                             "answered": answered, "expected": expected, "time": time.time()})
                return ToolResult(
                    f"Not finished: {answered} of {expected} questions have a recorded answer. "
                    "Answers in the summary are not recorded: call answer_question for each "
                    "question now (record 'cannot be answered from the sources' where that is "
                    "so), then finish.", error=True)  # fmt: skip
        summary, nxt = str(args.get("summary", "")).strip(), str(args.get("next_step", "")).strip()
        if len(summary) < 40 or len(nxt) < 20:
            return ToolResult("finish with a summary of what you decided and the next "
                              "dependency-aware step", error=True)  # fmt: skip
        self.summary = {"summary": summary, "next_step": nxt}
        self.store.decide(f"window:{self.window}", summary[:2000], nxt, self.by,
                          {"packages": self.packages, "resolved": self.resolved})
        return ToolResult("window closed", finish=self.summary | {
            "packages": self.packages, "resolved": self.resolved, "tries": list(self.tries),
            "decisions": self.decisions})

    # ---- the tool set

    def tools(self) -> list[Tool]:
        from ..engineering import proposer

        own = [
            Tool("architecture", "The master architecture registry: per root its main commit, "
                 "modules by dependency layer with summaries, and goals (capabilities) by state.",
                 _obj([], root=STRING), self._architecture),
            Tool("module_detail", "One module of a root: imports, importers, tests and every "
                 "public symbol with its signature.", _obj(["root", "path"], root=STRING,
                                                           path=STRING), self._module_detail),
            Tool("read_source", "Numbered lines of a file on main of a run root, or of the "
                 "Pipeline platform itself (root \"pipeline\"): exact text, for citing path:line.",
                 _obj(["root", "path"], root=STRING, path=STRING, start=INTEGER, end=INTEGER),
                 self._read_source),
            Tool("search_code", "Lines on main of a run root (or \"pipeline\") that contain a text "
                 "(exact, case-sensitive), as path:line: text; optional path prefix.",
                 _obj(["root", "text"], root=STRING, text=STRING, path=STRING),
                 self._search_code),
            Tool("find_existing", "Duplicate check (Section IV): what already exists, is planned "
                 "or is being built that resembles a description (symbols, goals, packages).",
                 _obj(["description"], description=STRING, root=STRING,
                      names={"type": "array", "items": STRING}), self._find_existing),
            Tool("plans", "Programs, initiatives, milestones and work packages with their "
                 "pipeline states; ready milestones; recent decisions.", _obj([]),
                 lambda a: ToolResult(self.plans_text())),
            Tool("inbox", "Open messages addressed to you (escalations, disagreements, "
                 "failures), with their threads.", _obj([]),
                 lambda a: ToolResult(messages.render_inbox(self.store))),
            Tool("read_message", "One message and its whole thread.", _obj(["id"], id=INTEGER),
                 self._read_message),
            Tool("study", "Queue a paper (doc_id or a passage_id you saw) for an exact reading "
                 "of its equations from the page images, by two independent readers; optional "
                 "pages; say why (the idea it serves).",
                 _obj(["why"], doc_id=STRING, passage_id=INTEGER, why=STRING,
                      pages={"type": "array", "items": INTEGER}), self._study),
            Tool("read_page", "A page read from its image: transcription, every equation with "
                 "its id and status, and the explanations already recorded.",
                 _obj([], doc_id=STRING, passage_id=INTEGER, page=INTEGER), self._read_page),
            Tool("explain", "Record the explanation of one equation of a read page: meaning, "
                 "every symbol, assumptions, the idea behind it, limitations, how it relates to "
                 "the equations around it, where it could apply in this platform, how a use of "
                 "it would be verified, with quotes of the passages you read that support it "
                 "(every quote is checked).",
                 _obj(["page", "equation_id", "meaning", "symbols", "assumptions", "idea",
                       "limitations", "relations", "applicability", "verification", "sources"],
                      doc_id=STRING, passage_id=INTEGER, page=INTEGER, equation_id=STRING,
                      meaning=STRING, symbols={"type": "object",
                                               "additionalProperties": STRING},
                      assumptions=STRING, idea=STRING, limitations=STRING, relations=STRING,
                      applicability=STRING, verification=STRING,
                      sources=proposer.SOURCES), self._explain),
            Tool("package_detail", "A work package's pipeline record: state, the review "
                 "findings, the revised descriptions (use before re-specifying a rejected one).",
                 _obj(["id"], id=STRING), self._package_detail),
            Tool("experiments", "The research and experiment registry: hypotheses, experiments, "
                 "methods, components and configurations matching a query.",
                 _obj([], query=STRING), self._experiments),
            Tool("define_initiative", "Record a program (new or existing), an initiative with "
                 "its construction plan and its milestones (in order, with dependencies).",
                 _obj(["id", "title", "purpose", "plan", "roots", "milestones"],
                      program_id=STRING,
                      program=_obj(["id", "title", "purpose"], id=STRING, title=STRING,
                                   purpose=STRING),
                      id=STRING, title=STRING, purpose=STRING,
                      plan=_obj(list(PLAN_KEYS), **{k: STRING for k in PLAN_KEYS},
                                interfaces=STRING, mathematics=STRING, evaluation=STRING),
                      roots={"type": "array", "items": STRING},
                      milestones={"type": "array", "items": _obj(
                          ["id", "title", "criteria"], id=STRING, title=STRING,
                          criteria=STRING, depends={"type": "array", "items": STRING})}),
                 self._define_initiative),
            Tool("delegate", "Delegate work packages of a milestone (at most 3 per window). Each "
                 "becomes a goal of one root, evaluated by the platform's pipeline.",
                 _obj(["milestone", "packages"], milestone=STRING, packages={
                     "type": "array", "items": _obj(
                         ["key", "root", "title", "description", "rationale", "max_items",
                          "reuse", "duplication"],
                         key=STRING, root=STRING, title=STRING, description=STRING,
                         rationale=STRING, max_items=INTEGER, reuse=STRING,
                         duplication=STRING, sources=proposer.SOURCES,
                         after={"type": "array", "items": STRING},
                         alternative_of=STRING, alternative_reason=STRING,
                         engineering_only_reason=STRING,
                         reference_try={"type": "string", "description": "the 8-character id "
                                        "a try_code run of this window returned"},
                         supersedes={"type": "array", "items": STRING,
                                     "description": "ids (root/key) of rejected packages of "
                                                    "this milestone that this one replaces"})}),
                 self._delegate),
            Tool("try_code", "Run your own reference implementation and pytest tests against a "
                 "root's main in the sandbox (with the existing tests of the touched modules). To "
                 "iterate, give base_try (an earlier try's id) and send only the files you "
                 "change; tests are reused when omitted. Every call stays in your context: keep "
                 "files short.",
                 _obj(["root", "files"], root=STRING,
                      files={"type": "object", "additionalProperties": STRING}, tests=STRING,
                      base_try=STRING),
                 self._try_code),
            Tool("resolve_message", "Close a message addressed to you with an outcome "
                 "(resolution, revised_plan, experiment, deferral, rejection, escalation).",
                 _obj(["id", "outcome", "resolution"], id=INTEGER, outcome=STRING,
                      resolution=STRING, instructions=STRING, reference_try=STRING),
                 self._resolve),
            Tool("withdraw_package", "Withdraw a package you delegated that should not be "
                 "built (a duplicate, superseded, no longer needed): it leaves the goal pipeline "
                 "(evaluation skips it) or, if already admitted and only queued, the root's "
                 "queue. Saying 'withdrawn' in a resolution does not do this.",
                 _obj(["id", "reason"], id=STRING, reason=STRING), self._withdraw_package),
            Tool("record_decision", "Record an architectural or scientific decision with its "
                 "rationale and evidence.", _obj(["subject", "decision", "rationale"],
                                                 subject=STRING, decision=STRING,
                                                 rationale=STRING, evidence=STRING),
                 self._decide),
            Tool("allow_alternative", "Record an intentional alternative implementation and "
                 "why it is kept.", _obj(["root", "subject", "existing", "reason"],
                                         root=STRING, subject=STRING, existing=STRING,
                                         reason=STRING), self._alternative),
            Tool("finish", "End the window: what you decided, and the next dependency-aware "
                 "step.", _obj(["summary", "next_step"], summary=STRING, next_step=STRING),
                 self._finish),
        ]  # fmt: skip
        borrowed = []
        if self.research is not None:
            borrowed = [t for t in proposer.proposal_tools(self.research, self.roots, True, 1)
                        if t.name != "submit_proposals"]
        else:
            borrowed = [t for t in proposer.proposal_tools(None, self.roots, False, 1)
                        if t.name in ("repo_api", "repo_source")]
        if getattr(self, "kind", "") == "verify":  # D218
            own.insert(len(own) - 1, Tool(
                "answer_question", "Record your answer to one verification question, with the "
                "exact source locations (path:line or path:start-end, and the root) that support "
                "it. Answer only from what you read with your tools.",
                _obj(["id", "answer", "citations"], id=STRING, answer=STRING,
                     citations={"type": "array", "items": STRING}), self._answer_question))
        return own[:13] + borrowed + own[13:]

    # ---- D218: exact source reading (run roots and the platform itself)

    def _git_root(self, root):
        if root == "pipeline":
            return self.main, "HEAD"
        r = self.names.get(root)
        if r is None:
            raise ValueError(f"unknown root {root!r}; one of {sorted(self.names) + ['pipeline']}")
        return r / "repo.git", "refs/heads/main"

    def _read_source(self, args):
        import subprocess

        try:
            repo, ref = self._git_root(str(args.get("root", "")))
        except ValueError as exc:
            return ToolResult(str(exc), error=True)
        path = str(args.get("path", "")).strip().lstrip("/")
        out = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{path}"],
                             capture_output=True, text=True)  # fmt: skip
        if out.returncode != 0:
            return ToolResult(f"no file {path!r} on {args.get('root')}", error=True)
        lines = out.stdout.splitlines()
        start = max(1, int(args.get("start") or 1))
        end = min(len(lines), int(args.get("end") or start + 159), start + 199)
        body = "\n".join(f"{i:5d}  {lines[i - 1]}" for i in range(start, end + 1))
        return ToolResult(f"{args.get('root')}:{path} lines {start}-{end} of {len(lines)}\n"
                          + body)

    def _search_code(self, args):
        import subprocess

        try:
            repo, ref = self._git_root(str(args.get("root", "")))
        except ValueError as exc:
            return ToolResult(str(exc), error=True)
        text = str(args.get("text", ""))
        if len(text) < 3:
            return ToolResult("search for at least 3 characters", error=True)
        cmd = ["git", "-C", str(repo), "grep", "-n", "-F", "-I", "-e", text, ref]
        if args.get("path"):
            cmd += ["--", str(args["path"])]
        out = subprocess.run(cmd, capture_output=True, text=True)
        hits = [h.split(":", 1)[1] for h in out.stdout.splitlines()][:40]
        return ToolResult("\n".join(hits) or f"no line contains {text!r}")

    def _answer_question(self, args):
        answers = getattr(self, "answers", None)
        if answers is None:
            answers = self.answers = {}
        qid = str(args.get("id", "")).strip()
        cites = [str(c) for c in (args.get("citations") or [])][:12]
        if not qid or not str(args.get("answer", "")).strip():
            return ToolResult("give the question id and your answer", error=True)
        if not cites:
            return ToolResult("cite the source locations you read (root and path:line)",
                              error=True)  # fmt: skip
        answers[qid] = {"answer": str(args["answer"])[:3000], "citations": cites,
                        "time": time.time()}
        atomic_json(self.folder / "answers.json", answers)
        return ToolResult(f"recorded answer {qid} ({len(answers)} so far)")

    # ---- study (D194): equations read correctly and explained, on demand

    def _studies(self):
        from .study import Study

        if getattr(self, "_study_cache", None) is None:
            self._study_cache = Study(self.store)
        return self._study_cache

    def _document(self, args):
        """A full document id from a doc_id (or a 10+ character prefix) or a passage_id."""
        import sqlite3

        from ..semantic import LIBRARY_DB, SEMANTIC_DB

        if args.get("passage_id") is not None:
            con = sqlite3.connect(f"file:{SEMANTIC_DB}?mode=ro", uri=True)
            row = con.execute("SELECT doc_id, page FROM passages WHERE id=?",
                              (int(args["passage_id"]),)).fetchone()  # fmt: skip
            con.close()
            if row is None:
                raise ValueError(f"no passage {args['passage_id']}")
            return row[0], row[1]
        prefix = str(args.get("doc_id", "")).strip()
        if len(prefix) < 10:
            raise ValueError("give doc_id (at least 10 characters) or passage_id")
        con = sqlite3.connect(f"file:{LIBRARY_DB}?mode=ro", uri=True)
        rows = con.execute("SELECT id, path FROM documents WHERE id LIKE ? AND duplicate_of IS "
                           "NULL", (prefix + "%",)).fetchall()  # fmt: skip
        con.close()
        if len(rows) != 1:
            raise ValueError(f"doc_id {prefix!r} matches {len(rows)} documents")
        if CODE_CORPUS in rows[0][1]:
            raise ValueError("that is a code file of the library's code corpus, "
                             "not a paper: there are no printed equations to study")
        return rows[0][0], None

    def _study(self, args):
        try:
            doc, page = self._document(args)
            pages = args.get("pages") or ([page] if page is not None else None)
            out = self._studies().request(doc, pages, str(args.get("why", "")), self.by,
                                          priority=2)  # fmt: skip
        except (ValueError, KeyError) as exc:
            return ToolResult(f"REFUSED: {exc}", error=True)
        return ToolResult(f"document {doc[:10]}: queued pages {out['queued'] or 'none'}; already "
                          f"requested {out['already'] or 'none'}. Pages are read from the page "
                          "image by two independent readers in the next reading block (the pool "
                          "stopped); then read_page shows them with every equation's status, "
                          "here or in a later window.")

    def _read_page(self, args):
        try:
            doc, page = self._document(args)
            page = int(args.get("page") or page or 0)
        except (ValueError, KeyError, TypeError) as exc:
            return ToolResult(f"REFUSED: {exc}", error=True)
        text = self._studies().render_page(doc, page)
        if not text:
            req = self.store.db.execute("SELECT status FROM study_requests WHERE doc_id=? AND "
                                        "page=?", (doc, page)).fetchone()  # fmt: skip
            return ToolResult(f"page {page} of {doc[:10]} has not been read from its image yet ("
                              f"{'request status: ' + req['status'] if req else 'not requested'}"
                              "); request it with study. Its PDF text (read_passage) can garble "
                              "formulas.")
        return ToolResult(text)

    def _explain(self, args):
        try:
            doc, page = self._document(args)
            page = int(args.get("page") or page or 0)
        except (ValueError, KeyError, TypeError) as exc:
            return ToolResult(f"REFUSED: {exc}", error=True)
        citations, problems = [], []
        for src in args.get("sources") or []:
            if self.research is None:
                break
            try:
                citations.append(self.research.resolve(src))
            except (ValueError, AttributeError) as exc:
                problems.append(str(exc))
        if not citations or problems:
            # D197: every cited source must check out (before, one valid quote let an invalid one
            # through); fix or drop the failing source and send the explanation again
            return ToolResult("REFUSED: cite the passages that define the symbols and state the "
                              "idea (sources: quotes of passages you read; every quote must be "
                              "in the passage it names)"
                              + (f": {problems}" if problems else ""), error=True)
        try:
            out = self._studies().explain(doc, page, args, citations, self.by)
        except (ValueError, PermissionError) as exc:
            return ToolResult(f"REFUSED: {exc}", error=True)
        from ..math_store import AUTHORITATIVE

        warn = "" if out["status"] in AUTHORITATIVE else (
            " NOTE: this transcription is not confirmed by readers of two model families; the "
            "explanation is recorded as PROVISIONAL and is not a reference until it is.")
        return ToolResult(f"explanation of {out['equation']} recorded.{warn} Still unexplained on "
                          f"this page: {out['remaining'] or 'none'}")

    def study_text(self, limit=1500) -> str:
        from ..math_store import AUTHORITATIVE

        st = self._studies()
        waiting = st.queue("extracted", 12)
        queued = st.queue("queued", 200)
        lines = [f"{len(queued)} page(s) queued for reading; {len(waiting)} read and waiting for "
                 "explanation" + (":" if waiting else ".")]
        for w in waiting:
            eqs = st.equations(w["doc_id"], w["page"])
            good = sum(e["status"] in AUTHORITATIVE for e in eqs)
            lines.append(f"- doc_id {w['doc_id'][:16]} page {w['page']}: {len(eqs)} equations "
                         f"({good} agreed across reader families) -- {w['why'][:80]}")
        return "\n".join(lines)[:limit]

    def _package_detail(self, args):
        """A package's pipeline record: its state, the review's findings (every round) and the
        last revised description; never tests (the reviews read the description only)."""
        pid = str(args.get("id", ""))
        rows = self.store.rows("packages", "id=?", (pid,))
        if not rows:
            return ToolResult(f"no package {pid!r} (ids look like root/key)", error=True)
        p = rows[0]
        lines = [f"package {pid} [{p['status']}] milestone {p['milestone_id']}: {p['title']}"]
        folder = self.main / "runs" / "goalgen" / str(p["goalgen_run"] or "")
        record = folder / "record.json"
        if record.exists():
            entry = json.loads(record.read_text()).get(p["key"]) or {}
            lines.append(f"pipeline stage: {entry.get('stage')}; revisions: "
                         f"{entry.get('revisions')}")
            for r in entry.get("reasons") or entry.get("problems") or []:
                lines.append(f"- final finding: {str(r)[:700]}")
        for f in sorted((folder / "review").glob(f"{p['key']}.revision-*.json")):
            rev = json.loads(f.read_text())
            lines.append(f"{f.name}: description after revision:\n"
                         f"{str(rev.get('description', ''))[:2500]}")
        return ToolResult("\n".join(lines)[:7000])

    def _read_message(self, args):
        try:
            thread = self.store.thread(int(args.get("id")))
        except (KeyError, TypeError, ValueError):
            return ToolResult(f"no message {args.get('id')!r}", error=True)
        return ToolResult("\n\n".join(
            f"message {m['id']} [{m['kind']}] {m['from_role']} ({m['from_agent']}) -> "
            f"{m['to_role']} [{m['status']}{'/' + m['outcome'] if m['outcome'] else ''}] about "
            f"{m['root']}/{m['objective']}\n{m['subject']}\n{m['body'][:2500]}\nevidence: "
            f"{json.dumps(m['evidence'])[:600]}\nrequested: {m['requested']}"
            + (f"\nresolution: {m['resolution'][:800]}" if m["resolution"] else "")
            for m in thread)[:7000])
