"""A session's working tree over a base commit (ADR-044).

The workspace holds the base tree's text in memory and an overlay of the session's edits.
Nothing is written to the repository: the result of a session is the set of changed files,
which becomes an ordinary ``Candidate`` and goes through the coordinator's path checks,
sandboxed acceptance checks, independent review and the single integrator, unchanged.

After every edit the workspace re-derives the code graph (only changed files are
re-extracted) and reports the consistency findings the edit introduced, so the editing
model learns at once that the caller in another module no longer matches.
"""

import ast
import io
import json
import keyword
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from . import edits
from .codegraph import GraphCache, is_test_path
from .edits import EditError
from .impact import delta, impact, new_diagnostics, new_stubs

TEXT_SUFFIXES = (".py", ".md", ".toml", ".cfg", ".ini", ".json", ".txt", ".yaml", ".yml")
MAX_FILE_BYTES = 600_000
MAX_CHANGED_LINES = 1500  # one session's total diff (added + removed lines)


@dataclass(frozen=True)
class Layout:
    """How a target repository is laid out (operator configuration, not model output)."""

    source_roots: tuple = ("", "src/", "lib/")  # where importable packages start
    exclude: tuple = ("evidence/", "runs/", "docs/", "build/", "dist/", ".venv/")
    test_style: str = "unittest"  # or "pytest"

    @classmethod
    def from_dict(cls, data):
        data = data or {}
        return cls(tuple(data.get("source_roots", cls.source_roots)),
                   tuple(data.get("exclude", cls.exclude)),
                   data.get("test_style", cls.test_style))  # fmt: skip

    def included(self, path):
        return path.endswith(TEXT_SUFFIXES) and not any(path.startswith(x) for x in self.exclude)


def load_tree(repo: Path, commit: str, layout: Layout | None = None) -> dict[str, str]:
    """Text files of a commit for analysis and editing (bounded per file; binary, generated
    and excluded directories are left out). Read through ``git cat-file``: no checkout."""
    from ..repomap import _git, cat_blobs

    layout = layout or Layout()
    wanted = {}
    for rec in _git(repo, "ls-tree", "-r", "-l", "-z", commit).split("\0"):
        if not rec:
            continue
        meta, path = rec.split("\t", 1)
        mode, kind, sha, size = meta.split()
        if kind == "blob" and mode in ("100644", "100755") and layout.included(path) and (
                int(size) <= MAX_FILE_BYTES):  # fmt: skip
            wanted[path] = sha
    blobs = cat_blobs(repo, list(wanted.values()))
    return {p: blobs[s].decode("utf-8", errors="replace") for p, s in wanted.items()}


def in_scope(path, scope):
    return any(path == s or path.startswith(s.rstrip("/") + "/") for s in scope)


def safe_path(path):
    p = PurePosixPath(path)
    return bool(p.parts) and not p.is_absolute() and str(p) == path and not any(
        x in (".git", "..", ".") for x in p.parts) and "\\" not in path and "\x00" not in path


@dataclass
class Workspace:
    base: dict  # path -> text at the base commit (never modified)
    base_commit: str = ""
    scope: tuple | None = None  # writable path prefixes; None: everything not protected
    protected: tuple = ()  # paths a session may read but never change
    layout: Layout = field(default_factory=Layout)
    cache: GraphCache = field(default_factory=GraphCache)
    files: dict = field(init=False)
    history: list = field(default_factory=list)  # (path, previous text or None)

    def __post_init__(self):
        self.files = dict(self.base)
        self._graph = self._base_graph = None

    @classmethod
    def from_repo(cls, repo: Path, commit: str, **kwargs):
        from ..repomap import _git

        commit = _git(repo, "rev-parse", commit).strip()
        layout = kwargs.get("layout") or Layout()
        return cls(load_tree(repo, commit, layout), base_commit=commit, **kwargs)

    # ---- graphs
    @property
    def graph(self):
        if self._graph is None:
            self._graph = self.cache.graph(self.files, self.layout.source_roots)
        return self._graph

    @property
    def base_graph(self):
        if self._base_graph is None:
            self._base_graph = self.cache.graph(self.base, self.layout.source_roots)
        return self._base_graph

    # ---- reading
    def read(self, path):
        if path not in self.files:
            near = [p for p in self.files if PurePosixPath(p).name == PurePosixPath(path).name]
            hint = f" Did you mean {', '.join(sorted(near)[:3])}?" if near else ""
            raise EditError(f"No such file: {path}.{hint}")
        return self.files[path]

    def writable(self, path):
        if not safe_path(path) or path in self.protected:
            return False
        return self.scope is None or in_scope(path, self.scope)

    def _require_writable(self, path):
        if not safe_path(path):
            raise EditError(f"Unsafe path: {path}")
        if path in self.protected:
            raise EditError(f"{path} is protected: this task must not change it.")
        if self.scope is not None and not in_scope(path, self.scope):
            raise EditError(f"{path} is outside this task's scope. You may change only: "
                            + ", ".join(self.scope))  # fmt: skip

    # ---- writing
    def _commit(self, path, new_text, applied=None):
        old = self.files.get(path)
        if new_text == old:
            raise EditError("The edit changes nothing.")
        error = edits.syntax_error(path, new_text)
        if error and (old is None or edits.syntax_error(path, old) is None):
            shown = ""
            if applied is not None:
                first = max(1, applied.first_line - 2)
                shown = ("\nYour edit would have produced:\n"
                         + edits.numbered(new_text, first, applied.first_line
                                          + applied.new_lines + 2))  # fmt: skip
            raise EditError(f"Edit not applied: it makes {path} invalid Python ({error})."
                            f"{shown}\nFix the edit and send it again; do not resend it "
                            "unchanged.")  # fmt: skip
        self.files[path] = new_text
        if self.changed_lines() > MAX_CHANGED_LINES:
            if old is None:
                del self.files[path]
            else:
                self.files[path] = old
            raise EditError(f"Edit not applied: the session's total diff would exceed "
                            f"{MAX_CHANGED_LINES} changed lines. Keep the change focused.")
        self.history.append((path, old))
        self._graph = None
        return self._result(path, applied)

    def _result(self, path, applied):
        out = {"path": path}
        if applied is not None:
            text = self.files[path]
            first = max(1, applied.first_line - 2)
            last = applied.first_line + applied.new_lines + 1
            out.update(first_line=applied.first_line, replaced_lines=applied.old_lines,
                       new_lines=applied.new_lines, matched=applied.how,
                       now=edits.numbered(text, first, last))  # fmt: skip
        found = self.diagnostics()
        if found:
            out["problems_introduced_by_your_changes"] = [d.render() for d in found[:8]]
            if len(found) > 8:
                out["more_problems"] = len(found) - 8
        return out

    def edit(self, path, search, replace, occurrence=None):
        """Replace one unique block of ``path``.

        With ``occurrence`` (an int >= 1) replace only the n-th exact occurrence of ``search``.
        """
        self._require_writable(path)
        applied = edits.replace_block(self.read(path), search, replace, occurrence)
        return self._commit(path, applied.text, applied)

    def resolve(self, name, kinds=None):
        """The one symbol ``name`` denotes, or an EditError listing the candidates."""
        hits = self.graph.find(name)
        if kinds:
            hits = [s for s in hits if s.kind in kinds]
        if not hits:
            leaf = name.rsplit(".", 1)[-1].rsplit(":", 1)[-1]
            near = sorted({s.id for i, s in self.graph.symbols.items()
                           if s.q and leaf.lower() in s.name.lower()})[:6]  # fmt: skip
            hint = f" Similar: {', '.join(near)}" if near else ""
            raise EditError(f"No symbol named {name!r}.{hint}")
        exact = [s for s in hits if s.q == name.rsplit("::", 1)[-1].rsplit(":", 1)[-1]]
        candidates = exact or hits
        production = [s for s in candidates if not is_test_path(s.path)]
        if len(production) == 1:
            return production[0]
        if len(candidates) > 1:
            listed = ", ".join(s.id for s in candidates[:8])
            raise EditError(f"{name!r} is ambiguous: {listed}. Use the full path::name form.")
        return candidates[0]

    def replace_symbol(self, name, source):
        """Replace a whole function, method or class (decorators included) with ``source``."""
        sym = self.resolve(name, kinds=("function", "method", "class"))
        self._require_writable(sym.path)
        text = self.read(sym.path)
        line = text.split("\n")[sym.line - 1]
        prefix = line[: len(line) - len(line.lstrip(" \t"))]
        if not source.strip():
            raise EditError("The new source is empty. To remove code, replace the block that "
                            "contains it with edit.")  # fmt: skip
        applied = edits.replace_span(text, sym.first, sym.end, source, reindent_to=prefix)
        return self._commit(sym.path, applied.text, applied)

    def insert(self, path, source, after=None, before=None):
        """Insert ``source`` into ``path``: after or before a symbol (indented like it, with
        the blank lines that separate definitions), or at the end of the file."""
        self._require_writable(path)
        text = self.read(path)
        if not source.strip():
            raise EditError("Nothing to insert: the source is empty.")
        anchor = after or before
        if not anchor:
            line = text.count("\n") + (0 if text.endswith("\n") or not text else 1) + 1
            applied = edits.insert_at(text, line, source, blank_before=2 if text.strip() else 0)
            return self._commit(path, applied.text, applied)
        sym = self.resolve(anchor if ":" in anchor else f"{path}:{anchor}")
        if sym.path != path:
            raise EditError(f"{anchor} is defined in {sym.path}, not in {path}.")
        anchor_line = text.split("\n")[sym.line - 1]
        prefix = anchor_line[: len(anchor_line) - len(anchor_line.lstrip(" \t"))]
        gap = 1 if prefix else 2
        if after:
            applied = edits.insert_at(text, sym.end + 1, source, reindent_to=prefix,
                                      blank_before=gap)  # fmt: skip
        else:
            applied = edits.insert_at(text, sym.first, source, reindent_to=prefix,
                                      blank_after=gap)  # fmt: skip
        return self._commit(path, applied.text, applied)

    def create(self, path, content, replace=False):
        """A new file; with ``replace``, a whole new text for an existing one (D125)."""
        self._require_writable(path)
        if path in self.files and not replace:
            raise EditError(f"{path} already exists; change it with edit or replace_symbol.")
        if not path.endswith(TEXT_SUFFIXES):
            raise EditError(f"Only text files may be created ({', '.join(TEXT_SUFFIXES)}).")
        if not content.endswith("\n"):
            content += "\n"
        return self._commit(path, content)

    RENAME_CONFIDENCE = 0.8  # references edited by rename; weaker ones are only listed

    def rename(self, name, new_name):
        """Rename a function, method, class or module variable and every reference the
        code graph resolves to it with confidence (D79). A method is renamed together with
        the methods that override it or that it overrides. All files must be writable; the
        change is one history entry (undo reverts every file). References the graph cannot
        resolve with confidence, and mentions inside strings, are reported, not changed."""
        if not new_name.isidentifier() or keyword.iskeyword(new_name):
            raise EditError(f"{new_name!r} is not a valid Python identifier.")
        sym = self.resolve(name, kinds=("function", "method", "class", "variable"))
        old = sym.name
        if new_name == old:
            raise EditError("The new name is the old name.")
        graph = self.graph
        group, frontier = {sym.id}, [sym.id]
        while frontier:
            node = frontier.pop()
            for e in graph.out.get(node, []) + graph.inn.get(node, []):
                if e.kind == "override":
                    other = e.dst if e.src == node else e.src
                    if other not in group:
                        group.add(other)
                        frontier.append(other)
        for member in group:
            m = graph.symbols[member]
            parent = m.id.rsplit("::", 1)[0] + "::" + m.parent
            siblings = {c.name for c in graph.children(parent)} if m.parent else {
                s.name for s in graph.symbols.values() if s.path == m.path and not s.parent}
            if new_name in siblings:
                raise EditError(f"{new_name} is already defined beside {m.q} in {m.path}.")
        sites, uncertain = {}, []
        for member in sorted(group):
            m = graph.symbols[member]
            sites.setdefault(m.path, set()).add(m.line)
            for e in graph.inn.get(member, []):
                src = graph.symbols.get(e.src)
                if e.kind == "override" or src is None:
                    continue
                if e.conf >= self.RENAME_CONFIDENCE:
                    sites.setdefault(src.path, set()).add(e.line)
                else:
                    uncertain.append(f"{src.path}:{e.line} (in {src.q or 'module'}, "
                                     f"confidence {e.conf})")  # fmt: skip
        blocked = sorted(p for p in sites if not self.writable(p))
        if blocked:
            raise EditError("Rename not applied: it must change files outside this task's "
                            f"scope: {', '.join(blocked)}. Ask for them, or rename by hand "
                            "only where you may.")  # fmt: skip
        new_texts, changed_sites, missed = {}, {}, []
        for path, lines in sorted(sites.items()):
            text = self.files[path]
            hits = []
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type == tokenize.NAME and tok.string == old and tok.start[0] in lines:
                    hits.append(tok.start)
            found_lines = {line for line, _ in hits}
            missed += [f"{path}:{line}" for line in sorted(lines - found_lines)]
            if not hits:
                continue
            rows = text.split("\n")
            for line, col in sorted(hits, reverse=True):
                row = rows[line - 1]
                rows[line - 1] = row[:col] + new_name + row[col + len(old):]
            new_texts[path] = "\n".join(rows)
            changed_sites[path] = len(hits)
        for path, text in new_texts.items():
            error = edits.syntax_error(path, text)
            if error:
                raise EditError(f"Rename not applied: {path} would not parse ({error}).")
        olds = {path: self.files[path] for path in new_texts}
        self.files.update(new_texts)
        if self.changed_lines() > MAX_CHANGED_LINES:
            self.files.update(olds)
            raise EditError(f"Rename not applied: the session's diff would exceed "
                            f"{MAX_CHANGED_LINES} changed lines.")  # fmt: skip
        self.history.append(("*rename*", olds))
        self._graph = None
        pattern = re.compile(r"[\"']" + re.escape(old) + r"[\"']")
        strings = sorted(f"{p}:{t.count(chr(10), 0, m.start()) + 1}"
                         for p, t in self.files.items() if p.endswith(".py")
                         for m in pattern.finditer(t))[:20]  # fmt: skip
        out = {"renamed": f"{old} -> {new_name}", "symbols": sorted(group),
               "occurrences_changed": changed_sites}
        if uncertain:
            out["unresolved_references_not_changed"] = uncertain[:20]
        if missed:
            out["sites_without_the_name"] = missed[:20]
        if strings:
            out["string_mentions_not_changed"] = strings
        found = self.diagnostics()
        if found:
            out["problems_introduced_by_your_changes"] = [d.render() for d in found[:8]]
        return out

    def _module_of(self, path):
        from .codegraph import module_names

        names = module_names(path, self.layout.source_roots)
        return min(names, key=lambda n: n.count(".")) if names else None

    def _absolute(self, path, node):
        """The absolute module an ImportFrom node in file ``path`` refers to."""
        if not node.level:
            return node.module or ""
        parts = (self._module_of(path) or "").split(".")
        keep = len(parts) - node.level + (1 if path.endswith("__init__.py") else 0)
        return ".".join(parts[:max(keep, 0)] + ([node.module] if node.module else []))

    def move(self, name, dest):
        """Move a top-level function or class to module ``dest`` (D79): the destination gets
        the imports the moved code needs; ``from <source> import name`` elsewhere is rewritten
        to the destination; the source keeps a re-export only if it, or an attribute access
        through it, still uses the name. Refused when the two modules would import each
        other. One history entry; the consistency findings that follow are shown."""
        sym = self.resolve(name, kinds=("function", "class"))
        if sym.parent:
            raise EditError(f"{sym.q} is not top-level; only module-level functions and "
                            "classes can be moved.")  # fmt: skip
        src = sym.path
        if dest == src or not dest.endswith(".py"):
            raise EditError("The destination must be another Python module.")
        self._require_writable(src)
        self._require_writable(dest)
        if dest not in self.files and not any(p.startswith(str(PurePosixPath(dest).parent) + "/")
                                              for p in self.files):  # fmt: skip
            raise EditError(f"The directory of {dest} does not exist.")
        src_mod, dest_mod = self._module_of(src), self._module_of(dest)
        if not src_mod or not dest_mod:
            raise EditError("Both files must be importable modules of the repository.")
        text = self.files[src]
        tree = ast.parse(text)
        node = next(n for n in tree.body if getattr(n, "name", None) == sym.name)
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        lines = text.split("\n")
        block = "\n".join(lines[start - 1: node.end_lineno])
        used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        needed, local_defs = [], set()
        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                keep = [a for a in stmt.names
                        if (a.asname or a.name.split(".")[0]) in used]  # fmt: skip
                if keep and isinstance(stmt, ast.Import):
                    needed.append(ast.unparse(ast.Import(names=keep)))
                elif keep:
                    module = self._absolute(src, stmt)
                    needed.append(ast.unparse(ast.ImportFrom(module=module, names=keep, level=0)))
            elif stmt is not node:
                for target in ast.walk(stmt):
                    if isinstance(target, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        local_defs.add(target.name)
                        break
                    if isinstance(target, ast.Name) and isinstance(target.ctx, ast.Store):
                        local_defs.add(target.id)
        local_used = sorted((local_defs & used) - {sym.name})
        if local_used:
            needed.append(f"from {src_mod} import {', '.join(local_used)}")
        rest = "\n".join(lines[: start - 1] + lines[node.end_lineno:])
        rest_tree = ast.parse(rest)
        src_uses = sym.name in {n.id for n in ast.walk(rest_tree) if isinstance(n, ast.Name)}
        new_texts, rewritten = {}, []
        importers_by_name = set()
        for path, body in sorted(self.files.items()):
            if not path.endswith(".py") or path == src:
                continue
            try:
                ptree = ast.parse(body)
            except SyntaxError:
                continue
            plines, changed = body.split("\n"), False
            for imp in sorted((n for n in ast.walk(ptree) if isinstance(n, ast.ImportFrom)),
                              key=lambda n: -n.lineno):  # fmt: skip
                if self._absolute(path, imp) != src_mod:
                    continue
                moved = [a for a in imp.names if a.name == sym.name]
                if not moved:
                    continue
                if not self.writable(path):
                    raise EditError(f"Move not applied: {path} imports {sym.name} and is outside "
                                    "this task's scope.")  # fmt: skip
                importers_by_name.add(path)
                indent = plines[imp.lineno - 1][: imp.col_offset]
                others = [a for a in imp.names if a.name != sym.name]
                replacement = []
                if others:
                    replacement.append(indent + ast.unparse(ast.ImportFrom(
                        module=imp.module, names=others, level=imp.level)))
                if path != dest:
                    replacement.append(indent + ast.unparse(ast.ImportFrom(
                        module=dest_mod, names=moved, level=0)))
                plines[imp.lineno - 1: imp.end_lineno] = replacement
                changed = True
            if changed:
                new_texts[path] = "\n".join(plines)
                rewritten.append(path)
        attribute_users = sorted({self.graph.symbols[e.src].path for e in self.graph.inn.get(
            sym.id, []) if e.kind != "import" and e.src in self.graph.symbols
            and self.graph.symbols[e.src].path not in importers_by_name | {src}})  # fmt: skip
        reexport = src_uses or bool(attribute_users)
        if reexport and local_used:
            raise EditError(f"Move not applied: {dest} would import {', '.join(local_used)} from "
                            f"{src}, and {src} would import {sym.name} back (a cycle). Move "
                            "those dependencies too, or choose another destination.")  # fmt: skip
        if reexport:
            rtree = ast.parse(rest)
            last_import = max([n.end_lineno for n in rtree.body
                               if isinstance(n, (ast.Import, ast.ImportFrom))], default=0)
            rlines = rest.split("\n")
            rlines.insert(last_import, f"from {dest_mod} import {sym.name}  # moved")
            rest = "\n".join(rlines)
        rest = re.sub(r"\n{4,}", "\n\n\n", rest).rstrip("\n") + "\n"
        new_texts[src] = rest
        base = new_texts.get(dest, self.files.get(dest, ""))
        dtree = ast.parse(base) if base.strip() else ast.Module(body=[], type_ignores=[])
        bound = {(a.asname or a.name.split(".")[0]) for n in dtree.body
                 if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        imports = [i for i in dict.fromkeys(needed)
                   if not all((a.asname or a.name.split(".")[0]) in bound
                              for a in ast.parse(i).body[0].names)]  # fmt: skip
        dlines = base.split("\n") if base else []
        last = max([n.end_lineno for n in dtree.body
                    if isinstance(n, (ast.Import, ast.ImportFrom))], default=0)
        if not last and dtree.body and isinstance(dtree.body[0], ast.Expr) and isinstance(
                getattr(dtree.body[0], "value", None), ast.Constant):  # fmt: skip
            last = dtree.body[0].end_lineno  # after a module docstring
        dlines[last:last] = imports
        dest_text = "\n".join(dlines).rstrip("\n")
        dest_text = (dest_text + "\n\n\n" if dest_text else "") + block + "\n"
        new_texts[dest] = dest_text
        for path, body in new_texts.items():
            error = edits.syntax_error(path, body)
            if error:
                raise EditError(f"Move not applied: {path} would not parse ({error}).")
        olds = {path: self.files.get(path) for path in new_texts}
        self.files.update(new_texts)
        self.history.append(("*multi*", olds))
        self._graph = None
        out = {"moved": f"{sym.q}: {src} -> {dest}", "imports_added_to_destination": imports,
               "importers_rewritten": rewritten, "reexport_left_in_source": reexport}
        if attribute_users:
            out["attribute_users_kept_working_by_the_reexport"] = attribute_users
        found = self.diagnostics()
        if found:
            out["problems_introduced_by_your_changes"] = [d.render() for d in found[:8]]
        return out

    def undo(self):
        """Revert the most recent applied edit."""
        if not self.history:
            raise EditError("Nothing to undo.")
        path, old = self.history.pop()
        if path in ("*rename*", "*multi*"):
            for each, text in old.items():
                if text is None:
                    self.files.pop(each, None)
                else:
                    self.files[each] = text
            self._graph = None
            return {"reverted": "rename of " + ", ".join(sorted(old)),
                    "remaining_changes": sorted(self.changed())}
        if old is None:
            del self.files[path]
        else:
            self.files[path] = old
        self._graph = None
        return {"reverted": path, "remaining_changes": sorted(self.changed())}

    def reset(self):
        self.files, self.history, self._graph = dict(self.base), [], None

    # ---- results
    def changed(self) -> dict:
        """path -> current text of every file that differs from the base."""
        return {p: t for p, t in self.files.items() if self.base.get(p) != t}

    def diff(self, context=3):
        return edits.unified_diff({p: self.base[p] for p in self.changed() if p in self.base},
                                  self.changed(), context)  # fmt: skip

    def changed_lines(self):
        stat = edits.diff_stat({p: self.base[p] for p in self.changed() if p in self.base},
                               self.changed())  # fmt: skip
        return sum(a + r for a, r in stat.values())

    def delta(self):
        return delta(self.base_graph, self.graph)

    def impact(self):
        return impact(self.base_graph, self.graph)

    def diagnostics(self):
        """Consistency findings introduced by the session's changes (absent at the base),
        including new stub bodies in the changed files."""
        from .architecture import new_cycles
        from .impact import Diagnostic

        found = new_diagnostics(self.base_graph, self.graph) + new_stubs(
            self.base, self.files, self.changed())
        if any(p.endswith(".py") for p in self.changed()):  # an architectural constraint
            for cycle in new_cycles(self.base_graph, self.graph):
                found.append(Diagnostic("import-cycle", cycle[0], 0, "",
                                        f"the new dependency {cycle[0]} -> {cycle[1]} closes "
                                        "a cycle: " + " -> ".join(cycle)))  # fmt: skip
        return found

    # ---- checkpoints
    def snapshot(self) -> dict:
        return {"base_commit": self.base_commit, "changed": self.changed(), "deleted": []}

    def restore(self, snapshot: dict):
        if snapshot.get("base_commit") != self.base_commit:
            raise ValueError("checkpoint belongs to a different base commit")
        self.reset()
        for path, text in snapshot.get("changed", {}).items():
            if not safe_path(path):  # the session's own recorded state: scope was checked
                raise ValueError(f"Unsafe path in checkpoint: {path}")  # when it was made
            self.history.append((path, self.files.get(path)))
            self.files[path] = text
        self._graph = None

    def save(self, path: Path):
        from ..durable import atomic_json

        atomic_json(path, self.snapshot())

    @staticmethod
    def load_snapshot(path: Path):
        return json.loads(path.read_text())
