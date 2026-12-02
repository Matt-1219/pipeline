"""Read-only code navigation over a workspace, rendered for a model (ADR-044).

Three questions an engineer asks of an unfamiliar repository, answered from the code graph
instead of from a repository dump:

- ``search``: where is this defined, and where does this text occur?
- ``view``: show me this symbol (or these lines), with line numbers;
- ``references``: who uses this, and which tests reach it?

Every answer is bounded; a truncated answer says so and says how to narrow it.
"""

import re

from . import edits
from .codegraph import is_test_path
from .edits import EditError
from .workspace import Workspace

VIEW_LINES = 120  # default window of one view
SEARCH_HITS = 30


class Navigator:
    def __init__(self, workspace: Workspace):
        self.ws = workspace
        self.viewed = []  # symbol ids and paths shown (the session's discovery record)

    @property
    def graph(self):
        return self.ws.graph

    # ---- search
    def search(self, query: str, path: str = "") -> str:
        """Definitions whose name matches, then text occurrences, production code first."""
        query = (query or "").strip()
        if not query:
            raise EditError("Empty search query.")
        lines = []
        symbols = [s for s in self.graph.find(query) if s.kind != "module"]
        if not symbols and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", query):
            lowered = query.lower()
            symbols = sorted(
                (s for s in self.graph.symbols.values()
                 if s.q and lowered in s.name.lower() and s.kind != "variable"),
                key=lambda s: (is_test_path(s.path), len(s.name), s.path, s.line))[:12]
        if path:
            symbols = [s for s in symbols if s.path.startswith(path)]
        if symbols:
            lines.append("Definitions:")
            for s in symbols[:12]:
                doc = f"  # {s.doc}" if s.doc else ""
                lines.append(f"  {s.id}  (line {s.line})  {s.sig[:100]}{doc[:90]}")
            if len(symbols) > 12:
                lines.append(f"  ... {len(symbols) - 12} more definitions")
        named = sorted(f for f in self.ws.files
                       if (not path or f.startswith(path)) and query.lower() in f.lower())
        if named and ("/" in query or "." in query or not symbols):
            lines.append("Files:")
            lines += [f"  {f}" for f in named[:15]]
            if len(named) > 15:
                lines.append(f"  ... {len(named) - 15} more files")
        hits = []
        try:
            pattern = re.compile(re.escape(query))
        except re.error:  # pragma: no cover - escape cannot fail
            pattern = None
        for file in sorted(self.ws.files, key=lambda p: (is_test_path(p), p)):
            if path and not file.startswith(path):
                continue
            if not file.endswith((".py", ".md", ".toml", ".cfg", ".txt", ".json", ".yaml")):
                continue
            text = self.ws.files[file]
            if query not in text:
                continue
            for number, line in enumerate(text.split("\n"), start=1):
                if pattern.search(line):
                    hits.append((file, number, line.strip()[:150]))
        if hits:
            files = len({h[0] for h in hits})
            lines.append(f"Text occurrences ({len(hits)} in {files} file"
                         f"{'s' if files != 1 else ''}):")
            shown = hits[:SEARCH_HITS]
            lines += [f"  {f}:{n}: {t}" for f, n, t in shown]
            if len(hits) > len(shown):
                per_file = {}
                for f, _, _ in hits[len(shown):]:
                    per_file[f] = per_file.get(f, 0) + 1
                rest = ", ".join(f"{f} ({c})" for f, c in list(per_file.items())[:8])
                lines.append(f"  ... {len(hits) - len(shown)} more in: {rest}. Narrow with "
                             "the path argument.")
        if not lines:
            return (f"Nothing matches {query!r}. Search takes one identifier or an exact "
                    "piece of text, not a sentence.")
        return "\n".join(lines)

    # ---- view
    def view(self, target: str, start: int = 0, end: int = 0) -> str:
        """A symbol (by name) or a file (by path), numbered. A long class is shown as its
        outline; a long file window is truncated with the next range to ask for."""
        target = (target or "").strip()
        if target in self.ws.files:
            return self._view_file(target, start, end)
        if not start and not end:
            match = re.fullmatch(r"(.+?):(\d+)(?:-(\d+))?", target)
            if match and match.group(1) in self.ws.files:
                return self._view_file(match.group(1), int(match.group(2)),
                                       int(match.group(3) or 0))  # fmt: skip
        try:
            sym = self.ws.resolve(target)
        except EditError as exc:
            near = [p for p in self.ws.files if p.endswith("/" + target) or p == target]
            if near:
                return self._view_file(near[0], start, end)
            raise exc
        if sym.kind == "module":
            return self._view_file(sym.path, start, end)
        text = self.ws.read(sym.path)
        first, last = sym.first, sym.end
        self.viewed.append(sym.id)
        header = f"{sym.id}  ({sym.path} lines {first}-{last})"
        if start or end:
            return self._view_file(sym.path, start or first, end or last)
        if sym.kind == "class" and last - first + 1 > VIEW_LINES:
            outline = [f"{header}\nThe class is {last - first + 1} lines; its outline:"]
            line = text.split("\n")[sym.line - 1]
            outline.append(f"{sym.line:>5}| {line}")
            for child in self.graph.children(sym.id):
                if child.kind in ("method", "function", "class"):
                    doc = f"  # {child.doc}" if child.doc else ""
                    outline.append(f"{child.line:>5}|     {child.sig[:110]}{doc[:80]}")
            outline.append("View a method with view(\"" + sym.q + ".<method>\").")
            return "\n".join(outline)
        if last - first + 1 > VIEW_LINES * 2:
            last = first + VIEW_LINES * 2 - 1
            header += f"; showing {first}-{last}, ask for the rest with start/end"
        return header + "\n" + edits.numbered(text, first, last)

    def _view_file(self, path, start, end):
        text = self.ws.read(path)
        total = text.count("\n") + (0 if text.endswith("\n") or not text else 1)
        if not start and not end and total > VIEW_LINES and path.endswith(".py"):
            self.viewed.append(path)
            return (f"{path} ({total} lines). Outline (view a symbol by name, or lines with "
                    f"start/end):\n{self.graph.skeleton(path, 5000)}")
        start = max(1, start or 1)
        end = min(total, end or start + VIEW_LINES - 1)
        if end - start + 1 > VIEW_LINES * 2:
            end = start + VIEW_LINES * 2 - 1
        self.viewed.append(f"{path}:{start}-{end}")
        more = f"; next: start={end + 1}" if end < total else ""
        return f"{path} (lines {start}-{end} of {total}{more})\n" + edits.numbered(
            text, start, end)

    # ---- references
    def references(self, name: str) -> str:
        sym = self.ws.resolve(name)
        users = [e for e in self.graph.users(sym.id) if e.src != sym.id]
        production = [e for e in users if not is_test_path(self.graph.symbols[e.src].path)]
        tests = [e for e in users if is_test_path(self.graph.symbols[e.src].path)]
        lines = [f"{sym.id}  {sym.sig[:120]}"]

        def show(edges, limit):
            seen = set()
            for e in sorted(edges, key=lambda e: (-e.conf, e.src, e.line)):
                src = self.graph.symbols[e.src]
                key = (src.path, e.line)
                if key in seen:
                    continue
                seen.add(key)
                if len(seen) > limit:
                    sites = {(self.graph.symbols[x.src].path, x.line) for x in edges}
                    lines.append(f"  ... {len(sites) - limit} more")
                    break
                code = self.ws.files.get(src.path, "").split("\n")
                text = code[e.line - 1].strip()[:120] if 0 < e.line <= len(code) else ""
                sure = "" if e.conf >= 0.8 else "  (matched by name only)"
                lines.append(f"  {src.path}:{e.line} in {src.q or '<module>'} [{e.kind}]"
                             f"{sure}: {text}")

        if production:
            lines.append(f"Used in production code ({len(production)}):")
            show(production, 20)
        else:
            lines.append("No use in production code was found by static analysis.")
        if tests:
            lines.append(f"Used directly in tests ({len(tests)}):")
            show(tests, 8)
        reaching = [s for s, _ in self.graph.dependents([sym.id], 0.5, 6).items()
                    if s in self.graph.symbols and self.graph.symbols[s].is_test]  # fmt: skip
        files = sorted({s.split("::", 1)[0] for s in reaching})
        if files:
            lines.append(f"{len(reaching)} tests reach it, in: {', '.join(files[:8])}"
                         + (", ..." if len(files) > 8 else ""))
        uses = [e for e in self.graph.uses(sym.id, 0.8) if e.kind == "call"]
        callees = sorted({self.graph.symbols[e.dst].id for e in uses})
        if callees:
            lines.append("It calls: " + ", ".join(callees[:12])
                         + (", ..." if len(callees) > 12 else ""))
        return "\n".join(lines)

    def discovery(self, limit=12) -> str:
        """What this session inspected (the candidate's discovery record)."""
        unique = list(dict.fromkeys(self.viewed))
        return ", ".join(unique[:limit]) + (f" and {len(unique) - limit} more"
                                            if len(unique) > limit else "")
