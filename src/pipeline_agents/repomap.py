"""Durable repository map for hierarchical context selection (ADR-025).

For each commit the map lists every tracked file with its blob id and size. Python blobs
are analyzed once and cached by blob id. The analysis records:
- the public interface: functions, classes with public methods, module constants;
- every import, including function-level imports and literal
  ``importlib.import_module`` calls;
- the first docstring line;
- structural body hashes, for duplicate detection.

Building the map for a new commit re-analyzes only changed blobs, so its cost follows the
change, not the size of the repository. Context packages are selected from this map, and
prompts never contain a repository dump. Nothing here imports an agent framework.
"""

import ast
import io
import json
import os
import re
import subprocess
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import apsw

from .symbols import MIN_DUPLICATE_NODES, _body_shape

ANALYZER_VERSION = "1"
_WORD = re.compile(r"[a-z][a-z0-9]{2,}")
# Words that carry no relevance (task boilerplate and Python keywords).
_STOP = {"the", "and", "for", "with", "from", "that", "this", "return", "returns", "def",
         "import", "none", "true", "false", "self", "not", "int", "float", "str", "list",
         "dict", "tuple", "implement", "module", "function", "fixture", "test", "tests",
         "value", "values", "use", "using", "must", "should", "file", "files", "path", "paths",
         "task", "bounded", "assignment", "scope", "purpose", "inputs", "outputs", "interfaces",
         "dependencies", "acceptance", "failure", "conditions", "reporting", "escalation",
         "change", "architecture", "expand", "pass", "raise", "raises", "error", "errors",
         "class", "only", "each", "all", "any", "are", "than", "into", "per"}
SOURCE_ROOTS = ("", "src/", "lib/")
SCHEMA = """
CREATE TABLE IF NOT EXISTS blobs(sha TEXT PRIMARY KEY, analyzer TEXT NOT NULL,
 analysis TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS maps(commit_id TEXT PRIMARY KEY, built REAL NOT NULL,
 seconds REAL NOT NULL, files INTEGER NOT NULL, python INTEGER NOT NULL,
 lines INTEGER NOT NULL, analyzed INTEGER NOT NULL, entries TEXT NOT NULL);
"""


def _git(repo, *args, data=None, text=True):
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null")
    result = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-C", str(repo), *args],
        input=data, capture_output=True, timeout=600, env=env, text=text,
    )  # fmt: skip
    if result.returncode:
        err = result.stderr if text else result.stderr.decode(errors="replace")
        raise RuntimeError(err.strip())
    return result.stdout


def cat_blobs(repo: Path, shas) -> dict[str, bytes]:
    """Read many blobs through one ``git cat-file --batch`` process."""
    shas = list(dict.fromkeys(shas))
    if not shas:
        return {}
    out = _git(repo, "cat-file", "--batch", data=("\n".join(shas) + "\n").encode(), text=False)
    blobs, pos = {}, 0
    for sha in shas:
        end = out.index(b"\n", pos)
        header = out[pos:end].split()
        if len(header) < 3 or header[1] != b"blob":
            raise RuntimeError(f"not a blob: {sha}")
        size = int(header[2])
        blobs[sha] = out[end + 1 : end + 1 + size]
        pos = end + 1 + size + 1
    return blobs


def archive(repo: Path, commit: str, target: Path) -> None:
    """Materialize a commit's tree for execution (never for a prompt)."""
    data = _git(repo, "archive", "--format=tar", commit, text=False)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(target, filter="data")


def _signature(node):
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {node.name}({ast.unparse(node.args)}){returns}"


def _literal_import(node):
    f = node.func
    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
    if name in ("import_module", "__import__") and node.args:
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
    return None


def analyze(source: str) -> dict:
    """Interface, imports and duplicate hashes of one Python source (stdlib AST only)."""
    lines = source.count("\n") + (0 if source.endswith("\n") or not source else 1)
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"lines": lines, "error": f"{exc.msg} (line {exc.lineno})", "doc": "",
                "symbols": [], "imports": []}  # fmt: skip
    doc = (ast.get_docstring(tree) or "").strip().splitlines()
    symbols = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            try:
                digest, size = _body_shape(node)
            except Exception:  # unusual syntax: no duplicate hash, interface still recorded
                digest, size = None, 0
            symbols.append({"name": node.name, "kind": "function", "signature": _signature(node),
                            "line": node.lineno, "end": node.end_lineno, "hash": digest,
                            "size": size})  # fmt: skip
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            methods = [
                _signature(m)
                for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                and (not m.name.startswith("_") or m.name == "__init__")
            ]
            symbols.append({"name": node.name, "kind": "class",
                            "signature": f"class {node.name}({bases})", "methods": methods,
                            "line": node.lineno, "end": node.end_lineno})  # fmt: skip
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id.isupper() and node.value is not None:
                    value = ast.unparse(node.value)
                    value = value if len(value) <= 120 else value[:117] + "..."
                    symbols.append({"name": t.id, "kind": "constant",
                                    "signature": f"{t.id} = {value}", "line": node.lineno,
                                    "end": node.end_lineno})  # fmt: skip
    imports = []
    for node in ast.walk(tree):  # anywhere in the module, including inside functions
        if isinstance(node, ast.Import):
            imports.extend({"module": a.name, "names": [], "level": 0} for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append({"module": node.module or "", "level": node.level,
                            "names": [a.name for a in node.names]})  # fmt: skip
        elif isinstance(node, ast.Call):
            literal = _literal_import(node)
            if literal:
                imports.append({"module": literal, "names": [], "level": 0, "dynamic": True})
    return {"lines": lines, "doc": doc[0][:160] if doc else "", "symbols": symbols,
            "imports": imports}  # fmt: skip


def module_names(path: str) -> list[str]:
    if not path.endswith(".py"):
        return []
    names = []
    for root in SOURCE_ROOTS:
        if root and not path.startswith(root):
            continue
        parts = list(PurePosixPath(path[len(root) :]).with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        if parts and all(p.isidentifier() for p in parts):
            names.append(".".join(parts))
    return names


@dataclass
class MapSnapshot:
    repo: Path
    commit: str
    entries: dict  # path -> [blob sha, size]
    analysis: dict  # python path -> analysis
    stats: dict
    _modules: dict = field(default_factory=dict)
    _deps: dict = field(default_factory=dict)
    _importers: dict | None = None
    _text: dict = field(default_factory=dict)
    _words: dict | None = None

    @classmethod
    def from_files(cls, files: dict, commit="in-memory"):
        """Snapshot of uncommitted files (plan references); content is held in memory."""
        import hashlib

        entries = {p: [hashlib.sha1(t.encode()).hexdigest(), len(t.encode())]
                   for p, t in files.items()}  # fmt: skip
        analysis = {p: analyze(t) for p, t in files.items() if p.endswith(".py")}
        stats = {"files": len(entries), "python": len(analysis),
                 "lines": sum(a["lines"] for a in analysis.values()), "analyzed": len(analysis),
                 "seconds": 0.0}  # fmt: skip
        snap = cls(None, commit, entries, analysis, stats)
        snap._text = dict(files)
        return snap

    def __post_init__(self):
        for path in sorted(self.analysis):
            for name in module_names(path):
                self._modules.setdefault(name, path)

    # ---------------------------------------------------------------- dependency graph
    def module_path(self, name):
        return self._modules.get(name)

    def resolve(self, importer: str, imp: dict) -> set[str]:
        """Repository paths an import statement executes (packages' __init__ included)."""
        if imp["level"]:
            parts = list(PurePosixPath(importer).with_suffix("").parts)
            names = module_names(importer)
            package = names[0].split(".") if names else parts
            if not importer.endswith("__init__.py"):
                package = package[:-1]
            if imp["level"] > 1:
                package = package[: len(package) - (imp["level"] - 1)]
            base = ".".join(package + ([imp["module"]] if imp["module"] else []))
        else:
            base = imp["module"]
        found = set()
        if base:
            parts = base.split(".")
            for i in range(1, len(parts) + 1):  # importing a.b.c runs a, a.b and a.b.c
                p = self._modules.get(".".join(parts[:i]))
                if p:
                    found.add(p)
        for n in imp["names"]:
            p = self._modules.get(f"{base}.{n}" if base else n)
            if p:
                found.add(p)
        found.discard(importer)
        return found

    def deps(self, path: str) -> set[str]:
        """Modules executed when ``path`` is imported: its imports and its ancestor
        packages' ``__init__.py`` (Python runs those for any module beneath them)."""
        if path not in self._deps:
            a = self.analysis.get(path) or {"imports": []}
            out = set()
            for imp in a["imports"]:
                out |= self.resolve(path, imp)
            parts = PurePosixPath(path).parts[:-1]
            for i in range(1, len(parts) + 1):
                init = "/".join(parts[:i]) + "/__init__.py"
                if init in self.analysis and init != path:
                    out.add(init)
            self._deps[path] = out
        return self._deps[path]

    def source_deps(self, path: str, source: str) -> set[str]:
        """Dependencies of text that is not (yet) on this commit: checks, candidates."""
        out = set()
        for imp in analyze(source)["imports"]:
            out |= self.resolve(path, imp)
        return out

    def importers(self, path: str) -> set[str]:
        if self._importers is None:
            rev = {}
            for p in self.analysis:
                for d in self.deps(p):
                    rev.setdefault(d, set()).add(p)
            self._importers = rev
        return set(self._importers.get(path, ()))

    def closure(self, roots) -> dict[str, int]:
        """Complete transitive repository dependencies of ``roots`` with their distance
        (1 = direct). Unbounded by design: a depth cap would silently drop modules; size is
        controlled later by explicit, recorded degradation to interfaces."""
        seen, frontier, depth = {}, set(roots), 0
        while frontier:
            depth += 1
            nxt = set()
            for p in frontier:
                for d in self.deps(p):
                    if d not in seen and d not in roots:
                        seen[d] = depth
                        nxt.add(d)
            frontier = nxt
        return seen

    # ---------------------------------------------------------------- content
    def exists(self, path):
        return path in self.entries

    def read(self, paths) -> dict[str, str]:
        missing = [p for p in paths if p not in self._text and p in self.entries]
        blobs = cat_blobs(self.repo, [self.entries[p][0] for p in missing])
        for p in missing:
            self._text[p] = blobs[self.entries[p][0]].decode("utf-8", errors="replace")
        return {p: self._text[p] for p in paths if p in self._text}

    def interface(self, path: str) -> list[str]:
        a = self.analysis.get(path)
        if not a:
            return []
        out = []
        for s in a["symbols"]:
            if s["name"].startswith("_") and s["kind"] != "constant":
                continue
            out.append(f"{path}:{s['signature']}")
            out.extend(f"{path}:{s['name']}.{m[4:] if m.startswith('def ') else m}"
                       for m in s.get("methods", ()))  # fmt: skip
        return out

    def symbol_source(self, path: str, name: str) -> str | None:
        a = self.analysis.get(path)
        for s in (a or {}).get("symbols", ()):
            if s["name"] == name:
                lines = self.read([path])[path].splitlines()
                return "\n".join(lines[s["line"] - 1 : s["end"]])
        return None

    def duplicate_index(self) -> list[tuple]:
        return [
            (s["hash"], p, s["name"], s["line"])
            for p, a in self.analysis.items()
            if not p.startswith("tests/") and "/tests/" not in p
            for s in a["symbols"]
            if s.get("hash") and s.get("size", 0) >= MIN_DUPLICATE_NODES
        ]

    # ---------------------------------------------------------------- overview
    def module_listing(self, dirs, max_bytes, first=()) -> list[str]:
        """Python modules directly in `dirs`, one line each with their public names (an
        Agentless-style structure view, D50): the paths in `first` (relevance order) lead,
        the rest follow alphabetically; truncation is stated, never silent."""
        dirs = sorted({str(d).strip("/") for d in dirs if str(d).strip("/")})
        paths = sorted(p for p in self.entries
                       if p.endswith(".py") and str(PurePosixPath(p).parent) in dirs)  # fmt: skip
        lead = [p for p in dict.fromkeys(first) if p in set(paths)]
        order = lead + [p for p in paths if p not in set(lead)]
        rows, used = [], 0
        for i, p in enumerate(order):
            names = [s["name"] for s in self.analysis.get(p, {}).get("symbols", ())
                     if s["kind"] != "constant" and not s["name"].startswith("_")]  # fmt: skip
            row = f"{p}: {', '.join(names)}" if names else p
            row = row if len(row) <= 160 else row[:157] + "..."
            if used + len(row) + 1 > max_bytes - 80:
                rows.append(f"... {len(order) - i} more modules in "
                            f"{', '.join(d + '/' for d in dirs)} not listed")  # fmt: skip
                break
            rows.append(row)
            used += len(row) + 1
        return rows

    def outline(self, max_bytes=2000) -> str:
        """Directory-level summary (modules and lines per directory), bounded explicitly."""
        dirs = {}
        for p in self.entries:
            d = str(PurePosixPath(p).parent)
            e = dirs.setdefault(d, [0, 0, 0])
            e[0] += 1
            if p in self.analysis:
                e[1] += 1
                e[2] += self.analysis[p]["lines"]
        rows, used = [], 0
        ranked = sorted(dirs.items(), key=lambda kv: (-kv[1][2], kv[0]))
        for i, (d, (files, py, lines)) in enumerate(ranked):
            row = f"{d}/: {files} files, {py} python, {lines} lines"
            if used + len(row) + 1 > max_bytes - 60:
                rows.append(f"... {len(ranked) - i} more directories (use list_paths)")
                break
            rows.append(row)
            used += len(row) + 1
        return "\n".join(rows)

    def search(self, text: str, k=10, exclude=()) -> list[tuple[str, int]]:
        """Lexical relevance of modules to a task text: path parts, symbols, docstring."""
        terms = set(_WORD.findall(text.lower())) - _STOP
        if self._words is None:
            self._words = {}
            for p, a in self.analysis.items():
                text_of = [p, a.get("doc", "")] + [x["name"] for x in a["symbols"]]
                self._words[p] = set(_WORD.findall(" ".join(text_of).lower().replace("_", " ")))
        scored = []
        for p, words in self._words.items():
            if p in exclude:
                continue
            score = len(terms & words)
            if score:
                scored.append((p, score))
        return sorted(scored, key=lambda x: (-x[1], x[0]))[:k]


class RepoMap:
    """Content-addressed analysis cache plus one durable map record per commit."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = apsw.Connection(str(path))
        self.db.set_busy_timeout(10000)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(SCHEMA)
        self._snapshots = {}

    def close(self):
        self.db.close()

    def build(self, repo: Path, commit: str) -> MapSnapshot:
        commit = _git(repo, "rev-parse", commit).strip()
        if commit in self._snapshots:
            return self._snapshots[commit]
        started = time.monotonic()
        entries = {}
        for rec in _git(repo, "ls-tree", "-r", "-l", "-z", commit).split("\0"):
            if not rec:
                continue
            meta, path = rec.split("\t", 1)
            mode, kind, sha, size = meta.split()
            if kind == "blob" and mode in ("100644", "100755"):
                entries[path] = [sha, int(size)]
        py = {p: e[0] for p, e in entries.items() if p.endswith(".py")}
        cached = {}
        shas = list(set(py.values()))
        for i in range(0, len(shas), 500):
            chunk = shas[i : i + 500]
            q = "SELECT sha, analysis FROM blobs WHERE analyzer=? AND sha IN (%s)" % ",".join(
                "?" * len(chunk)
            )
            for sha, analysis in self.db.execute(q, (ANALYZER_VERSION, *chunk)):
                cached[sha] = json.loads(analysis)
        todo = [s for s in shas if s not in cached]
        fresh = {}
        for i in range(0, len(todo), 2000):
            for sha, data in cat_blobs(repo, todo[i : i + 2000]).items():
                fresh[sha] = analyze(data.decode("utf-8", errors="replace"))
        with self.db:
            for sha, a in fresh.items():
                self.db.execute("INSERT OR REPLACE INTO blobs VALUES(?,?,?)",
                                (sha, ANALYZER_VERSION, json.dumps(a)))  # fmt: skip
        cached.update(fresh)
        analysis = {p: cached[s] for p, s in py.items()}
        stats = {
            "files": len(entries),
            "python": len(py),
            "lines": sum(a["lines"] for a in analysis.values()),
            "analyzed": len(fresh),
            "seconds": round(time.monotonic() - started, 3),
        }
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO maps VALUES(?,?,?,?,?,?,?,?)",
                (commit, time.time(), stats["seconds"], stats["files"], stats["python"],
                 stats["lines"], stats["analyzed"], json.dumps(entries)),
            )  # fmt: skip
        snap = MapSnapshot(Path(repo), commit, entries, analysis, stats)
        self._snapshots = {commit: snap}  # keep one: snapshots can be large
        return snap
