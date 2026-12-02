"""Where in the repository does a change request point? (ADR-044)

Deterministic localization: no model call. Four kinds of evidence are combined into one
ranking of production symbols:

1. **Mentions.** Identifiers and paths in the request that name a symbol or a file.
2. **Traceback frames.** ``File "x.py", line N, in f`` lines of a failing run, mapped to the
   symbols that contain those lines (frames in production code count most).
3. **Lexical relevance.** BM25 of the request against each symbol's name, signature,
   docstring and body identifiers (split into sub-words).
4. **Test reach.** Production symbols a failing test exercises, weighted by call distance.

The direct evidence then seeds a personalized PageRank over the reference graph, which
spreads relevance to closely connected code (a helper called only by the mentioned function).

This is the structure of Agentless' localization (files, then symbols, then edit locations)
with the model calls replaced by graph evidence; the ranking is a starting point shown to
the engineer with its reasons, never a restriction on what it may read.
"""

import math
import re
from dataclasses import dataclass, field

from .codegraph import CodeGraph, is_test_path, sid

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_FRAME = re.compile(r'File "([^"]+)", line (\d+)(?:, in (\S+))?')
_PYTEST_FRAME = re.compile(r"^([\w./-]+\.py):(\d+): (?:in (\S+)|\w+)", re.M)
_PATH = re.compile(r"[\w./-]+\.py")
STOP = frozenset(
    "the and for with from that this return returns def import none true false self not int "
    "float str list dict tuple function method class test tests value values use using must "
    "should file files path paths when then than into per all any are was were has have had "
    "does did but its can could would will shall may might been being each only also raise "
    "raises error errors fail fails failed failing line lines code call calls called".split()
)


def subwords(identifier: str) -> list[str]:
    """``ContextTooLarge`` and ``build_package`` as lowercase sub-words."""
    out = []
    for part in identifier.split("_"):
        out += [m.group(0).lower() for m in _CAMEL.finditer(part)]
    return [w for w in out if len(w) > 1]


def terms(text: str) -> list[str]:
    """Search terms of free text: whole identifiers and their sub-words, without stop words."""
    out = []
    for word in _WORD.findall(text or ""):
        lowered = word.lower()
        parts = subwords(word)
        if len(parts) > 1 and lowered not in STOP:
            out.append(lowered)
        out += [p for p in parts if p not in STOP and len(p) > 2]
    return out


@dataclass
class Location:
    id: str
    score: float
    reasons: list = field(default_factory=list)

    @property
    def path(self):
        return self.id.split("::", 1)[0]


def trace_frames(text: str, known_paths) -> list[tuple[str, int]]:
    """(repository path, line) for each traceback frame that lies in the repository, in the
    order printed (outermost first). Container prefixes such as ``/workspace/`` are removed
    by matching the longest known path suffix."""
    frames = []
    for pattern in (_FRAME, _PYTEST_FRAME):
        for match in pattern.finditer(text or ""):
            raw, line = match.group(1), int(match.group(2))
            parts = raw.replace("\\", "/").split("/")
            for i in range(len(parts)):
                candidate = "/".join(parts[i:])
                if candidate in known_paths:
                    frames.append((candidate, line))
                    break
    return frames


class Localizer:
    def __init__(self, graph: CodeGraph, files: dict):
        self.graph, self.files = graph, files
        self._docs = None

    def _documents(self):
        """Term frequencies per production symbol (functions, methods, classes)."""
        if self._docs is not None:
            return self._docs
        docs, df = {}, {}
        for sym in self.graph.symbols.values():
            if sym.kind not in ("function", "method", "class") or is_test_path(sym.path):
                continue
            lines = self.files.get(sym.path, "").split("\n")[sym.first - 1 : sym.end]
            tf = {}
            for term in terms(sym.q.replace(".", " ")):
                tf[term] = tf.get(term, 0) + 4.0  # the name matters most
            for term in terms(sym.sig + " " + sym.doc):
                tf[term] = tf.get(term, 0) + 2.0
            for term in terms("\n".join(lines[:120])):
                tf[term] = tf.get(term, 0) + 1.0
            docs[sym.id] = (tf, sum(tf.values()))
            for term in tf:
                df[term] = df.get(term, 0) + 1
        average = sum(n for _, n in docs.values()) / max(1, len(docs))
        self._docs = (docs, df, average)
        return self._docs

    def lexical(self, text: str, k=40) -> dict[str, float]:
        docs, df, average = self._documents()
        query = {}
        for term in terms(text):
            query[term] = query.get(term, 0) + 1
        n = len(docs)
        scores = {}
        for term in query:
            if term not in df:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            for symbol, (tf, length) in docs.items():
                f = tf.get(term)
                if f:
                    scores[symbol] = scores.get(symbol, 0.0) + idf * f * 2.2 / (
                        f + 1.2 * (0.25 + 0.75 * length / average))
        top = sorted(scores.items(), key=lambda x: -x[1])[:k]
        best = top[0][1] if top else 1.0
        return {s: v / best for s, v in top}

    def mentions(self, text: str) -> dict[str, float]:
        """Symbols and files the text names outright."""
        out = {}
        for path in set(_PATH.findall(text or "")):
            for known in self.graph.facts:
                if known == path or known.endswith("/" + path):
                    out[sid(known)] = 1.0
        seen = set()
        for word in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*[A-Za-z0-9_]", text or ""):
            if word in seen or word.lower() in STOP or len(word) < 4:
                continue
            seen.add(word)
            distinctive = "_" in word or "." in word or (word != word.lower()
                                                         and word != word.upper()
                                                         and not word.istitle())
            hits = [s for s in self.graph.find(word) if not is_test_path(s.path)]
            if not hits or len(hits) > 3:
                continue
            if not distinctive and not word.istitle():
                continue  # a plain lowercase word that happens to be a symbol name
            weight = (1.0 if distinctive else 0.5) / len(hits)
            for s in hits:
                out[s.id] = max(out.get(s.id, 0.0), weight)
        return out

    def frames(self, trace: str) -> dict[str, float]:
        out = {}
        frames = trace_frames(trace, self.graph.facts)
        for position, (path, line) in enumerate(frames):
            sym = self.graph.enclosing(path, line)
            if sym is None:
                continue
            depth = (position + 1) / len(frames)  # the innermost frame is nearest the fault
            weight = (0.25 if is_test_path(path) else 1.0) * (0.5 + 0.5 * depth)
            out[sym.id] = max(out.get(sym.id, 0.0), weight)
        return out

    def reach(self, failing_tests) -> dict[str, float]:
        """Production symbols the failing tests exercise, nearer ones weighted higher."""
        out = {}
        ids = []
        for name in failing_tests:
            path, _, rest = name.partition("::")
            q = rest.replace("::", ".")
            if sid(path, q) in self.graph.symbols:
                ids.append(sid(path, q))
            elif sid(path) in self.graph.symbols and not rest:
                ids += [s.id for s in self.graph.tests() if s.path == path]
        if not ids:
            return out
        # a symbol every test in the module exercises says little about which test failed
        for node, distance in self.graph.dependencies(ids, 0.5, 4).items():
            sym = self.graph.symbols[node]
            if distance and not is_test_path(sym.path) and sym.kind != "module":
                out[node] = 1.0 / distance
        return out

    def rank(self, issue: str, failing_tests=(), trace: str = "", k=12) -> list[Location]:
        evidence = (
            ("named in the request", self.mentions(issue), 3.0),
            ("in the failure traceback", self.frames(trace), 3.0),
            ("exercised by a failing test", self.reach(failing_tests), 1.5),
            ("text matches the request", self.lexical(issue + "\n" + trace[-1500:]), 1.0),
        )
        direct, reasons = {}, {}
        for reason, scores, weight in evidence:
            for symbol, value in scores.items():
                direct[symbol] = direct.get(symbol, 0.0) + weight * value
                reasons.setdefault(symbol, []).append(reason)
        if not direct:
            return []
        spread = self.graph.pagerank(direct, damping=0.5, iterations=20)
        peak_direct = max(direct.values())
        peak_spread = max(spread.values()) or 1.0
        combined = {}
        for symbol in set(direct) | {s for s, v in spread.items() if v > 0.02 * peak_spread}:
            sym = self.graph.symbols.get(symbol)
            if sym is None or sym.kind == "module" and symbol not in direct:
                continue
            if is_test_path(sym.path):
                continue
            combined[symbol] = (0.7 * direct.get(symbol, 0.0) / peak_direct
                                + 0.3 * spread.get(symbol, 0.0) / peak_spread)
        ranked = sorted(combined.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [Location(s, round(v, 4), reasons.get(s, ["closely connected to the above"]))
                for s, v in ranked]  # fmt: skip

    def files_ranked(self, locations, k=6) -> list[tuple[str, float]]:
        totals = {}
        for loc in locations:
            totals[loc.path] = totals.get(loc.path, 0.0) + loc.score
        return sorted(totals.items(), key=lambda x: (-x[1], x[0]))[:k]

    def scope_files(self, locations, n=3, anchors=3) -> list[str]:
        """The ``n`` files a task may change: the files ranked by summed score
        (``files_ranked``), with the files of the ``anchors`` best-ranked symbols always
        included (each replaces the lowest-ranked file that is not itself an anchor).

        Summing favours large files with many weak matches over a small file with one
        strong one: 2026-11-15, repair-04's defect (``operations.decrement``, symbol rank 3)
        was in file rank 5, out of its three-file scope, and the worker could only patch
        around it from another module (rejected by review; blocked). On the 68 recorded
        repair tasks the anchored rule has the defective file in scope 68 times (sum: 67)
        with the same 61 at rank 1."""
        ranked = [p for p, _ in self.files_ranked(locations, k=max(12, n))]
        anchor = list(dict.fromkeys(loc.path for loc in locations[:anchors]))[:n]
        scope = ranked[:n]
        for need in anchor:
            if need in scope:
                continue
            spare = [p for p in scope if p not in anchor]
            if len(scope) < n:
                scope.append(need)
            elif spare:
                scope[scope.index(spare[-1])] = need
        return scope + [p for p in ranked if p not in scope]

    def render(self, locations, limit=10) -> str:
        """The ranking as shown to an engineer: location, signature, why."""
        lines = []
        for loc in locations[:limit]:
            sym = self.graph.symbols[loc.id]
            where = f"{sym.path}:{sym.line}"
            what = sym.sig if sym.kind != "module" else "(module)"
            lines.append(f"- {loc.id}  [{where}]  {what[:110]}\n    why: "
                         + "; ".join(dict.fromkeys(loc.reasons)))  # fmt: skip
        return "\n".join(lines)
