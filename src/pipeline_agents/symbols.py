"""Framework-free Python symbol/import index and structural duplicate detection.

Uses the standard-library AST only. Structural duplicates are exact copies after
anonymizing parameters and locals; semantic re-implementations (a different
algorithm with the same behavior) are deliberately left to independent review.
"""

import ast
import hashlib
from dataclasses import dataclass

from .contracts import Finding

# Bodies smaller than this (e.g. `return helper(x)`) are delegation, not duplication.
MIN_DUPLICATE_NODES = 8


@dataclass(frozen=True)
class Symbol:
    path: str
    name: str
    kind: str
    signature: str
    line: int
    body_hash: str | None
    size: int


@dataclass(frozen=True)
class Import:
    path: str
    module: str
    name: str


class _Anonymize(ast.NodeTransformer):
    def __init__(self, local_names):
        self.mapping = {n: f"_v{i}" for i, n in enumerate(sorted(local_names))}

    def visit_Name(self, node):
        if node.id in self.mapping:
            return ast.copy_location(ast.Name(self.mapping[node.id], node.ctx), node)
        return node

    def visit_arg(self, node):
        if node.arg in self.mapping:
            node = ast.arg(self.mapping[node.arg], node.annotation)
        return node


def _locals(fn):
    names = {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


def _body_shape(fn):
    body = fn.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]  # docstrings do not change behavior
    size = sum(1 for b in body for n in ast.walk(b) if not isinstance(n, ast.expr_context))
    names = _locals(fn)
    module = ast.Module(
        body=[_Anonymize(names).visit(ast.parse(ast.unparse(b)).body[0]) for b in body],
        type_ignores=[],
    )
    args = _Anonymize(names).visit(ast.parse(f"def f({ast.unparse(fn.args)}): pass"))
    shape = ast.dump(args.body[0].args) + ast.dump(module)
    return hashlib.sha256(shape.encode()).hexdigest(), size


def index(files: dict[str, str]) -> tuple[list[Symbol], list[Import], list[str]]:
    """Index top-level definitions/imports. Unparseable files are reported, not guessed."""
    symbols, imports, errors = [], [], []
    for path, source in sorted(files.items()):
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            errors.append(f"{path}: {exc.msg} (line {exc.lineno})")
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body_hash, size = _body_shape(node)
                symbols.append(
                    Symbol(
                        path,
                        node.name,
                        "function",
                        f"{node.name}({ast.unparse(node.args)})",
                        node.lineno,
                        body_hash,
                        size,
                    )
                )
            elif isinstance(node, ast.ClassDef):
                bases = ", ".join(ast.unparse(b) for b in node.bases)
                symbols.append(
                    Symbol(path, node.name, "class", f"{node.name}({bases})", node.lineno, None, 0)
                )
            elif isinstance(node, ast.Import):
                imports.extend(Import(path, a.name, a.asname or a.name) for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = "." * node.level + (node.module or "")
                imports.extend(Import(path, module, a.name) for a in node.names)
    return symbols, imports, errors


def interfaces(files: dict[str, str]) -> tuple[str, ...]:
    """Compact public interface listing for worker/reviewer context."""
    symbols, _, _ = index(files)
    return tuple(f"{s.path}:{s.signature}" for s in symbols if not s.path.startswith("tests/"))


TWIN_SUFFIX = "_independent.py"  # cross-check twins: <impl>_independent.py


def twin_pair(a: str, b: str) -> bool:
    """True for an implementation and its designated independent twin. They exist to be
    independent near-duplicates for a differential cross-check, so the duplicate gate must
    not push one to reuse the other (hier-demo-5: T4 re-exported its twin, which made the
    cross-check compare a function with itself)."""
    return (a.endswith(".py") and a[:-3] + TWIN_SUFFIX == b) or \
        (b.endswith(".py") and b[:-3] + TWIN_SUFFIX == a)


def structural_duplicates(base: dict[str, str], changed: dict[str, str]) -> list[Finding]:
    """Changed non-test functions that copy a non-trivial function from another base file."""
    existing, _, _ = index({p: s for p, s in base.items() if p not in changed})
    by_hash = {}
    for s in existing:
        if s.body_hash and s.size >= MIN_DUPLICATE_NODES and not s.path.startswith("tests/"):
            by_hash.setdefault(s.body_hash, s)
    proposed, _, _ = index({p: s for p, s in changed.items() if not p.startswith("tests/")})
    findings = []
    for s in proposed:
        original = by_hash.get(s.body_hash) if s.size >= MIN_DUPLICATE_NODES else None
        if original and not twin_pair(s.path, original.path):
            findings.append(
                Finding(
                    "duplicate",
                    f"{s.path}:{s.name}",
                    "Structurally identical (parameters/locals renamed) to existing "
                    f"{original.path}:{original.name} at line {original.line}; reuse it "
                    "instead of copying the implementation.",
                )
            )
    return findings


def duplicates_from_index(entries, changed: dict[str, str]) -> list[Finding]:
    """``structural_duplicates`` against a precomputed repository index of
    (body_hash, path, name, line), so execution never needs the whole tree in memory."""
    by_hash = {}
    for digest, path, name, line in entries:
        if path not in changed:
            by_hash.setdefault(digest, (path, name, line))
    proposed, _, _ = index({p: s for p, s in changed.items() if not p.startswith("tests/")})
    findings = []
    for s in proposed:
        original = by_hash.get(s.body_hash) if s.size >= MIN_DUPLICATE_NODES else None
        if original and not twin_pair(s.path, original[0]):
            path, name, line = original
            findings.append(Finding("duplicate", f"{s.path}:{s.name}",
                                    "Structurally identical (parameters/locals renamed) to "
                                    f"existing {path}:{name} at line {line}; reuse it instead "
                                    "of copying the implementation."))  # fmt: skip
    return findings

