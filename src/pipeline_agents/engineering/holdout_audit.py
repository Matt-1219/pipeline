"""Audit that the operator's hidden acceptance tests never reached a model (D145, read-only).

The hidden part of an objective's operator tests (after ``HIDDEN_MARKER``) is for evaluation
only: ``driver verify`` and the gate's operator-test comparison run it, no planner,
implementer, reviewer or adjudicator may see it. This audit checks what models were actually
shown: every session's task (``task.md``) and transcript (``events.jsonl``: prompts, tool
results, the model's own text) under ``inference/`` and ``plans/``. A hidden test leaks when
its name or one of its distinctive source lines (stripped, 25+ characters, not an import, and
not also in the visible part) occurs in what a model was *given* (a task, a tool result, a
nudge) before any model *wrote* it (transcript times; a task counts at its session's start).
A signature a model wrote first (a planner writing the same assertion from the
specification, later shown to implementers as a planned test) is reported as authored.

    python -m pipeline_agents.engineering.driver audit-holdout ROOT
"""

import ast
import json
from pathlib import Path

from ..context_pack import HIDDEN_MARKER

MIN_LINE = 25


def hidden_signatures(checks: str) -> dict:
    """{"names": [...], "lines": [...]} of the hidden part of operator checks."""
    visible, sep, hidden = (checks or "").partition(HIDDEN_MARKER)
    if not sep:
        return {"names": [], "lines": []}
    names = []
    try:
        for node in ast.walk(ast.parse(hidden)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    node.name.startswith("test")):  # fmt: skip
                names.append(node.name)
    except SyntaxError:
        pass
    seen_visible = {line.strip() for line in visible.splitlines()}
    lines = []
    for line in hidden.splitlines():
        text = line.strip()
        if len(text) < MIN_LINE or text in seen_visible or text.startswith(("import ", "from ")):
            continue
        if text.startswith(("def test", "#")):
            continue
        lines.append(text)
    visible_names = set()
    try:
        visible_names = {n.name for n in ast.walk(ast.parse(visible))
                         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    except SyntaxError:
        pass
    return {"names": [n for n in dict.fromkeys(names) if n not in visible_names],
            "lines": list(dict.fromkeys(lines))}


def model_facing_files(root: Path):
    for top in ("inference", "plans", "plans-retired"):  # D242: retired attempts too
        base = root / top
        if base.is_dir():
            yield from sorted(p for p in base.rglob("*") if p.name in ("task.md", "events.jsonl"))


def audit(root: Path) -> dict:
    """{objective: {"hidden_tests", "signatures", "files_checked", "leaks": [{file, names,
    lines}], "authored": [signatures some model wrote that also reached model inputs]}}"""
    from .driver import objectives

    obj = objectives(root)
    try:
        sigs, shown = {}, []
        for row in obj.db.execute("SELECT objective, checks FROM acceptance"):
            shown.append((row["checks"] or "").partition(HIDDEN_MARKER)[0])
            s = hidden_signatures(row["checks"])
            if s["names"] or s["lines"]:
                sigs[row["objective"]] = s
        shown += [r["description"] or "" for r in obj.db.execute(
            "SELECT description FROM objectives")]  # the operator's goal texts are given
    finally:
        obj.close()
    files = list(model_facing_files(root))
    given, written = [], []  # (time, file, text): what models were given, what they wrote
    for path in files:
        if path.suffix != ".jsonl":
            continue
        events = _events(path)
        start = min((e["t"] for e in events if "t" in e), default=0.0)
        task = path.parent / "task.md"
        if task.exists():
            given.append((start, task, task.read_text(errors="replace")))
        for e in events:
            t = float(e.get("t", start))
            if e.get("type") == "assistant":
                written.append((t, path, "\n".join(_walk(e))))
                continue
            # a tool event carries the model's own call (args, signature: output) and the
            # result it was given (input)
            mine = {k: e[k] for k in ("args", "signature") if k in e}
            if mine:
                written.append((t, path, "\n".join(_walk(mine))))
            rest = {k: v for k, v in e.items() if k not in mine}
            given.append((t, path, "\n".join(_walk(rest))))
    # lines the repository has, or a goal text or visible operator test has, are not leaks
    repository = _repository_text(root) + "\n" + "\n".join(shown)
    out = {}
    for objective, s in sigs.items():
        leaks, authored = {}, set()
        for sig in s["names"] + s["lines"]:
            # a test name matches as a whole identifier (2026-11-19: the hidden
            # test_r9_sample_case of one goal "leaked" into another goal's planning task
            # that showed its own visible test_r9_sample_case_m1); lines match as text
            has = _identifier_in if sig in s["names"] else _text_in
            if has(sig, repository):
                continue
            first_in = min(((t, f) for t, f, text in given if has(sig, text)), default=None)
            if first_in is None:
                continue
            first_out = min((t for t, _f, text in written if has(sig, text)), default=None)
            if first_out is not None and first_out <= first_in[0]:
                authored.add(sig)  # a model wrote it before any model was given it
                continue
            key = str(first_in[1].relative_to(root))
            entry = leaks.setdefault(key, {"file": key, "names": [], "lines": []})
            entry["names" if sig in s["names"] else "lines"].append(sig)
        out[objective] = {"hidden_tests": len(s["names"]), "signatures": len(s["lines"]),
                          "files_checked": len(files), "leaks": list(leaks.values()),
                          "authored": sorted(authored)[:20]}  # fmt: skip
    return out


def _events(path: Path) -> list:
    out = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            if "t" in event:
                try:
                    event["t"] = float(event["t"])
                except (TypeError, ValueError):
                    event.pop("t")
            out.append(event)
    return out


def _repository_text(root: Path) -> str:
    """The text of the run's source commit (the repository before any objective)."""
    from .driver import config, layout_of
    from .workspace import load_tree

    try:
        cfg = config(root)
        return "\n".join(load_tree(root / "repo.git", cfg["commit"], layout_of(cfg)).values())
    except (OSError, KeyError, RuntimeError, ValueError):
        return ""


def _walk(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk(v)


def _text_in(sig, text) -> bool:
    return sig in text


def _identifier_in(name, text) -> bool:
    import re

    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text) is not None
