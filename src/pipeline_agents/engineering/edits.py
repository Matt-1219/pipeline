"""Edit protocol for changing existing files (ADR-044).

The original worker contract is "send complete changed files": right for a new 70-line
module, unusable for a small model changing three lines of a 900-line file. Here a change is
a list of small operations against the current text:

- ``replace_block``: replace one exact, unique block of text (search/replace);
- ``replace_span``: replace a line range (used for whole-symbol replacement);
- ``insert_at``: insert text before a line.

Matching is strict by design. The ladder is: exact text; then the same lines ignoring
trailing whitespace; then the same lines under one uniform indentation offset (models often
drop or shift leading whitespace consistently; the replacement is shifted by the same
offset). There is no fuzzy application: a block that does not match is refused with the
closest region of the file, so the model corrects its own edit instead of the platform
guessing where a change was meant to go (Aider's edit-block matcher makes the same choice:
its edit-distance fallback is disabled). An ambiguous block (several matches) is refused
with the matching line numbers.

Every operation returns the new text; nothing is written anywhere. ``syntax_error`` is the
gate the workspace applies after each edit (SWE-agent's lint-guarded edit: an edit that
breaks parsing is not applied).
"""

import ast
import difflib
from dataclasses import dataclass


class EditError(Exception):
    """An edit that was not applied. The message is written for the editing model."""


@dataclass(frozen=True)
class Applied:
    text: str
    first_line: int  # 1-based first line of the replaced region in the old text
    old_lines: int
    new_lines: int
    how: str  # exact, trailing-whitespace, indentation


def _lines(text):
    return text.split("\n")


def _indent(line):
    return len(line) - len(line.lstrip(" \t"))


def _strip_outer_blank(lines):
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return lines[start:end]


def numbered(text, first=1, last=None, width=None):
    """``text`` with line numbers, for showing a region to a model."""
    lines = _lines(text)
    if lines and lines[-1] == "":
        lines = lines[:-1]
    last = len(lines) if last is None else min(last, len(lines))
    first = max(1, first)
    width = width or len(str(last))
    return "\n".join(f"{i:>{width}}| {lines[i - 1]}" for i in range(first, last + 1))


def _closest(lines, wanted, context=2):
    """The window of ``lines`` most similar to ``wanted`` (1-based first line, ratio)."""
    wanted = [w.strip() for w in wanted if w.strip()]
    if not wanted or not lines:
        return None
    stripped = [x.strip() for x in lines]
    anchor = max(wanted, key=len)
    scored = sorted(((difflib.SequenceMatcher(None, s, anchor).ratio(), i)
                     for i, s in enumerate(stripped) if s), reverse=True)[:8]  # fmt: skip
    best = (0.0, 0)
    offset = wanted.index(anchor)
    for _, i in scored:
        start = max(0, i - offset)
        window = [s for s in stripped[start : start + len(wanted) + 2] if s]
        ratio = difflib.SequenceMatcher(None, "\n".join(window), "\n".join(wanted)).ratio()
        if ratio > best[0]:
            best = (ratio, start)
    if best[0] < 0.3:
        return None
    start = max(0, best[1] - context)
    end = min(len(lines), best[1] + len(wanted) + context)
    return start + 1, end, best[0]


def _match_positions(haystack, needle, key):
    n = len(needle)
    wanted = [key(x) for x in needle]
    keyed = [key(x) for x in haystack]
    return [i for i in range(len(haystack) - n + 1) if keyed[i : i + n] == wanted]


def _uniform_offset(haystack, needle):
    """Positions where ``needle`` matches under one indentation offset: (index, prefix
    to add, or negative count to remove)."""
    n = len(needle)
    content = [x.lstrip(" \t") for x in needle]
    stripped = [x.lstrip(" \t") for x in haystack]
    out = []
    for i in range(len(haystack) - n + 1):
        if stripped[i : i + n] != content:
            continue
        shifts = {_indent(haystack[i + k]) - _indent(needle[k])
                  for k in range(n) if needle[k].strip()}  # fmt: skip
        if len(shifts) != 1:
            continue
        shift = shifts.pop()
        sample = next(haystack[i + k] for k in range(n) if needle[k].strip())
        unit = "\t" if sample[:1] == "\t" else " "
        out.append((i, shift, unit))
    return out


def _shift(lines, shift, unit):
    if shift == 0:
        return list(lines)
    out = []
    for line in lines:
        if not line.strip():
            out.append(line)
        elif shift > 0:
            out.append(unit * shift + line)
        else:
            out.append(line[min(-shift, _indent(line)):])
    return out


def replace_block(text: str, search: str, replace: str, occurrence=None) -> Applied:
    """Replace the single occurrence of ``search`` in ``text`` with ``replace``.
    With ``occurrence`` (an int >= 1) replace only the n-th exact occurrence.
    """
    if not search.strip():
        raise EditError("The text to replace is empty. To add code use insert, or include "
                        "the neighbouring lines that anchor the change.")  # fmt: skip
    if occurrence is not None and (not isinstance(occurrence, int) or isinstance(occurrence, bool)):
        raise EditError("occurrence must be an int >= 1 (bool is not accepted) or None.")
    if search == replace:
        raise EditError("The replacement is identical to the text it replaces: no change.")
    count = text.count(search)
    if occurrence is not None:
        if count < occurrence:
            raise EditError(f"The text to replace occurs {count} times, fewer than the "
                            f"requested occurrence {occurrence}.")  # fmt: skip
        at = -1
        for _ in range(occurrence):
            at = text.find(search, at + 1)
            if at == -1:
                break
        if at == -1:
            raise EditError(f"The text to replace occurs {count} times, fewer than the "
                            f"requested occurrence {occurrence}.")  # fmt: skip
        first = text.count("\n", 0, at) + 1
        new = text[:at] + replace + text[at + len(search):]
        return Applied(new, first, search.count("\n") + 1, replace.count("\n") + 1, "exact")
    if count == 1:
        at = text.index(search)
        first = text.count("\n", 0, at) + 1
        new = text[:at] + replace + text[at + len(search):]
        return Applied(new, first, search.count("\n") + 1, replace.count("\n") + 1, "exact")
    hay = _lines(text)
    if count > 1:
        starts, at = [], text.find(search)
        while at != -1 and len(starts) < 8:
            starts.append(text.count("\n", 0, at) + 1)
            at = text.find(search, at + 1)
        where = ", ".join(str(n) for n in starts)
        raise EditError(f"The text to replace occurs {count} times (starting at lines {where}). "
                        "Include more surrounding lines so that it matches exactly one "
                        "place, or pass occurrence to select one of them.")  # fmt: skip
    needle, repl = _strip_outer_blank(_lines(search)), _lines(replace)
    if not needle:
        raise EditError("The text to replace is empty.")
    if len(_strip_outer_blank(_lines(search))) != len(_lines(search)):
        repl = _strip_outer_blank(repl)  # blank lines framed both blocks
    for how, positions in (
        ("trailing-whitespace", [(p, 0, " ") for p in
                                 _match_positions(hay, needle, lambda x: x.rstrip())]),
        ("indentation", _uniform_offset(hay, needle)),
    ):  # fmt: skip
        if len(positions) > 1:
            where = ", ".join(str(p[0] + 1) for p in positions[:8])
            raise EditError(f"The text to replace matches {len(positions)} places (lines "
                            f"{where}). Include more surrounding lines so that it matches "
                            "exactly one place.")  # fmt: skip
        if len(positions) == 1:
            i, shift, unit = positions[0]
            new_lines = hay[:i] + _shift(repl, shift, unit) + hay[i + len(needle):]
            return Applied("\n".join(new_lines), i + 1, len(needle), len(repl), how)
    closest = _closest(hay, needle)
    message = ("The text to replace was not found: it must match the file's current lines "
               "exactly (copy them from a view of the file).")
    if closest:
        first, last, ratio = closest
        message += (f" The closest region is lines {first}-{last} "
                    f"({int(ratio * 100)}% similar):\n" + numbered(text, first, last))
    raise EditError(message)


def replace_span(text: str, first: int, last: int, new: str, reindent_to=None) -> Applied:
    """Replace lines ``first``..``last`` (1-based, inclusive). With ``reindent_to`` the new
    block's common indentation is replaced by that prefix (whole-symbol replacement: models
    usually write a method at column 0)."""
    lines = _lines(text)
    if not 1 <= first <= last <= len(lines):
        raise EditError(f"Line range {first}-{last} is outside the file (1-{len(lines)}).")
    block = _reindented(new, reindent_to)
    out = lines[: first - 1] + block + lines[last:]
    return Applied("\n".join(out), first, last - first + 1, len(block), "span")


def _reindented(new, reindent_to):
    block = _lines(new.strip("\n"))
    if reindent_to is not None:
        present = [_indent(x) for x in block if x.strip()]
        common = min(present) if present else 0
        block = [(reindent_to + x[common:]) if x.strip() else "" for x in block]
    return block


def insert_at(text: str, line: int, new: str, reindent_to=None, blank_before=0,
              blank_after=0) -> Applied:  # fmt: skip
    """Insert ``new`` before line ``line`` (``len + 1`` appends), optionally separated from
    its neighbours by blank lines."""
    lines = _lines(text)
    if text.endswith("\n") or not text:
        lines = lines[:-1]
    if not 1 <= line <= len(lines) + 1:
        raise EditError(f"Line {line} is outside the file (1-{len(lines) + 1}).")
    block = [""] * blank_before + _reindented(new, reindent_to) + [""] * blank_after
    out = lines[: line - 1] + block + lines[line - 1:]
    return Applied("\n".join(out) + "\n", line + blank_before, 0,
                   len(block) - blank_before - blank_after, "insert")


def syntax_error(path: str, text: str) -> str | None:
    """Why ``text`` is not valid Python, or None (also None for non-Python files)."""
    if not path.endswith(".py"):
        return None
    try:
        ast.parse(text)
    except SyntaxError as exc:
        line = exc.lineno or 0
        shown = ""
        if line:
            shown = "\n" + numbered(text, max(1, line - 2), line + 1)
        return f"{exc.msg} at line {line}{shown}"
    except (ValueError, RecursionError) as exc:
        return str(exc)
    return None


def unified_diff(before: dict, after: dict, context=3) -> str:
    """Unified diff of two path -> text mappings (a missing path is an absent file)."""
    chunks = []
    for path in sorted(set(before) | set(after)):
        a, b = before.get(path), after.get(path)
        if a == b:
            continue
        diff = difflib.unified_diff(
            (a or "").splitlines(keepends=True), (b or "").splitlines(keepends=True),
            f"a/{path}" if a is not None else "/dev/null",
            f"b/{path}" if b is not None else "/dev/null", n=context)  # fmt: skip
        text = "".join(x if x.endswith("\n") else x + "\n\\ No newline at end of file\n"
                       for x in diff)  # fmt: skip
        chunks.append(text)
    return "".join(chunks)


def diff_stat(before: dict, after: dict) -> dict:
    """{path: (lines added, lines removed)} for the files that differ."""
    out = {}
    for path in sorted(set(before) | set(after)):
        a, b = before.get(path), after.get(path)
        if a == b:
            continue
        added = removed = 0
        for line in difflib.ndiff((a or "").splitlines(), (b or "").splitlines()):
            added += line.startswith("+ ")
            removed += line.startswith("- ")
        out[path] = (added, removed)
    return out
