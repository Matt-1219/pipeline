"""Read-only, budgeted repository retrieval for managers and reviewers (ADR-025).

Tools see one commit only, through Git objects: there is no working tree, no write access
and no path outside the tree. Every call is charged against a cumulative byte budget and
appended to an audit log, so the context an agent actually received is reconstructible.
Workers never get this. They ask their manager instead (``ContextRequested``).
"""

import json
import time
from pathlib import Path, PurePosixPath

from .repomap import _git

PER_CALL_BYTES = 6_000
MAX_SEARCH_LINES = 40
MAX_LIST = 200


class RepoReader:
    def __init__(self, repo, commit, budget_bytes, log: Path | None = None):
        self.repo, self.commit, self.budget = Path(repo), commit, int(budget_bytes)
        self.used, self.log = 0, log
        self._paths = None

    def paths(self):
        if self._paths is None:
            out = _git(self.repo, "ls-tree", "-r", "--name-only", "-z", self.commit)
            self._paths = [p for p in out.split("\0") if p]
        return self._paths

    def _record(self, tool, arg, text, truncated):
        if self.log is not None:
            with self.log.open("a") as f:
                entry = {"t": time.time(), "tool": tool, "arg": arg,
                         "bytes": len(text.encode()), "truncated": truncated}  # fmt: skip
                f.write(json.dumps(entry) + "\n")

    def _charge(self, tool, arg, text):
        remaining = self.budget - self.used
        if remaining <= 0:
            msg = (f"Retrieval budget exhausted ({self.budget} bytes used). Work with what you "
                   "have, or report that the task needs escalation or splitting.")  # fmt: skip
            self._record(tool, arg, "", "budget_exhausted")
            return msg
        cap = min(PER_CALL_BYTES, remaining)
        raw = text.encode()
        truncated = len(raw) > cap
        if truncated:
            text = raw[:cap].decode(errors="ignore")
            text += (f"\n...[truncated: {len(raw) - len(text.encode())} more bytes; request a "
                     "narrower line range]")  # fmt: skip
        self.used += len(text.encode())
        self._record(tool, arg, text, truncated)
        return text

    def _valid(self, path):
        p = PurePosixPath(str(path))
        return (
            str(p) == path
            and not p.is_absolute()
            and not any(x in ("..", ".git") for x in p.parts)
            and path in set(self.paths())
        )

    def read_file(self, path, start_line=1, end_line=0):
        if not self._valid(path):
            return self._charge("read_file", path, f"No such file at the base commit: {path!r}")
        lines = _git(self.repo, "show", f"{self.commit}:{path}").splitlines()
        start = max(1, int(start_line or 1))
        end = len(lines) if not end_line or int(end_line) <= 0 else min(len(lines), int(end_line))
        body = "\n".join(f"{i:5d}| {lines[i - 1]}" for i in range(start, end + 1))
        header = f"{path} lines {start}-{end} of {len(lines)}\n"
        return self._charge("read_file", f"{path}:{start}-{end}", header + body)

    def search(self, text):
        text = str(text)[:200]
        if not text.strip():
            return self._charge("search_repo", text, "Empty search text.")
        try:
            out = _git(self.repo, "grep", "-n", "-I", "-F", "--max-count=5", "-e", text,
                       self.commit, "--")  # fmt: skip
        except RuntimeError:
            out = ""  # git grep exits 1 when nothing matches
        prefix = f"{self.commit}:"
        lines = [x[len(prefix) :] if x.startswith(prefix) else x for x in out.splitlines()]
        more = len(lines) - MAX_SEARCH_LINES
        body = "\n".join(lines[:MAX_SEARCH_LINES]) or "No matches."
        if more > 0:
            body += f"\n...[{more} more matching lines; refine the search]"
        return self._charge("search_repo", text, body)

    def list_paths(self, prefix=""):
        prefix = str(prefix or "")
        found = [p for p in self.paths() if p.startswith(prefix)]
        body = "\n".join(found[:MAX_LIST]) or "No paths."
        if len(found) > MAX_LIST:
            body += f"\n...[{len(found) - MAX_LIST} more paths; use a longer prefix]"
        return self._charge("list_paths", prefix, body)
