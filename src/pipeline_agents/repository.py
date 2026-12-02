"""Trusted Git operations; protected metadata is never mounted into workers."""

import os
import subprocess
from pathlib import Path, PurePosixPath

from .contracts import Candidate


def git(repo: Path, *args: str, input: str | None = None) -> str:
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null")
    result = subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=Pipeline Integrator",
            "-c",
            "user.email=pipeline@localhost",
            "-C",
            str(repo),
            *args,
        ],
        input=input,
        text=True,
        capture_output=True,
        timeout=30,
        env=env,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def validate_path(path: str, scopes: tuple[str, ...]) -> None:
    p = PurePosixPath(path)
    if (
        p.is_absolute()
        or not p.parts
        or str(p) != path
        or any(x in (".git", "..", ".") for x in p.parts)
        or "\\" in path
        or "\x00" in path
    ):
        raise ValueError(f"Unsafe candidate path: {path}")
    if not any(path == s or path.startswith(s.rstrip("/") + "/") for s in scopes):
        raise PermissionError(f"Out-of-scope candidate path: {path}")


def create_repository(root: Path, files: dict[str, str]) -> Path:
    """Create a new owned fixture repository. Never replace an existing one."""
    root.mkdir(parents=True, exist_ok=False)
    seed = root / "seed"
    seed.mkdir()
    git(seed, "init", "-b", "main")
    for path, content in files.items():
        validate_path(path, (path,))
        f = seed / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content)
    git(seed, "add", ".")
    git(seed, "commit", "-m", "Initial fixture")
    repo = root / "repo.git"
    git(root, "clone", "--bare", str(seed), str(repo))
    return repo


# D53 (2026-11-10, found live in cycle 22). `snapshot`'s 150,000-byte default is the Phase B
# *context* budget: the legacy coordinator puts a whole snapshot into a prompt. Orchestration
# reads main for itself (integration re-indexing, plan and check authoring inputs, repository
# tests); no model sees those snapshots except through bounded views (listings, interfaces,
# ADR-025 packages). When the numkit library reached 151,189 bytes, the integrator's re-index
# raised after main had moved, leaving a prepared receipt. Orchestration has its own explicit
# bound: a memory guard, not a context budget.
ORCHESTRATION_BYTES = 8_000_000


def main_tree(repo: Path, commit: str | None = None, suffixes=None) -> dict[str, str]:
    """The text files of `commit` (default: main) for orchestration, never for a prompt.
    ``suffixes`` narrows what is read to what the caller uses (the integrator's symbol
    registry reads Python only: found live on 2026-11-12, when a 93 MB target repository
    with 24 MB of JSON and Markdown evidence exceeded the bound after main had moved)."""
    return snapshot(repo, commit or git(repo, "rev-parse", "refs/heads/main"),
                    max_bytes=ORCHESTRATION_BYTES,
                    **({"suffixes": tuple(suffixes)} if suffixes else {}))  # fmt: skip


def snapshot(repo: Path, commit: str, max_bytes=150_000,
             suffixes=(".py", ".md", ".toml", ".json")) -> dict[str, str]:  # fmt: skip
    files = {}
    used = 0
    for path in git(repo, "ls-tree", "-r", "--name-only", commit).splitlines():
        # Bound context; indexed discovery for larger repositories is Phase C.
        if not path.endswith(suffixes):
            continue
        mode = git(repo, "ls-tree", commit, "--", path).split()[0]
        if mode != "100644":
            continue
        data = git(repo, "show", f"{commit}:{path}")
        used += len(data.encode())
        if used > max_bytes:
            raise ValueError("Repository exceeds Phase B context budget; narrow context required")
        files[path] = data
    return files


def worktree(repo: Path, path: Path, base: str) -> None:
    git(repo, "worktree", "add", "--detach", str(path), base)


def commit_candidate(path: Path, candidate: Candidate, scopes: tuple[str, ...],
                     max_bytes=100_000) -> str:  # fmt: skip
    """``max_bytes`` bounds the submitted file text. The default is the new-module contract;
    an engineering candidate (ADR-044) submits whole existing files it edited, so its caller
    passes a larger bound and bounds the *diff* in the session instead."""
    if not candidate.files or not candidate.discovery.strip():
        raise ValueError("Candidate needs changed files and functionality-discovery evidence")
    if sum(len(x.encode()) for x in candidate.files.values()) > max_bytes:
        raise ValueError("Candidate exceeds bounded change size")
    for name, content in candidate.files.items():
        validate_path(name, scopes)
        target = path / name
        for ancestor in [target, *target.parents]:
            if ancestor == path:
                break
            if ancestor.is_symlink():
                raise ValueError("Symlink escape rejected")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    git(path, "add", "--", *candidate.files)
    if not git(path, "diff", "--cached", "--name-only"):
        raise ValueError("Empty candidate")
    git(path, "commit", "-m", "Bounded worker candidate")
    return git(path, "rev-parse", "HEAD")
