"""Single-authority integration with a durable Git receipt and recovery journal."""

import fcntl
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

from .repository import git, main_tree
from .storage import Store
from .symbols import index


class IntegrationConflict(RuntimeError):
    pass


def changed_paths(repo: Path, a: str, b: str):
    out = git(repo, "diff", "--no-renames", "--name-only", a, b)
    return sorted(x for x in out.splitlines() if x)


def _blob(repo: Path, commit: str, path: str):
    try:
        return git(repo, "rev-parse", f"{commit}:{path}")
    except RuntimeError:
        return None  # absent in this commit


def rebase_preserves(repo: Path, reviewed: str, old_base: str, rebased: str, new_base: str):
    """True when ``rebased`` makes exactly the reviewed change on top of ``new_base``:
    the same set of changed paths, each with byte-identical content (ADR-020)."""
    paths = changed_paths(repo, old_base, reviewed)
    if not paths or paths != changed_paths(repo, new_base, rebased):
        return False
    return all(_blob(repo, reviewed, p) == _blob(repo, rebased, p) for p in paths)


def merged_tree(repo: Path, merge_base: str, head: str, reviewed: str):
    """The tree of a three-way merge of ``reviewed`` into ``head`` from ``merge_base``, or
    None when Git reports a conflict. Plumbing only: no working tree, index or ref changes."""
    result = subprocess.run(
        ["git", "-C", str(repo), "merge-tree", "--write-tree", "--no-messages",
         f"--merge-base={merge_base}", head, reviewed],
        text=True, capture_output=True, timeout=60,
        env=dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null"),
    )  # fmt: skip
    if result.returncode == 1:
        return None  # conflicted
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.split()[0]


def merge_preserves(repo: Path, reviewed: str, old_base: str, rebased: str, new_base: str):
    """True when ``rebased`` is the clean three-way merge of the reviewed change onto
    ``new_base`` (D76): its only parent is ``new_base``, its tree is the tree Git computes for
    that merge (recomputed here, never read from a record), and it changes no path the
    reviewed change did not change. A review approves a change; the merged bytes of a shared
    file are covered by the exact-tree checks the integrator also requires."""
    paths = changed_paths(repo, old_base, reviewed)
    if not paths or git(repo, "rev-parse", f"{rebased}^@").split() != [new_base]:
        return False
    if not set(changed_paths(repo, new_base, rebased)) <= set(paths):
        return False
    tree = merged_tree(repo, old_base, new_base, reviewed)
    return tree is not None and tree == git(repo, "rev-parse", rebased + "^{tree}")


def reviewed_ancestors(store: Store, repo: Path, task_id, candidate, generation):
    """Reviewed commits that ``candidate`` is a verified byte-identical rebase of.

    A review approves specific bytes. When main moved underneath a path-disjoint candidate,
    the scheduler re-applies those bytes on the new main and re-runs the acceptance checks
    on the exact new tree; the earlier review then still covers the change. The identity is
    re-verified here from Git objects, never trusted from the table alone."""
    try:
        rows = list(
            store.db.execute(
                "SELECT * FROM rebases WHERE task_id=? AND rebased_commit=? AND generation=?",
                (task_id, candidate, generation),
            )
        )
    except Exception:  # databases created before schema v5 have no rebases table
        return []
    return [
        r["reviewed_commit"]
        for r in rows
        if rebase_preserves(repo, r["reviewed_commit"], r["old_base"], candidate, r["new_base"])
        or merge_preserves(repo, r["reviewed_commit"], r["old_base"], candidate, r["new_base"])
    ]


class Integrator:
    def __init__(self, store: Store, repo: Path):
        self.store, self.repo = store, repo

    @contextmanager
    def lock(self):
        with (self.repo / "pipeline-integration.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def _complete(self, task_id, head):
        # D53; Python only: the registry holds Python symbols (ADR-044, large repositories)
        symbols, imports, _ = index(main_tree(self.repo, head, suffixes=(".py",)))
        with self.store.transaction():
            t = self.store.task(task_id)
            self.store.db.execute(
                "UPDATE tasks SET state='integrated',owner=NULL WHERE id=?", (task_id,)
            )
            self.store.db.execute(
                "UPDATE integrations SET state='complete' WHERE task_id=?", (task_id,)
            )
            spec = json.loads(t["spec"])
            self.store.db.execute(
                "INSERT OR IGNORE INTO capabilities VALUES(?,?,?,?)",
                (spec["capability"], task_id, head, json.dumps(spec["paths"])),
            )
            self.store.db.execute("DELETE FROM claims WHERE task_id=?", (task_id,))
            self.store.record_symbols(head, symbols, imports)
            self.store.event(task_id, "integrated", {"commit": head})

    def integrate(self, task_id, crash=lambda _: None):
        with self.lock():
            t = self.store.task(task_id)
            if t["state"] == "integrated":
                return t["candidate_commit"]
            if t["state"] != "accepted":
                raise PermissionError("Task has not passed review and test gates")
            head, candidate = git(self.repo, "rev-parse", "refs/heads/main"), t["candidate_commit"]
            if head != t["base_commit"]:
                raise IntegrationConflict("Main changed; reconstruct and re-review the candidate")
            tree = git(self.repo, "rev-parse", candidate + "^{tree}")
            reviewed = [candidate] + reviewed_ancestors(self.store, self.repo, task_id, candidate,
                                                        t["generation"])  # fmt: skip
            reviews = [
                r
                for c in reviewed
                for r in self.store.db.execute(
                    "SELECT * FROM reviews WHERE task_id=? AND candidate=? AND generation=?",
                    (task_id, c, t["generation"]),
                )
            ]
            if not any(
                r["reviewer"] != t["owner"] and json.loads(r["result"])["approved"] for r in reviews
            ):
                raise PermissionError("Independent approval missing for this exact candidate")
            if not all(json.loads(r["result"])["approved"] for r in reviews):
                raise PermissionError("A recorded review rejected this exact candidate")
            checks = list(
                self.store.db.execute(
                    "SELECT result FROM checks WHERE task_id=? AND tree=?", (task_id, tree)
                )
            )
            if not any(json.loads(c["result"])["passed"] for c in checks):
                raise PermissionError("Passing exact-tree checks missing")
            with self.store.transaction():
                self.store.db.execute(
                    "INSERT INTO integrations VALUES(?,?,?,?,?) "
                    "ON CONFLICT(task_id) DO UPDATE SET old_head=excluded.old_head,"
                    "new_head=excluded.new_head,tree=excluded.tree,state=excluded.state",
                    (task_id, head, candidate, tree, "prepared"),
                )
                self.store.db.execute("UPDATE tasks SET state='integrating' WHERE id=?", (task_id,))
                self.store.event(task_id, "integration_prepared", {"tree": tree})
            crash("before_ref_transaction")
            receipt = f"refs/pipeline/integrated/{task_id}"
            git(
                self.repo,
                "update-ref",
                "--stdin",
                input=(
                    f"start\nupdate refs/heads/main {candidate} {head}\n"
                    f"create {receipt} {candidate}\nprepare\ncommit\n"
                ),
            )
            crash("after_ref_transaction")
            self._complete(task_id, candidate)
            return candidate

    def recover(self):
        with self.lock():
            for row in list(
                self.store.db.execute("SELECT * FROM integrations WHERE state='prepared'")
            ):
                ref = f"refs/pipeline/integrated/{row['task_id']}"
                try:
                    receipt = git(self.repo, "rev-parse", "--verify", ref)
                except RuntimeError:
                    receipt = None
                if receipt:
                    if (
                        receipt != row["new_head"]
                        or git(self.repo, "rev-parse", receipt + "^{tree}") != row["tree"]
                    ):
                        raise RuntimeError(
                            "Integration receipt mismatch; human investigation required"
                        )
                    git(self.repo, "merge-base", "--is-ancestor", receipt, "refs/heads/main")
                    self._complete(row["task_id"], receipt)
                elif git(self.repo, "rev-parse", "refs/heads/main") == row["old_head"]:
                    with self.store.transaction():
                        self.store.db.execute(
                            "UPDATE tasks SET state='accepted' WHERE id=?", (row["task_id"],)
                        )
                        self.store.event(row["task_id"], "integration_recovered_before_refs")
                else:
                    raise RuntimeError("Unreconciled Git state; refusing automatic integration")
