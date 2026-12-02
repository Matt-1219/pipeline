"""D217: where memory meets the hierarchy (the implementer's task, the channel's findings)."""

from pathlib import Path

from .store import MemoryStore

BUDGET = 2500


def memory_path() -> Path:
    from ..topology import POOL_STATE

    return Path(POOL_STATE).parent / "memory" / "memory.db"


def block_for(root: Path, agent: str, commit: str, query: str, task: str = "") -> str:
    """The MEMORY section of an implementer's task (root and agent scopes), or ""."""
    try:
        store = MemoryStore(memory_path())
    except Exception:  # noqa: BLE001 - memory informs; it never blocks a session
        return ""
    try:
        entries = store.retrieve([f"root:{Path(root).name}", f"agent:{agent}"], query,
                                 repo=Path(root) / "repo.git", commit=commit, budget=BUDGET,
                                 agent=agent, task=task, root=Path(root).name)  # fmt: skip
        return store.render(entries)
    except Exception:  # noqa: BLE001
        return ""
    finally:
        store.close()


def remember_finding(root: Path, agent: str, commit: str, finding: str, refs, channel_id):
    """A finding shared on the channel, kept as a shared *hypothesis* with its code basis: a
    coding agent's report is a suggestion until a curator verifies it (MemoryStore.verify)."""
    paths = sorted({str(r).split("::")[0].split(":")[0] for r in refs if str(r).strip()})
    store = MemoryStore(memory_path())
    try:
        subject = (paths[0] if paths else "finding") + ": " + str(finding)[:60]
        return store.add(scope=f"root:{Path(root).name}", kind="hypothesis", subject=subject,
                         text=finding, author=agent, root=Path(root).name,
                         provenance={"channel": channel_id, "refs": list(refs)[:12]},
                         repo=Path(root) / "repo.git", commit=commit, paths=paths)
    finally:
        store.close()
