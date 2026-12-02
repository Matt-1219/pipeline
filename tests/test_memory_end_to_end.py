"""Collective memory end to end (deterministic; synthetic project knowledge):

one coding agent reports a finding on the peer channel -> it is kept as a *hypothesis* with its
code basis -> a manager (not the author) verifies it with evidence -> it survives a restart ->
another coding agent's later task receives it, marked verified, with its source -> a later
change to the file it describes marks it possibly outdated -> an unverified contrary
suggestion cannot displace it -> one agent's private notes stay private.

What a live model then does with the note is not tested here (no inference).
"""

from pathlib import Path

import pytest

from pipeline_agents.memory import hooks
from pipeline_agents.memory.store import MemoryStore
from pipeline_agents.models import MANAGERS
from pipeline_agents.repository import create_repository, git

MANAGER = MANAGERS[0]
CORE = ("class UnitError(ValueError):\n    pass\n\n\n"
        "def parse_quantity(text):\n    number, unit = text.split()\n"
        "    return float(number), unit\n")
FINDING = ("parse_quantity splits on whitespace, so '3,5 km' reaches float('3,5') and raises "
           "ValueError, not UnitError: a comma decimal separator needs an explicit check")


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "runs" / "eng-unitconv"  # created by create_repository
    repo = create_repository(root, {"unitconv/__init__.py": "", "unitconv/core.py": CORE})
    assert repo == root / "repo.git"
    commit = git(repo, "rev-parse", "refs/heads/main")
    memory = tmp_path / "memory" / "memory.db"
    monkeypatch.setattr(hooks, "memory_path", lambda: memory)
    return root, repo, commit, memory


def test_a_finding_travels_from_one_agent_to_another_through_verification(project):
    root, repo, commit, memory = project
    # 1. worker-1 discovers it while implementing and shares it on the channel
    found = hooks.remember_finding(root, "worker-1", commit, FINDING,
                                   ["unitconv/core.py::parse_quantity"], "ch-7")
    store = MemoryStore(memory)
    entry = store.entry(found["id"])
    assert entry["kind"] == "hypothesis" and entry["verified_by"] is None
    assert entry["provenance"] == {"channel": "ch-7",
                                   "refs": ["unitconv/core.py::parse_quantity"]}
    assert list(entry["basis"]) == ["unitconv/core.py"]  # the blob it is true of
    # 2. it is verified independently: not by its author, not by another coding agent
    with pytest.raises(PermissionError):
        store.verify(found["id"], "worker-1", "I ran it myself and it raised ValueError")
    with pytest.raises(PermissionError):
        store.verify(found["id"], "worker-2", "looks right to me, I read the code")
    verified = store.verify(found["id"], MANAGER,
                            "ran parse_quantity('3,5 km') in the sandbox: ValueError")
    assert verified["kind"] == "fact" and verified["verified_by"] == MANAGER
    store.close()
    # 3. a restart: a new process opens the store
    # 4. worker-2's later task (another item) receives it, marked verified, with its source
    block = hooks.block_for(root, "worker-2", commit,
                            "parse_quantity must reject a comma decimal separator", "task-9")
    assert FINDING[:60] in block and f"verified: {MANAGER}" in block
    assert "by worker-1; unitconv/core.py" in block
    again = MemoryStore(memory)
    assert again.stats()["serves"] == 1  # the delivery is recorded (agent, task)
    serve = again.db.execute("SELECT agent, task FROM serves").fetchone()
    assert (serve["agent"], serve["task"]) == ("worker-2", "task-9")
    again.close()


def test_verified_knowledge_outranks_and_survives_unverified_contrary_suggestions(project):
    root, repo, commit, memory = project
    store = MemoryStore(memory)
    subject = "unitconv/core.py: comma decimal separator"
    fact = store.add(scope=f"root:{root.name}", kind="fact", subject=subject, text=FINDING,
                     author="worker-1", root=root.name, repo=repo, commit=commit,
                     paths=["unitconv/core.py"])
    store.verify(fact["id"], MANAGER, "sandbox run: ValueError for '3,5 km'")
    rumour = store.add(scope=f"root:{root.name}", kind="hypothesis", subject=subject,
                       text="parse_quantity already accepts '3,5 km' as 3.5 kilometres",
                       author="worker-3", root=root.name)
    # the suggestion is contested; the verified entry stays active and ranks first
    assert rumour["status"] == "conflicted"
    assert store.entry(fact["id"])["status"] == "active"
    got = store.retrieve([f"root:{root.name}"], "comma decimal separator parse_quantity",
                         repo=repo, commit=commit, agent="worker-2")
    assert [e["id"] for e in got] == [fact["id"], rumour["id"]]
    store.close()


def test_a_change_to_the_described_code_marks_the_note_possibly_outdated(project):
    root, repo, commit, memory = project
    found = hooks.remember_finding(root, "worker-1", commit, FINDING,
                                   ["unitconv/core.py::parse_quantity"], "ch-7")
    store = MemoryStore(memory)
    store.verify(found["id"], MANAGER, "sandbox run: ValueError for '3,5 km'")
    store.close()
    work = root / "work"
    from pipeline_agents.repository import worktree

    worktree(repo, work, commit)
    (work / "unitconv" / "core.py").write_text(CORE + "\n# reworked\n")
    git(work, "add", "-A")
    git(work, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "rework")
    new = git(work, "rev-parse", "HEAD")
    block = hooks.block_for(root, "worker-2", new, "comma decimal separator", "task-10")
    assert "POSSIBLY OUTDATED" in block  # the repository is the authority


def test_private_notes_stay_private(project):
    root, repo, commit, memory = project
    store = MemoryStore(memory)
    store.add(scope="agent:worker-1", kind="pitfall", subject="my own tool limits",
              text="view truncates files over 400 lines; use start and end", author="worker-1")
    with pytest.raises(PermissionError, match="another agent's memory"):
        store.retrieve(["agent:worker-1"], "view", agent="worker-2")
    assert store.retrieve(["agent:worker-1"], "view truncates", agent="worker-1")
    assert store.retrieve(["agent:worker-1"], "view truncates", agent=MANAGER)  # a curator
    store.close()


def test_only_curators_record_decisions_in_memory(tmp_path):
    store = MemoryStore(Path(tmp_path) / "m.db")
    with pytest.raises(PermissionError):
        store.add(scope="root:r", kind="decision", subject="error order",
                  text="TypeError checks come before ValueError checks", author="worker-1")
    store.add(scope="root:r", kind="decision", subject="error order",
              text="TypeError checks come before ValueError checks", author=MANAGER)
    store.close()
