"""Verification of Flash Next's source access (D218, the user's directive section 23.3).

Claude writes the questions and their expected facts from its own reading of the sources BEFORE
Flash sees them; the expected facts are sealed (sha256 recorded with a time) and kept out of the
window. In a ``verify`` window Flash answers each question with its real tools and cites the
locations it read. The scorer then checks, without any model:

- every citation names a file that exists on the root's main (``pipeline``: the platform's HEAD)
  and, when it gives lines, lines that exist in that file;
- at least one citation is in a file the question's facts live in (``paths``);
- the answer states the facts (``keywords``: all; ``any_keywords``: at least one).

The score is evidence for Claude's own review of the answers, not a replacement for it.

    python -m pipeline_agents.campaign.verify_flash prepare SET     # write questions + sealed facts
    python -m pipeline_agents.campaign.verify_flash score SET WINDOW_DIR
"""

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

# (id, root, question, expected): an example set about this platform's own code ("pipeline" is the
# platform's HEAD). Write your own sets the same way, from your own reading of the sources, before
# the planner sees them; questions may name a run root (``runs/<root>/repo.git``) or "library".
EXAMPLE_SET = [
    ("q1", "pipeline", "Which function of the campaign's memory governor decides whether a model "
     "may be loaded, and how much memory must remain available after the load?",
     {"paths": ["src/pipeline_agents/campaign/governor.py"], "keywords": ["admit"],
      "any_keywords": ["37", "35"]}),
    ("q2", "pipeline", "What happens when a driver wants to start planning while the pool is being "
     "drained for a strategic window: which exception, and with which exit code does the driver "
     "stop?", {"paths": ["src/pipeline_agents/engineering/poollease.py",
                         "src/pipeline_agents/engineering/driver.py",
                         "src/pipeline_agents/engineering/supervise.py"],
               "keywords": ["PoolDraining", "77"]}),
    ("q3", "pipeline", "Which exception class marks an unreachable model server, and how many "
     "planning attempts lost to it does plan_queued tolerate before the goal fails?",
     {"paths": ["src/pipeline_agents/contracts.py", "src/pipeline_agents/engineering/driver.py"],
      "keywords": ["InfrastructureFailure", "8"]}),
    ("q4", "pipeline", "At what available-memory floor does the 27B pool runtime's guard stop the "
     "pool?", {"paths": ["src/pipeline_agents/pool_runtime.py"], "keywords": ["25"]}),
    ("q5", "pipeline", "Which test file exercises the degeneracy (rejectability) probe in the real "
     "sandbox, and which statistic does it expect the probe to flag?",
     {"paths": ["tests/test_rejectability.py"], "keywords": ["residual_mean"]}),
    ("q6", "pipeline",
     "How does one coding agent ask another agent a question through the channel, "
     "and what happens when nobody answers in time (how long)?",
     {"paths": ["src/pipeline_agents/strategy/channel.py",
                "src/pipeline_agents/engineering/session.py"],
      "keywords": ["900"], "any_keywords": ["manager"]}),
]
SETS = {"example": EXAMPLE_SET}


def folder(main: Path, name: str) -> Path:
    return Path(main) / "runs" / "campaign" / "verify" / name


def prepare(main: Path, name: str) -> dict:
    items = SETS[name]
    out = folder(main, name)
    out.mkdir(parents=True, exist_ok=True)
    questions = [{"id": i, "root": r, "question": q} for i, r, q, _ in items]
    expected = [{"id": i, **e} for i, _, _, e in items]
    (out / "questions.json").write_text(json.dumps(questions, indent=1))
    text = json.dumps(expected, indent=1)
    (out / "expected.json").write_text(text)
    seal = {"sha256": hashlib.sha256(text.encode()).hexdigest(), "time": time.time(),
            "questions": len(questions)}  # fmt: skip
    (out / "seal.json").write_text(json.dumps(seal))
    return seal


_CITE = re.compile(r"(?:(?P<root>[\w.-]+):)?(?P<path>[\w./-]+\.\w+)"
                   r"(?::(?P<a>\d+)(?:-(?P<b>\d+))?)?")


def _file_lines(main: Path, root: str, path: str) -> int | None:
    repo, ref = (Path(main), "HEAD") if root == "pipeline" else (
        Path(main) / "runs" / root / "repo.git", "refs/heads/main")
    out = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{path}"], capture_output=True,
                         text=True)  # fmt: skip
    return len(out.stdout.splitlines()) if out.returncode == 0 else None


def check_citation(main: Path, default_root: str, cite: str) -> dict:
    m = _CITE.search(str(cite))
    if not m:
        return {"cite": cite, "valid": None, "why": "no path in the citation"}
    root = m.group("root") if m.group("root") in ("pipeline",) or (
        Path(main) / "runs" / str(m.group("root")) / "repo.git").exists() else default_root
    path = m.group("path")
    n = _file_lines(main, root, path)
    if n is None:
        return {"cite": cite, "root": root, "path": path, "valid": False, "why": "no such file"}
    a, b = m.group("a"), m.group("b")
    ok = True if a is None else 1 <= int(a) <= n and (b is None or int(a) <= int(b) <= n)
    return {"cite": cite, "root": root, "path": path, "valid": ok,
            "why": "" if ok else f"line outside 1-{n}"}


def score(main: Path, name: str, window_dir: Path) -> dict:
    out = folder(main, name)
    expected_text = (out / "expected.json").read_text()
    seal = json.loads((out / "seal.json").read_text())
    if hashlib.sha256(expected_text.encode()).hexdigest() != seal["sha256"]:
        raise ValueError("the expected facts do not match their seal")
    expected = {e["id"]: e for e in json.loads(expected_text)}
    roots = {q["id"]: q["root"] for q in json.loads((out / "questions.json").read_text())}
    answers_path = Path(window_dir) / "answers.json"
    answers = json.loads(answers_path.read_text()) if answers_path.exists() else {}
    rows = {}
    for qid, exp in expected.items():
        a = answers.get(qid)
        if a is None:
            rows[qid] = {"answered": False, "correct": False}
            continue
        root = roots[qid]
        checks = [] if root == "library" else [check_citation(main, root, c)
                                               for c in a["citations"]]  # fmt: skip
        text = a["answer"].lower() + " " + " ".join(a["citations"]).lower()
        kw = all(k.lower() in text for k in exp.get("keywords", []))
        anyk = (not exp.get("any_keywords")) or any(k.lower() in text
                                                   for k in exp["any_keywords"])  # fmt: skip
        hit = (not exp["paths"]) or any(c.get("path") and any(
            c["path"].endswith(p) for p in exp["paths"]) and c["valid"] for c in checks)
        valid = all(c["valid"] is not False for c in checks)
        rows[qid] = {"answered": True, "citations": checks, "citations_valid": valid,
                     "path_hit": hit, "keywords_ok": kw and anyk,
                     "correct": bool(kw and anyk and hit and valid)}  # fmt: skip
    summary = {"questions": len(expected), "answered": sum(r["answered"] for r in rows.values()),
               "correct": sum(r["correct"] for r in rows.values()),
               "citations_valid": sum(bool(r.get("citations_valid")) for r in rows.values()),
               "path_hit": sum(bool(r.get("path_hit")) for r in rows.values())}  # fmt: skip
    result = {"set": name, "window": str(window_dir), "seal": seal, "questions": rows,
              "summary": summary}  # fmt: skip
    (out / "score.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    cmd, name = sys.argv[1], sys.argv[2]
    if cmd == "prepare":
        print(json.dumps(prepare(Path.cwd(), name)))
    elif cmd == "score":
        print(json.dumps(score(Path.cwd(), name, Path(sys.argv[3]))["summary"], indent=1))
