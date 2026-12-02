"""``pipeline demo``: a deterministic end-to-end run of the real platform, with no GPU and no
model weights.

A *scripted model server* (an OpenAI-compatible HTTP endpoint on loopback, this module) stands
in for every model. Everything else is the platform as it runs with real models: the external
pool record, the driver, the planner session with its validation (dependency analysis
included), the independent plan review, adoption, dispatch to two coding agents in parallel,
their tool-loop sessions, the sandboxed gate (Docker, no network), peer review then manager
review (``peer_then_manager``), the integrator with its Git receipts, and the final
verification against the goal's hidden holdout tests, followed by the holdout audit.

The script: the planner submits the plan a real 27B planner produced for
``examples/goals/slugkit-word-tools.json`` (``examples/demo/word-tools-plan.json``); the plan
reviewer runs one test and approves; each coding agent writes the reference solution of its
item, runs the tests and submits; each reviewer runs one test and approves. The director
chooses an answer from the role (the system prompt), the item (the paths in the task text)
and the number of turns so far.

This demonstrates the machinery, not model capability: the outcome of a real run depends on
the models (see docs/VERIFICATION.md for the live results).
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOAL = "slugkit-word-tools"


def _examples() -> Path:
    """The examples directory (a source checkout; the demo needs the example project)."""
    for candidate in (ROOT / "examples", Path.cwd() / "examples"):
        if (candidate / "demo" / "word-tools-plan.json").exists():
            return candidate
    raise SystemExit("pipeline demo needs the repository's examples/ directory: run it from a "
                     "checkout (git clone ...; cd pipeline; pipeline demo)")


# ---- the director: which tool call a scripted model makes next


def _markers() -> dict:
    from .engineering.planner import PLAN_REVIEW_SYSTEM, PLANNER_SYSTEM
    from .engineering.session import ENGINEER_SYSTEM, REVIEWER_SYSTEM

    return {"planner": PLANNER_SYSTEM[:80], "plan_review": PLAN_REVIEW_SYSTEM[:80],
            "engineer": ENGINEER_SYSTEM[:80], "review": REVIEWER_SYSTEM[:80]}


class Director:
    """Deterministic answers per role, item and turn (see the module docstring)."""

    def __init__(self, items: list[dict], solutions: dict[str, str]):
        self.items, self.solutions = items, solutions
        self.markers = _markers()
        self.lock = threading.Lock()
        self.calls: list[dict] = []

    def role(self, system: str) -> str | None:
        return next((name for name, marker in self.markers.items()
                     if system.startswith(marker)), None)

    def item(self, text: str) -> dict | None:
        for item in self.items:
            if item["scope"][0] in text:
                return item
        return None

    def script(self, role: str, item: dict | None) -> list[tuple[str, dict]]:
        if role == "planner":
            return ([("add_item", i) for i in self.items]
                    + [("submit_plan", {"summary": "Two independent items: initials() in "
                                                   "slugkit/names.py and truncate_words() in "
                                                   "slugkit/words.py."})])
        if role == "plan_review":
            return [("run_tests", {"test_source": "import slugkit\n\n\ndef test_base():\n"
                                                  "    assert slugkit\n"}),
                    ("submit_plan_review", {"approved": True, "findings": []})]
        if item is None:
            return []
        path = item["scope"][0]
        module = path[:-3].replace("/", ".")
        if role == "engineer":
            return [("create_file", {"path": path, "content": self.solutions[path]}),
                    ("run_tests", {}),
                    ("submit", {"summary": f"Added {path} as specified; its tests pass."})]
        if role == "review":
            return [("run_tests", {"test_source": f"import {module}\n\n\ndef test_imports():\n"
                                                  f"    assert {module}\n"}),
                    ("submit_review", {"approved": True, "findings": []})]
        return []

    def respond(self, body: dict) -> dict:
        messages = body.get("messages") or []
        offered = [t["function"]["name"] for t in body.get("tools") or []]
        system = messages[0]["content"] if messages else ""
        task = messages[1]["content"] if len(messages) > 1 else ""
        role = self.role(system)
        item = self.item(task)
        script = self.script(role, item) if role else []
        turn = sum(1 for m in messages if m.get("role") == "assistant")
        call = None
        if script:
            name, args = script[min(turn, len(script) - 1)]
            if offered and name not in offered:  # only some tools are offered: the last one
                name, args = next(((n, a) for n, a in reversed(script) if n in offered),
                                  (name, args))
            call = {"id": f"call-{turn}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}
        with self.lock:
            self.calls.append({"role": role, "item": item and item["key"], "turn": turn,
                               "tool": call and call["function"]["name"]})
        message = {"role": "assistant", "content": "" if call else "Nothing to add.",
                   **({"tool_calls": [call]} if call else {})}
        return {"id": f"scripted-{time.time_ns()}", "object": "chat.completion",
                "model": body.get("model") or "scripted",
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if call else "stop"}],
                "usage": {"prompt_tokens": sum(len(str(m.get("content") or ""))
                                               for m in messages) // 4,
                          "completion_tokens": 40}}


def serve(director: Director, port: int = 0):
    """Start the scripted model server on 127.0.0.1 (a daemon thread). Returns the server."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _send(self, code: int, payload: dict):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/health", "/v1/models"):
                self._send(200, {"status": "ok", "data": [{"id": "scripted"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.endswith("/chat/completions"):
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                self._send(200, director.respond(body))
            except Exception as exc:  # noqa: BLE001 - reported to the client as a 500
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, name="scripted-model", daemon=True).start()
    return server


# ---- the run


def _solutions(examples: Path, items: list[dict]) -> dict[str, str]:
    out = {}
    for item in items:
        path = item["scope"][0]
        text = (examples / "goals" / "reference" / GOAL / Path(path).name).read_text()
        lines = text.splitlines(keepends=True)
        if lines and lines[0].startswith('"""Reference solution'):
            lines[0] = f'"""{item["title"]}."""\n'
        out[path] = "".join(lines)
    return out


def _git(cwd: Path, *args) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


class Step:
    def __init__(self, env: dict, home: Path, log):
        self.env, self.home, self.log = env, home, log

    def __call__(self, title: str, *args, check=True, timeout=3600) -> str:
        self.log(f"\n== {title}\n$ pipeline {' '.join(args)}")
        started = time.monotonic()
        res = subprocess.run([sys.executable, "-m", "pipeline_agents.cli", *args],
                             cwd=self.home, env=self.env, capture_output=True, text=True,
                             timeout=timeout)
        out = (res.stdout + res.stderr).strip()
        self.log("\n".join(out.splitlines()[-12:]) + f"\n({time.monotonic() - started:.0f} s)")
        if check and res.returncode != 0:
            raise SystemExit(f"step failed ({title}): exit {res.returncode}\n{out[-3000:]}")
        return res.stdout


def _image() -> str:
    from .config import DEFAULTS

    return DEFAULTS["sandbox"]["engineering_image"]


def preflight() -> list[str]:
    problems = []
    if shutil.which("git") is None:
        problems.append("git is not installed")
    if shutil.which("docker") is None:
        problems.append("Docker is not installed (the sandbox runs every test in a container)")
    elif subprocess.run(["docker", "image", "inspect", _image()], capture_output=True
                        ).returncode != 0:
        problems.append(f"the sandbox image {_image()} is missing: docker build -t {_image()} "
                        "sandbox/engineering")
    return problems


def run_demo(workdir: Path | None = None, log=print, seconds: int = 1800) -> dict:
    problems = preflight()
    if problems:
        raise SystemExit("pipeline demo cannot run:\n- " + "\n- ".join(problems))
    examples = _examples()
    plan = json.loads((examples / "demo" / "word-tools-plan.json").read_text())
    items = plan["items"]
    work = Path(workdir or tempfile.mkdtemp(prefix="pipeline-demo-")).resolve()
    home, target = work / "home", work / "slugkit"
    if home.exists() or target.exists():
        raise SystemExit(f"{work} is not empty: choose a new --dir")
    home.mkdir(parents=True)
    shutil.copytree(examples / "projects" / "slugkit", target,
                    ignore=shutil.ignore_patterns("__pycache__"))
    _git(target, "init", "-q", "-b", "main")
    _git(target, "add", "-A")
    _git(target, "-c", "user.name=demo", "-c", "user.email=demo@localhost", "commit", "-qm",
         "slugkit example project")
    shutil.copy(examples / "goals" / f"{GOAL}.json", work / f"{GOAL}.json")

    director = Director(items, _solutions(examples, items))
    server = serve(director)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PIPELINE_")}
    env.update(PIPELINE_HOME=str(home), PYTHONUNBUFFERED="1")
    step = Step(env, home, log)
    servers = json.loads(step("topology", "driver", "topology"))
    endpoints = "\n".join(f'[pool.endpoints.{s["name"]}]\nurl = "{url}"\nmodel = "{s["model"]}"\n'
                          for s in servers)
    (home / "pipeline.toml").write_text(
        "# pipeline demo: every model is the scripted server on loopback\n"
        "[pool]\nmode = \"external\"\n\n"
        "[hierarchy]\nworker_slots = 2\n\n"
        "[review]\npolicy = \"peer_then_manager\"\n\n" + endpoints)
    root = "runs/demo"
    verify = audit = ""
    try:
        step("start the (external, scripted) pool", "pool", "start", "--hours", "1")
        step("connect the target repository", "driver", "init", root, str(target), "HEAD",
             json.dumps({"layout": {"test_style": "pytest"}, "probes": False}))
        step("assign the goal (hidden holdout tests stay with the platform)", "driver", "goal",
             root, str(work / f"{GOAL}.json"))
        step("plan: planner session, validation, independent plan review", "driver", "plan",
             root, GOAL)
        step("run: dispatch, implement, gate, review, integrate", "driver", "run", root,
             "--seconds", str(seconds), "--worker-slots", "2", "--finish-seconds", "300")
        verify = step("verify on main, hidden holdout included", "driver", "verify", root, GOAL,
                      check=False)
        audit = step("audit: did any model see a hidden test?", "driver", "audit-holdout", root,
                     check=False)
    finally:
        step("stop the pool", "pool", "stop", check=False)
        server.shutdown()
    summary = summarize(home / root, verify, audit, director)
    log("\n" + render(summary, work))
    return summary


def _json_tail(text: str):
    start = text.find("{")
    try:
        return json.loads(text[start:]) if start >= 0 else None
    except ValueError:
        return None


def _leaks(audit_out: str):
    data = _json_tail(audit_out)
    if not isinstance(data, dict):
        return None
    return sum(len(v.get("leaks") or ()) for v in data.values() if isinstance(v, dict))


def summarize(root: Path, verify_out: str, audit_out: str, director: Director) -> dict:
    db = sqlite3.connect(f"file:{root / 'runtime' / 'state.db'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    units = [dict(r) for r in db.execute(
        "SELECT t.key, a.kind, a.agent, a.model, a.outcome FROM assignments a JOIN tasks t "
        "ON t.id=a.task_id WHERE a.kind IN ('implement','review') ORDER BY a.started")]
    db.close()
    log = _git(root / "repo.git", "log", "--oneline", "main")
    verified = _json_tail(verify_out) or {}
    return {"units": units, "main": log.splitlines(), "verified": verified.get("verified"),
            "verification": {k: verified.get(k) for k in ("tests_passed", "all_integrated",
                                                          "commit")},
            "holdout_leaks": _leaks(audit_out),
            "scripted_calls": len(director.calls)}


def render(summary: dict, work: Path) -> str:
    lines = ["RESULT (scripted models; the platform itself is unchanged)"]
    for u in summary["units"]:
        lines.append(f"- {u['kind']:9} {u['key']:28} by {u['agent']:20} ({u['model']}): "
                     f"{u['outcome']}")
    lines.append("main (one integration receipt per change):")
    lines += [f"  {line}" for line in summary["main"]]
    lines.append("verified against the goal's tests, hidden holdout included: "
                 f"{summary['verified']}")
    leaks = summary["holdout_leaks"]
    lines.append("hidden tests seen by any model (holdout audit): "
                 + ("audit did not run" if leaks is None else str(leaks)))
    lines.append(f"everything is kept under {work}")
    return "\n".join(lines)


def main(argv) -> int:
    workdir = None
    if "--dir" in argv[:-1]:
        workdir = Path(argv[argv.index("--dir") + 1])
    summary = run_demo(workdir)
    return 0 if summary["verified"] else 1
