"""Network-disabled execution with a fixed trusted acceptance harness."""

import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

from .contracts import CheckResult


def cpu_limit(requested: float) -> str:
    """A ``docker run --cpus`` value no larger than the host has: Docker refuses a limit above
    the host's CPU count (a 2-CPU CI runner refused every sandbox run that asked for 4)."""
    return f"{min(float(requested), float(os.cpu_count() or 1)):g}"

IMAGE = "python@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159"
HARNESS = """import sys, unittest, json, pathlib
sys.path.insert(0, '/workspace')
suite = unittest.defaultTestLoader.discover('/checks', pattern='test_*.py')
if pathlib.Path('/workspace/tests').is_dir():
 suite.addTests(unittest.TestLoader().discover('/workspace/tests', pattern='test_*.py'))
# One ordered stream: docker does not preserve ordering between stdout and stderr.
result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
sys.stderr.flush()
print('\\nPIPELINE_CHECK_RESULT=' + json.dumps({'tests': result.testsRun,
 'failures': len(result.failures), 'errors': len(result.errors),
 'skipped': len(result.skipped)}), flush=True)
sys.exit(0 if result.wasSuccessful() and result.testsRun > 0 and not result.skipped else 1)
"""


MARKER = re.compile(r"PIPELINE_CHECK_RESULT=(\{[^{}\n]*\})")
# A verbosity-2 line for a passing test (or one passing subtest).
_PASSING = re.compile(r"^\s*\S.* \.\.\. ok$")


def compact_check_output(output: str, limit: int) -> str:
    """Failure-focused view of a check run for models and revision feedback.

    The harness runs the whole repository suite at verbosity 2, so by the 19th autorun
    cycle a check printed about 250 "... ok" lines around the failures. The model-facing
    and feedback copies kept only a tail or a head slice, so the agent's own printed output
    (head) or the tracebacks (tail) were cut away (Nov 4-7 run: 16 Ornith sessions used up
    their iterations re-reading truncated output). This drops passing-test lines, then
    keeps head and tail around one marker. The full output stays in the durable check
    record; pass/fail is still decided only by ``parse_result``.
    """
    lines = (output or "").splitlines()
    kept = [x for x in lines if not _PASSING.match(x)]
    omitted = len(lines) - len(kept)
    text = "\n".join(kept)
    if omitted:
        text = f"[{omitted} passing test lines omitted]\n" + text
    if len(text) <= limit:
        return text
    marker = "\n...[{} characters omitted]...\n"
    room = max(0, limit - len(marker.format(len(text))))
    head = room * 2 // 5  # status lines and the agent's own prints come first
    tail = room - head  # tracebacks and the summary come last
    return text[:head] + marker.format(len(text) - head - tail) + (text[-tail:] if tail else "")


def parse_result(returncode: int, output: str):
    """Fail closed: exactly one marker, a zero exit and a clean summary are all required.

    The marker may be preceded by interleaved output on its line; a second marker
    (for example one printed by generated code) fails the check.
    """
    markers = MARKER.findall(output)
    try:
        summary = json.loads(markers[0]) if len(markers) == 1 else {}
    except json.JSONDecodeError:
        summary = {}
    passed = (
        returncode == 0
        and summary.get("tests", 0) > 0
        and summary.get("failures") == summary.get("errors") == 0
        and summary.get("skipped") == 0
    )
    return passed, summary


class DockerSandbox:
    def __init__(self, image=IMAGE, timeout=60):
        self.image = image
        self.timeout = timeout

    def check(self, workspace: Path, checks_dir: Path) -> CheckResult:
        name = "pipeline-check-" + uuid.uuid4().hex
        args = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            "none",
            "--user",
            "1000:1000",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "128",
            "--memory",
            "512m",
            "--memory-swap",
            "512m",
            # Below the cgroup cap: runaway candidate allocations raise MemoryError in the
            # container instead of invoking the kernel OOM killer (whose counter the pool
            # guard treats as fatal; ctx-compare-1 lost 8 runs to one such kill).
            "--ulimit",
            "data=402653184:402653184",
            "--cpus",
            cpu_limit(2),
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=32m",
            "--mount",
            f"type=bind,src={workspace.resolve()},dst=/workspace,readonly",
            "--mount",
            f"type=bind,src={checks_dir.resolve()},dst=/checks,readonly",
            "--label",
            "pipeline_agents.check=1",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            self.image,
            # In-container deadline: if the docker CLI client is killed (supervisor
            # cancellation, SIGKILL), the container still terminates itself.
            "timeout",
            "-s",
            "KILL",
            str(self.timeout + 5),
            "python",
            "-I",
            "-c",
            HARNESS,
        ]
        start = time.monotonic()
        try:
            r = subprocess.run(
                args,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=self.timeout,
            )
            output = r.stdout[-30_000:]
            passed, summary = parse_result(r.returncode, output)
            return CheckResult(
                passed,
                output,
                time.monotonic() - start,
                {"image": self.image, "exit_code": r.returncode, **summary},
            )
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "stop", "-t", "1", name], capture_output=True, timeout=10)
            return CheckResult(
                False,
                "Acceptance check timed out",
                time.monotonic() - start,
                {"timeout": True, "image": self.image},
            )

    def run_program(self, code: str, timeout: int = 30):
        """Run one untrusted Python program (e.g. a model's numerical computation) with the
        same isolation as acceptance checks. Returns (exit_code or None on timeout,
        output). Model output is never evaluated on the host."""
        import tempfile

        name = "pipeline-prog-" + uuid.uuid4().hex
        with tempfile.TemporaryDirectory(prefix="pipeline-prog-") as tmp:
            (Path(tmp) / "prog.py").write_text(code)
            Path(tmp).chmod(0o755)
            (Path(tmp) / "prog.py").chmod(0o644)
            args = [
                "docker", "run", "--rm", "--name", name, "--network", "none",
                "--user", "1000:1000", "--read-only", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--pids-limit", "64",
                "--memory", "256m", "--memory-swap", "256m",
                "--ulimit", "data=201326592:201326592", "--cpus", cpu_limit(1),
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=8m",
                "--mount", f"type=bind,src={Path(tmp).resolve()},dst=/prog,readonly",
                "-e", "PYTHONDONTWRITEBYTECODE=1", self.image,
                "timeout", "-s", "KILL", str(timeout + 2), "python", "-I", "/prog/prog.py",
            ]  # fmt: skip
            try:
                r = subprocess.run(args, text=True, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, timeout=timeout + 15)  # fmt: skip
                return r.returncode, r.stdout[-20_000:]
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "stop", "-t", "1", name], capture_output=True,
                               timeout=10)  # fmt: skip
                return None, "program timed out"
