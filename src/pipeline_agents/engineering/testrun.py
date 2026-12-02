"""Sandboxed test runs with per-test outcomes (ADR-044).

The acceptance sandbox (``sandbox.DockerSandbox.check``) answers one question: did every
check pass. Changing an existing repository needs more: *which* tests failed, whether they
already failed before the change, and the ability to run only the tests a change reaches.

``TestSandbox.run`` executes selected test files (or a whole test directory) of a
materialized tree in a container with the acceptance sandbox's isolation (no network,
read-only mounts, non-root, no capabilities, bounded memory, CPU, PIDs and time) and returns
a ``TestReport`` with one outcome per test. unittest and pytest suites report through the
same marker, with ids in one form (``tests/test_x.py::Class::test_name``).

``compare`` turns a baseline report and a candidate report into the regression verdict:
tests fixed, tests broken, tests that fail in both (not the change's fault).

Fail closed: no marker, two markers, a timeout or a nonzero exit without failures all make
the report ``ok = False``. As in the acceptance sandbox, the harness runs in the same
interpreter as the code under test; a hostile test could forge its report. The per-run
nonce only rules out accidental collisions.
"""

import io
import json
import re
import secrets
import subprocess
import tarfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..config import CONFIG
from ..sandbox import IMAGE, cpu_limit

# sandbox/engineering/Dockerfile (pytest, git); ``sandbox.engineering_image`` in pipeline.toml
ENGINEERING_IMAGE = CONFIG["sandbox"]["engineering_image"]
OUTPUT_BYTES = 200_000
# The harness's result lines (test outcomes, fault-probe data): kept whole whatever the size
# of the rest of the output (2026-11-14: on mistune's 1,327-test suite the probe line fell
# outside the last OUTPUT_BYTES and the probes of 8 of 40 commits "did not run").
MARKER_LINE = re.compile(r"^PIPELINE_(?:TEST_OUTCOMES|PROBE)_[0-9a-f]+=.*$", re.M)


def bounded_output(text: str, limit: int = OUTPUT_BYTES) -> str:
    """The last ``limit`` characters of a run's output, plus any complete marker line that
    starts before them (appended once, in order)."""
    if len(text) <= limit:
        return text
    cut = len(text) - limit
    lost = [m.group(0) for m in MARKER_LINE.finditer(text) if m.start() < cut]
    tail = text[cut:]
    nl = tail.find("\n")
    if lost and nl >= 0:
        tail = tail[nl + 1:]  # never keep a cut-off fragment of a marker line
    return tail + ("\n" + "\n".join(lost) + "\n" if lost else "")
FAILING = ("fail", "error")

HARNESS = r"""
import json, os, sys, time
sys.dont_write_bytecode = True
spec = json.loads(os.environ["PIPELINE_TEST_SPEC"])
for p in reversed(spec["paths"]):
    if os.path.isdir(p):
        sys.path.insert(0, p)
outcomes, causes, started = {}, {}, time.time()
subfailed = set()  # D235: tests with a failed subtest (pytest 9 reports them before the test)
probe_plugins, probe_finish, probe_wrap = [], None, None

def where(path):
    # a frame's file as a tree path ("checks/<file>" for acceptance files outside the tree)
    path = str(path)
    if path.startswith(spec["root"].rstrip("/") + "/"):
        return path[len(spec["root"].rstrip("/")) + 1:]
    if path.startswith("/checks/"):
        return "checks/" + path[len("/checks/"):]
    return path

def cause(node, message, path, line):
    # why a test failed (D107): the exception and the innermost frame that raised it
    causes[node] = {"message": str(message)[:400], "path": where(path), "line": line}
# PIPELINE_PROBE_SETUP

import signal, threading
finishing = threading.Lock()
real_stdout = os.dup(1)
limit = float(spec.get("test_timeout") or 0)  # D161: per-test time limit (seconds)
budget = float(spec.get("budget") or 0)  # D161: report before the container is killed
current = [None, 0.0]  # the running test and when its phase started
timed_out, stopped = [], [None]
LIMIT_TEXT = "Timeout: the test did not finish within %d s (it hangs or is too slow)"

def finish(code):
    if not finishing.acquire(blocking=False):  # the watchdog and the runner: one report
        return
    if probe_finish is not None:
        try:
            probe_finish()
        except Exception:
            pass
    sys.stdout.flush(); sys.stderr.flush()
    data = "{}"
    for _ in range(5):
        try:
            data = json.dumps({"outcomes": dict(outcomes), "causes": dict(causes),
                               "exit": code, "seconds": round(time.time() - started, 2),
                               "timed_out": list(dict.fromkeys(timed_out)),
                               "stopped": stopped[0]})
            break
        except RuntimeError:  # changed by the runner thread while copied
            time.sleep(0.05)
    # to the original standard output: the watchdog may report while pytest captures fd 1
    os.write(real_stdout, ("\nPIPELINE_TEST_OUTCOMES_" + spec["nonce"] + "=" + data
                           + "\n").encode())
    os._exit(0 if code == 0 else 1)

class PipelineTestTimeout(BaseException):
    # BaseException: a test's own ``except Exception`` does not swallow the time limit
    pass

def on_alarm(signum, frame):
    node = current[0]
    if node is None:
        return
    timed_out.append(node)
    if spec["style"] == "pytest":
        import pytest
        pytest.fail(LIMIT_TEXT % limit, pytrace=False)
    raise PipelineTestTimeout(LIMIT_TEXT % limit)

def arm(node):
    current[0], current[1] = node, time.time()
    if limit:
        signal.setitimer(signal.ITIMER_REAL, limit)

def disarm():
    if limit:
        signal.setitimer(signal.ITIMER_REAL, 0)
    current[0] = None

def stop(reason):
    # D161 backstop: the alarm did not free the test (a hang in C code or in cleanup), or
    # the run's own budget is spent: report what ran instead of being killed silently.
    node = current[0]
    stopped[0] = reason
    if node is not None:
        timed_out.append(node)
        outcomes[node] = "fail"
        causes.setdefault(node, {"message": LIMIT_TEXT % limit if reason == "hang" else
                                 "the run reached its time limit during this test",
                                 "path": "", "line": None})
    finish(1)

def watchdog():
    while True:
        time.sleep(0.5)
        now = time.time()
        if budget and now - started > budget:
            stop("budget")
        node, since = current
        if node is not None and limit and now - since > limit + 15:
            stop("hang")

if limit:
    signal.signal(signal.SIGALRM, on_alarm)
if limit or budget:
    threading.Thread(target=watchdog, daemon=True).start()

if spec["style"] == "pytest":
    import pytest

    def normal(node):
        # one id form for every runner; acceptance files (outside the tree) get "checks/"
        while node.startswith("../"):
            node = node[3:]
        file = node.split("::", 1)[0]
        base = os.path.basename(file)
        if file.startswith("/checks/") or (
                not file.startswith("checks/")
                and not os.path.exists(os.path.join(spec["root"], file))
                and os.path.exists(os.path.join("/checks", base))):
            return "checks/" + base + node[len(file):]
        return node

    class Plugin:
        # D161: every phase (setup, call, teardown) of every run of a test, probe reruns
        # included, is under the per-test time limit
        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_setup(self, item):
            arm(normal(item.nodeid))
            try:
                return (yield)
            finally:
                disarm()

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_call(self, item):
            arm(normal(item.nodeid))
            try:
                return (yield)
            finally:
                disarm()

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_teardown(self, item, nextitem):
            arm(normal(item.nodeid))
            try:
                return (yield)
            finally:
                disarm()

        def pytest_runtest_logreport(self, report):
            node = normal(report.nodeid)
            crash = getattr(report.longrepr, "reprcrash", None) if report.failed else None
            if crash is not None and node not in causes:
                cause(node, crash.message, crash.path, crash.lineno)
            if report.when == "call":
                outcome = {"passed": "pass", "failed": "fail",
                           "skipped": "skip"}[report.outcome]
                # D235: under pytest 9 a failing subtest reports "call failed" and the test's
                # own report "call passed" comes after it: a failed subtest fails the test
                if "Subtest" in type(report).__name__:
                    if outcome == "fail":
                        subfailed.add(node)
                    outcomes.setdefault(node, "pass")
                    if outcome != "fail":
                        return
                outcomes[node] = "fail" if node in subfailed else outcome
            elif report.failed:
                outcomes[node] = "error"
            elif report.skipped and report.when == "setup":
                outcomes[node] = "skip"

        def pytest_collectreport(self, report):
            if report.failed:
                node = normal(report.nodeid) or "collection"
                outcomes[node] = "error"
                text = str(report.longrepr)
                errors = [ln.strip() for ln in text.splitlines()
                          if ln.strip().startswith("E ") or "Error" in ln.split(":", 1)[0]]
                message = errors[-1][2:].strip() if errors and errors[-1].startswith("E ") else (
                    errors[-1] if errors else text[-300:])
                if node not in causes:
                    cause(node, message, report.fspath, None)

    os.chdir(spec["root"])
    args = ["-q", "--no-header", "-p", "no:cacheprovider", "--tb=short", "-rN",
            "--continue-on-collection-errors",
            "--rootdir=" + spec["root"], "--basetemp=/tmp/pytest", *spec["args"]]
    targets = [t["file"] + ("::" + t["only"].replace(".", "::") if t.get("only") else "")
               for t in spec["targets"]]
    code = pytest.main(args + targets + spec["extra"], plugins=[Plugin(), *probe_plugins])
    finish(int(code))

import unittest

class Result(unittest.TextTestResult):
    names = {}

    def _id(self, test):
        tid = test.id()
        module, _, rest = tid.partition(".")
        if module == "unittest" and "_FailedTest" in tid:  # import or load failure
            return self.names.get(tid.rsplit(".", 1)[-1], tid)
        return self.names.get(module, module) + "::" + rest.replace(".", "::")

    def startTest(self, test):
        super().startTest(test); arm(self._id(test))

    def stopTest(self, test):
        disarm(); super().stopTest(test)

    def addSuccess(self, test):
        super().addSuccess(test); outcomes.setdefault(self._id(test), "pass")

    def _cause(self, test, err):
        tb = err[2]
        while tb is not None and tb.tb_next is not None:
            tb = tb.tb_next
        if tb is not None and self._id(test) not in causes:
            cause(self._id(test), "%s: %s" % (err[0].__name__, err[1]),
                  tb.tb_frame.f_code.co_filename, tb.tb_lineno)

    def addFailure(self, test, err):
        super().addFailure(test, err); outcomes[self._id(test)] = "fail"; self._cause(test, err)

    def addError(self, test, err):
        super().addError(test, err); outcomes[self._id(test)] = "error"; self._cause(test, err)

    def addSkip(self, test, reason):
        super().addSkip(test, reason); outcomes[self._id(test)] = "skip"

    def addExpectedFailure(self, test, err):  # D238: an expected failure did not pass
        super().addExpectedFailure(test, err); outcomes[self._id(test)] = "skip"

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test); outcomes[self._id(test)] = "fail"

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            outcomes[self._id(test)] = "fail"

def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item

loader, suite = unittest.TestLoader(), unittest.TestSuite()
files = []
for t in spec["targets"]:
    path = os.path.join(spec["root"], t["file"])
    if os.path.isdir(path):
        for base, _dirs, names in sorted(os.walk(path)):
            for n in sorted(names):
                if n.startswith("test_") and n.endswith(".py"):
                    files.append((os.path.relpath(os.path.join(base, n), spec["root"]), None))
    else:
        files.append((t["file"], t.get("only")))
for extra in spec["extra"]:
    for n in sorted(os.listdir(extra)):
        if n.startswith("test_") and n.endswith(".py"):
            files.append((os.path.join(extra, n), None))
for rel, only in files:
    full = rel if os.path.isabs(rel) else os.path.join(spec["root"], rel)
    module = os.path.basename(full)[:-3]
    shown = "checks/" + os.path.basename(full) if os.path.isabs(rel) else rel
    Result.names[module] = shown
    if not os.path.isfile(full):
        outcomes[shown] = "error"
        print("ERROR: no such test file: " + shown)
        continue
    found = loader.discover(os.path.dirname(full), pattern=os.path.basename(full),
                            top_level_dir=os.path.dirname(full))
    for test in flatten(found):
        if only is None or test.id().partition(".")[2] == only or (
                test.id().partition(".")[2].startswith(only + ".")):
            if probe_wrap is not None:
                probe_wrap(test, Result._id(Result, test))
            suite.addTest(test)
result = unittest.TextTestRunner(stream=sys.stdout, verbosity=1, resultclass=Result).run(suite)
finish(0 if result.wasSuccessful() and result.testsRun > 0 else 1)
"""


@dataclass(frozen=True)
class Profile:
    """How a target repository's tests are run (operator configuration)."""

    style: str = "unittest"  # or "pytest"
    image: str = IMAGE
    paths: tuple = ("", "src", "tests")  # sys.path entries relative to the tree
    args: tuple = ()  # extra runner arguments (pytest: e.g. ("-m", "not docker"))
    memory_mb: int = 1024
    cpus: int = 4
    pids: int = 256
    tmpfs_mb: int = 128
    timeout: int = 300
    # D161: seconds one test (each phase of each run) may take; a hanging test fails alone
    # instead of the whole run timing out without results (live 2026-11-17: every test run
    # of cachetools' repair sessions took the full 305 s and reported nothing)
    test_timeout: int = 60

    @classmethod
    def from_dict(cls, data):
        data = dict(data or {})
        for key in ("paths", "args"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)


@dataclass
class TestReport:
    __test__ = False  # not a pytest test class

    ok: bool  # the run completed and reported, and nothing failed
    outcomes: dict = field(default_factory=dict)  # test id -> pass | fail | error | skip
    output: str = ""
    elapsed: float = 0.0
    exit_code: int | None = None
    timed_out: bool = False
    reported: bool = False  # exactly one valid marker was found
    probe: dict | None = None  # fault-probe marker data (faultprobe), when a probe ran
    # test id -> {message, path, line}: the exception of a failed test and where it was raised
    causes: dict = field(default_factory=dict)
    # D161: failing tests that exceeded the per-test time limit, and why the harness stopped
    # the run early ("hang": a test the limit could not interrupt; "budget": the run's time)
    timed_out_tests: list = field(default_factory=list)
    stopped: str | None = None

    @property
    def failing(self):
        return sorted(t for t, o in self.outcomes.items() if o in FAILING)

    @property
    def counts(self):
        out = {"pass": 0, "fail": 0, "error": 0, "skip": 0}
        for o in self.outcomes.values():
            out[o] = out.get(o, 0) + 1
        return out

    def summary(self):
        c = self.counts
        text = f"{c['pass']} passed, {c['fail']} failed, {c['error']} errors, {c['skip']} skipped"
        if self.timed_out_tests:
            text += (f"; {len(self.timed_out_tests)} test(s) did not finish within the "
                     "per-test time limit (see their failures)")
        if self.stopped == "hang":
            text += "; the run was stopped at a test that could not be interrupted"
        elif self.stopped == "budget":
            text += "; the run reached its time limit and was stopped (later tests did not run)"
        if self.timed_out:
            text += "; TIMED OUT (the run was killed at its time limit without a report)"
        elif not self.reported:
            text += "; the run did not report (crash or forged marker)"
        return text + f" in {self.elapsed:.0f} s"

    def as_record(self):
        return {"ok": self.ok, "outcomes": self.outcomes, "elapsed": round(self.elapsed, 2),
                "exit_code": self.exit_code, "timed_out": self.timed_out,
                "reported": self.reported, "timed_out_tests": self.timed_out_tests,
                "stopped": self.stopped, "output": self.output[-20_000:]}  # fmt: skip


def materialize(repo: Path | None, commit: str | None, overlay: dict, target: Path):
    """Write a tree for execution: the commit's full archive (binary fixtures included),
    then the overlay (path -> text, or None to delete). Paths are validated."""
    from .workspace import safe_path

    target.mkdir(parents=True, exist_ok=True)
    if repo is not None:
        from ..repomap import _git

        data = _git(repo, "archive", "--format=tar", commit, text=False)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(target, filter="data")
    for path, text in overlay.items():
        if not safe_path(path):
            raise ValueError(f"Unsafe path: {path}")
        file = target / path
        if text is None:
            file.unlink(missing_ok=True)
            continue
        for ancestor in file.parents:
            if ancestor == target:
                break
            if ancestor.is_symlink():
                raise ValueError("Symlink escape rejected")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    return target


_PYTEST_PROGRESS = re.compile(r"^[.sxFE]+\s+\[\s*\d+%\]$")
_UNITTEST_PROGRESS = re.compile(r"^[.sxFEu]{4,}$")


def compact_output(output: str, limit: int) -> str:
    """Failure-focused view of a test run: progress lines dropped, head and tail kept."""
    kept = [x for x in (output or "").splitlines()
            if not _PYTEST_PROGRESS.match(x.strip()) and not _UNITTEST_PROGRESS.match(x.strip())
            and "PIPELINE_TEST_OUTCOMES_" not in x]  # fmt: skip
    text = "\n".join(kept).strip()
    if len(text) <= limit:
        return text
    marker = "\n...[{} characters omitted]...\n"
    room = max(0, limit - len(marker.format(len(text))))
    head = room // 3
    return text[:head] + marker.format(len(text) - room) + text[-(room - head):]


class TestSandbox:
    """Runs a profile's tests on a materialized tree. ``runner`` is injectable for tests
    (it receives the docker argument list and the timeout, and returns (exit code or None
    on timeout, output))."""

    __test__ = False

    def __init__(self, profile: Profile | None = None, runner=None):
        self.profile = profile or Profile()
        self.runner = runner or self._docker

    @staticmethod
    def _docker(args, timeout, name):
        try:
            r = subprocess.run(args, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=timeout, errors="replace")
            return r.returncode, bounded_output(r.stdout)
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["docker", "stop", "-t", "1", name], capture_output=True, timeout=20)
            partial = exc.stdout or ""
            if isinstance(partial, bytes):
                partial = partial.decode(errors="replace")
            return None, bounded_output(partial)

    def command(self, workspace: Path, checks_dir: Path | None, spec: dict, name: str):
        p = self.profile
        harness = HARNESS
        if spec.get("probe"):
            if spec["probe"].get("kind") == "degeneracy":  # D215
                from .rejectability import DEGENERACY_SETUP as setup
            else:
                from .faultprobe import PROBE_SETUP as setup

            harness = HARNESS.replace("# PIPELINE_PROBE_SETUP", setup, 1)
        args = [
            "docker", "run", "--rm", "--name", name, "--network", "none",
            "--user", "1000:1000", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--pids-limit", str(p.pids),
            "--memory", f"{p.memory_mb}m", "--memory-swap", f"{p.memory_mb}m",
            "--ulimit", f"data={int(p.memory_mb * 0.8) * 2**20}:{int(p.memory_mb * 0.8) * 2**20}",
            "--cpus", cpu_limit(p.cpus),
            "--tmpfs", f"/tmp:rw,exec,nosuid,size={p.tmpfs_mb}m,uid=1000,gid=1000",
            "--mount", f"type=bind,src={workspace.resolve()},dst=/workspace,readonly",
        ]  # fmt: skip
        if checks_dir is not None:
            args += ["--mount", f"type=bind,src={checks_dir.resolve()},dst=/checks,readonly"]
        args += ["--label", "pipeline_agents.check=1", "-e", "HOME=/tmp",
                 "-e", "PIPELINE_TEST_SPEC=" + json.dumps(spec), p.image,
                 "timeout", "-s", "KILL", str(p.timeout + 5), "python", "-I", "-c", harness]
        return args

    def run(self, workspace: Path, targets=None, checks_dir: Path | None = None,
            probe: dict | None = None) -> TestReport:
        """Run ``targets`` (test files or directories relative to the tree, each optionally
        ``{"file": ..., "only": "Class.method"}``; default: the ``tests`` directory) plus
        every ``test_*.py`` in ``checks_dir`` (acceptance tests the tree does not contain)."""
        p = self.profile
        if targets is None:
            targets = ["tests"] if (workspace / "tests").is_dir() else []
        normalized = [t if isinstance(t, dict) else {"file": t} for t in targets]
        nonce = secrets.token_hex(8)
        spec = {"style": p.style, "root": "/workspace", "nonce": nonce,
                "paths": ["/workspace" + ("/" + x if x else "") for x in p.paths],
                "targets": normalized, "args": list(p.args),
                "extra": ["/checks"] if checks_dir is not None else [],
                "test_timeout": p.test_timeout,
                "budget": max(p.timeout - 15, p.timeout * 0.9)}  # fmt: skip
        if probe:
            if p.style not in ("pytest", "unittest"):
                raise ValueError(f"fault probes do not support {p.style!r} profiles")
            spec["probe"] = probe
        name = "pipeline-test-" + uuid.uuid4().hex
        started = time.monotonic()
        code, output = self.runner(self.command(workspace, checks_dir, spec, name),
                                   p.timeout + 20, name)  # fmt: skip
        elapsed = time.monotonic() - started
        markers = re.findall(r"^PIPELINE_TEST_OUTCOMES_" + nonce + r"=(\{.*\})$", output, re.M)
        # a container killed by its own time limit (``timeout -s KILL``: 137) timed out too
        report = TestReport(False, output=output, elapsed=elapsed, exit_code=code,
                            timed_out=code is None or (code == 137 and elapsed >= p.timeout))
        if len(markers) == 1:
            try:
                data = json.loads(markers[0])
                outcomes = data["outcomes"]
                if isinstance(outcomes, dict) and all(
                        isinstance(k, str) and v in ("pass", "fail", "error", "skip")
                        for k, v in outcomes.items()):  # fmt: skip
                    report.outcomes, report.reported = outcomes, True
                    if isinstance(data.get("causes"), dict):
                        report.causes = data["causes"]
                    if isinstance(data.get("timed_out"), list):
                        report.timed_out_tests = sorted(
                            {t for t in data["timed_out"] if outcomes.get(t) in FAILING})
                    if data.get("stopped") in ("hang", "budget"):
                        report.stopped = data["stopped"]
            except (ValueError, KeyError, TypeError):
                pass
        if probe:
            from .faultprobe import parse_marker

            report.probe = parse_marker(output, nonce)
        counts = report.counts
        report.ok = (report.reported and code == 0 and counts["pass"] > 0
                     and not counts["fail"] and not counts["error"])  # fmt: skip
        return report


@dataclass
class Regression:
    fixed: list = field(default_factory=list)  # failing before, passing now
    broken: list = field(default_factory=list)  # passing before, failing or missing now
    still_failing: list = field(default_factory=list)  # failing before and now
    new_failing: list = field(default_factory=list)  # not in the baseline, failing now
    new_passing: list = field(default_factory=list)  # not in the baseline, passing now
    flaky: list = field(default_factory=list)  # failed once, passed every confirmation rerun

    @property
    def clean(self):
        """No test was broken and no new test fails."""
        return not self.broken and not self.new_failing

    def summary(self):
        parts = [f"{len(self.fixed)} fixed", f"{len(self.broken)} broken",
                 f"{len(self.new_failing)} new tests failing",
                 f"{len(self.new_passing)} new tests passing",
                 f"{len(self.still_failing)} failing before and after"]  # fmt: skip
        return ", ".join(parts)


def compare(baseline: dict, current: dict, ran=None) -> Regression:
    """Regression verdict from two outcome maps. ``ran`` limits the judgment to the test
    files that the current run was asked to run (a selective run says nothing about the
    rest). A baseline-passing test that is absent now counts as broken: a collection error
    or a deleted test must not look like success."""

    def considered(test):
        return ran is None or test.split("::", 1)[0] in ran

    out = Regression()
    for test, now in sorted(current.items()):
        before = baseline.get(test)
        if before is None:
            if now in FAILING:
                out.new_failing.append(test)
            elif now == "pass":
                out.new_passing.append(test)
        elif before in FAILING:
            (out.fixed if now == "pass" else out.still_failing).append(test)
        elif before == "pass" and (now in FAILING or now == "skip"):
            # D238: a test that passed and is skipped now (a skip, skipif or xfail mark, a
            # skipTest, an expectedFailure added by the change) must not look like success
            out.broken.append(test)
    for test, before in sorted(baseline.items()):
        if before == "pass" and test not in current and considered(test):
            out.broken.append(test)
    return out


REQUIRE = re.compile(r"^# pipeline-require-pass: (.+)$", re.M)


def required_tests(checks_text: str) -> list[str]:
    """Test ids an acceptance file declares must pass after the change (one or more
    ``# pipeline-require-pass: id, id`` comment lines): the repository's own tests that the
    task exists to fix. They are judged by the platform, not by the candidate."""
    out = []
    for line in REQUIRE.findall(checks_text or ""):
        out += [t.strip() for t in line.split(",") if t.strip()]
    return list(dict.fromkeys(out))


def require_header(tests) -> str:
    return "".join(f"# pipeline-require-pass: {t}\n" for t in tests)


@dataclass
class Evaluation:
    """A candidate tree judged against its base tree."""

    report: TestReport
    regression: Regression
    acceptance: dict  # outcomes of the acceptance checks (ids under "checks/")
    files: list  # test files that were run
    required_missing: list = field(default_factory=list)  # required tests not passing

    @property
    def acceptance_ok(self):
        return all(o == "pass" for o in self.acceptance.values())

    @property
    def passed(self):
        r = self.report
        return (r.reported and not r.timed_out and self.regression.clean
                and self.acceptance_ok and not self.required_missing
                and r.counts["pass"] > 0)  # fmt: skip

    def render(self, limit=3500) -> str:
        """The verdict for a model or a reviewer: what broke, then the failure output."""
        r, g = self.report, self.regression
        lines = [("PASSED: " if self.passed else "FAILED: ") + r.summary()]
        if self.acceptance:
            bad = sorted(t for t, o in self.acceptance.items() if o != "pass")
            lines.append(f"acceptance tests: {len(self.acceptance) - len(bad)} of "
                         f"{len(self.acceptance)} pass"
                         + (": failing " + ", ".join(bad[:10]) if bad else ""))  # fmt: skip
        if self.required_missing:
            lines.append("REQUIRED tests not passing yet (the task is to make them pass): "
                         + ", ".join(self.required_missing[:12]))  # fmt: skip
        if g.broken:
            lines.append(f"BROKEN by the change ({len(g.broken)} tests passed before): "
                         + ", ".join(g.broken[:12]) + (", ..." if len(g.broken) > 12 else ""))
        if g.new_failing:
            new = [t for t in g.new_failing if not t.startswith("checks/")]
            if new:
                lines.append(f"new tests failing ({len(new)}): " + ", ".join(new[:12]))
        if g.flaky:
            lines.append(f"failed once but passed {TestService.CONFIRM_RUNS} reruns (flaky, "
                         f"not counted): " + ", ".join(g.flaky[:8]))  # fmt: skip
        if g.fixed:
            lines.append(f"fixed ({len(g.fixed)}): " + ", ".join(g.fixed[:12])
                         + (", ..." if len(g.fixed) > 12 else ""))
        if g.still_failing:
            lines.append(f"{len(g.still_failing)} tests fail before and after the change "
                         "(not caused by it): " + ", ".join(g.still_failing[:6])
                         + (", ..." if len(g.still_failing) > 6 else ""))
        if not self.passed or g.still_failing:
            lines.append(compact_output(r.output, limit))
        return "\n".join(x for x in lines if x)

    def as_record(self):
        g = self.regression
        return {"passed": self.passed, "summary": self.report.summary(),
                "acceptance": self.acceptance, "files": self.files,
                "required_missing": self.required_missing,
                "regression": {"fixed": g.fixed, "broken": g.broken,
                               "still_failing": g.still_failing,
                               "new_failing": g.new_failing, "new_passing": g.new_passing,
                               "flaky": g.flaky},
                "report": self.report.as_record()}  # fmt: skip


class TestService:
    """Test runs for trees derived from one repository, with baseline outcomes cached per
    (tree, test file): a session's tenth run compares against the same base results as its
    first without re-running them, and the tree a task integrates is the next task's
    baseline."""

    __test__ = False

    def __init__(self, repo: Path, profile: Profile, work: Path, runner=None):
        self.repo, self.profile, self.work = Path(repo), profile, Path(work)
        self.sandbox = TestSandbox(profile, runner)
        self.work.mkdir(parents=True, exist_ok=True)

    def _git(self, *args):
        from ..repomap import _git

        return _git(self.repo, *args).strip()

    def tree(self, commit):
        return self._git("rev-parse", commit + "^{tree}")

    def test_files(self, commit, overlay=None, targets=None):
        """Test files under ``targets`` (default ``tests``) in the commit plus the overlay."""
        targets = [t.rstrip("/") for t in (targets or ["tests"])]
        names = set(self._git("ls-tree", "-r", "--name-only", commit).splitlines())
        for path, text in (overlay or {}).items():
            (names.add if text is not None else names.discard)(path)

        def is_test(path):
            base = path.rsplit("/", 1)[-1]
            return base.endswith(".py") and (base.startswith("test_") or base.endswith(
                "_test.py"))  # fmt: skip

        out = []
        for t in targets:
            if t in names:
                out.append(t)
            else:
                out += sorted(p for p in names if p.startswith(t + "/") and is_test(p))
        return list(dict.fromkeys(out))

    def run(self, commit, overlay=None, files=None, checks=None, probe=None) -> TestReport:
        """Run ``files`` (and acceptance ``checks``: name -> source) on commit + overlay;
        ``probe`` (faultprobe.probe_spec) also runs the fault probes."""
        import tempfile

        with tempfile.TemporaryDirectory(prefix="tree-", dir=self.work) as tmp:
            tmp = Path(tmp)
            tmp.chmod(0o755)
            workspace = materialize(self.repo, commit, overlay or {}, tmp / "workspace")
            checks_dir = None
            if checks:
                checks_dir = tmp / "checks"
                checks_dir.mkdir()
                for name, source in checks.items():
                    if "/" in name or not name.endswith(".py"):
                        raise ValueError(f"bad check file name: {name}")
                    (checks_dir / name).write_text(source)
            return self.sandbox.run(workspace, list(files or []), checks_dir, probe)

    def probe(self, commit, targets, files, checks=None, overlay=None):
        """Fault probes (faultprobe) of ``targets`` on ``commit`` + ``overlay``, through
        ``files`` and the acceptance ``checks``. Returns a ProbeReport; it never decides the
        gate."""
        from .faultprobe import analyze, probe_spec

        if not targets:
            return analyze({"faults": []}, [], "no changed function makes a call")
        if self.profile.style not in ("pytest", "unittest"):
            return analyze(None, targets, f"{self.profile.style} suites are not probed")
        report = self.run(commit, overlay, files, checks, probe=probe_spec(targets))
        note = "" if report.reported else "the probe run did not report"
        return analyze(report.probe, targets, note)

    def _cache_path(self, tree, file):
        import hashlib

        key = hashlib.sha1(f"{self.profile}|{file}".encode()).hexdigest()[:20]
        return self.work / "baseline" / tree / f"{key}.json"

    def baseline(self, commit, files) -> dict:
        """Outcomes of ``files`` on the unmodified commit (cached; one run for the misses)."""
        from ..durable import atomic_json

        tree = self.tree(commit)
        outcomes, missing = {}, []
        for file in files:
            path = self._cache_path(tree, file)
            if path.exists():
                outcomes.update(json.loads(path.read_text())["outcomes"])
            else:
                missing.append(file)
        if missing:
            report = self.run(commit, {}, missing)
            if not report.reported:
                raise RuntimeError("baseline test run did not report: "
                                   + compact_output(report.output, 600))  # fmt: skip
            for file in missing:
                mine = {t: o for t, o in report.outcomes.items()
                        if t == file or t.startswith(file + "::")}  # fmt: skip
                if not report.stopped:  # D161: a run stopped early is not a whole baseline
                    atomic_json(self._cache_path(tree, file), {"file": file, "outcomes": mine})
                outcomes.update(mine)
        return outcomes

    def remember(self, commit, overlay, files, report: TestReport):
        """Record a completed run of commit + overlay as the baseline of the resulting tree
        when that tree is known (``commit`` with an empty overlay)."""
        from ..durable import atomic_json

        if overlay or not report.reported or report.stopped:
            return
        tree = self.tree(commit)
        for file in files:
            mine = {t: o for t, o in report.outcomes.items()
                    if t == file or t.startswith(file + "::")}  # fmt: skip
            atomic_json(self._cache_path(tree, file), {"file": file, "outcomes": mine})

    def known_flaky(self) -> dict:
        """Flaky-test map recorded by ``confirm_broken`` (test id -> {"count", "last"}),
        read from ``work/flaky.json``; empty when the file is missing, unreadable, not
        valid JSON, or not an object."""
        try:
            value = json.loads((self.work / "flaky.json").read_text())
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def evaluate(self, commit, overlay=None, targets=None, checks=None,
                 base=None) -> Evaluation:  # fmt: skip
        """Run the tests of ``commit`` + ``overlay`` and compare them with the baseline of
        ``base`` (default: ``commit``): which tests the change fixed and which it broke."""
        base = base or commit
        required = required_tests("\n".join((checks or {}).values()))
        files = self.test_files(commit, overlay, targets)
        if targets is not None:  # a selective run always includes the required tests' files
            known = set(self.test_files(commit, overlay, None))
            for test in required:
                file = test.split("::", 1)[0]
                if file in known and file not in files:
                    files.append(file)
        at_base = set(self.test_files(base, None, targets))
        before = self.baseline(base, [f for f in files if f in at_base])
        report = self.run(commit, overlay, files, checks)
        self.remember(commit, overlay, files, report)
        acceptance = {t: o for t, o in report.outcomes.items() if t.startswith("checks/")}
        ran = set(files) if report.reported else set()
        regression = compare(before, {t: o for t, o in report.outcomes.items()
                                      if not t.startswith("checks/")}, ran)  # fmt: skip
        if checks and not acceptance:
            acceptance = {"checks/(none ran)": "error"}
        self.confirm_broken(commit, overlay, report, regression)
        missing = [t for t in required if report.outcomes.get(t) != "pass"]
        return Evaluation(report, regression, acceptance, files, missing)

    CONFIRM_RUNS = 2
    CONFIRM_LIMIT = 10

    def confirm_broken(self, commit, overlay, report, regression):
        """Rerun each test the change seems to have broken (it passed at the base and failed
        now), alone, ``CONFIRM_RUNS`` times on the same tree. A test that passes in every
        rerun is moved to ``regression.flaky``: the failure did not reproduce, so it is not
        evidence against the change (found live, 2026-11-13: a correct one-token fix was
        rejected for a time-dependent test in an unrelated module). A test that fails in any
        rerun stays broken; a missing test, a parametrized id, or more than CONFIRM_LIMIT
        broken tests are never excused."""
        candidates = [t for t in regression.broken if report.outcomes.get(t) in FAILING
                      and "[" not in t and "::" in t]  # fmt: skip
        if not candidates or len(regression.broken) > self.CONFIRM_LIMIT:
            return
        targets = [{"file": t.split("::", 1)[0], "only": t.split("::", 1)[1].replace("::", ".")}
                   for t in candidates]  # fmt: skip
        passing = set(candidates)
        for _ in range(self.CONFIRM_RUNS):
            rerun = self.run(commit, overlay, targets, None)
            passing &= {t for t in candidates if rerun.outcomes.get(t) == "pass"}
            if not passing:
                return
        regression.flaky = sorted(passing)
        if regression.flaky:
            from ..durable import atomic_json

            known = self.known_flaky()
            now = time.time()
            for test in regression.flaky:
                entry = known.get(test)
                if entry is None:
                    known[test] = entry = {"count": 1}
                else:
                    entry["count"] = entry.get("count", 0) + 1
                entry["last"] = now
            atomic_json(self.work / "flaky.json", known)
        regression.broken = [t for t in regression.broken if t not in passing]
