"""A direct plan for small validated goals (2026-11-19, D191): an explicit, measured option.

Measured on 2026-11-17/18: planning (16 sessions, mean 39 minutes) and plan review (4.5 h) took
more 27B time than implementation and code review together, for goals of one or two items. A
generated goal has already been through a fresh-context review of its specification, an
isolated author who wrote visible and hidden tests against a reference implementation, and
deterministic validation (the visible tests fail on main and pass on the reference).

For such a goal with ``max_items`` 1 this builds the one-item plan deterministically: the item's
objective is the goal's description (requirements, conventions, research background), its scope
the library files the description names (or the closest by name), and its checks **the goal's
visible tests** (``visible_checks``: everything above the hidden marker; the hidden part is never
copied). No 27B planner or plan reviewer runs. Verification is unchanged: the objective is
verified against all of the goal's tests, hidden ones included, on the integrated main.

What changes, stated rather than hidden: the implementer sees the validated visible tests the
planner would have seen and usually adapted, instead of planner-written tests; no plan review
looks at the scope; the item goes to the worker tier (escalation to a manager on failure is
unchanged). The hidden tests stay invisible to every model, as before.

It is off unless a run root's configuration says ``"direct_plans": "on"`` or ``"ab"`` (by a hash
of the goal key, half of the eligible goals take the direct plan, so the two paths can be
compared on time to verification and on verification outcome). Every choice is recorded in
``plans/<key>/fast-path.json``.
"""

import hashlib
import json
import re
from pathlib import Path

from ..context_pack import HIDDEN_MARKER, visible_checks
from ..durable import atomic_json

MIN_VISIBLE_TESTS = 2


def eligible(raw: dict) -> str | None:
    """Why a goal record may not take the direct plan, or None."""
    gen = raw.get("generated")
    if not isinstance(gen, dict) or not gen.get("kept_tests"):
        return "not a validated generated goal"
    if int(raw.get("max_items") or 0) != 1:
        return "more than one work item"
    if raw.get("continues"):
        return "continues a blocked objective"
    acceptance = str(raw.get("acceptance") or "")
    if HIDDEN_MARKER not in acceptance:
        return "no hidden tests"
    visible = visible_checks(acceptance)
    if len(re.findall(r"^\s*def test_", visible, re.M)) < MIN_VISIBLE_TESTS:
        return f"fewer than {MIN_VISIBLE_TESTS} visible tests"
    return None


def arm(cfg: dict, raw: dict) -> tuple[str, str]:
    """("direct" | "planned", reason)."""
    mode = str(cfg.get("direct_plans") or "off")
    if mode not in ("on", "ab"):
        return "planned", "direct plans are off for this root"
    why = eligible(raw)
    if why:
        return "planned", why
    if mode == "ab":
        bit = int(hashlib.sha256(raw["key"].encode()).hexdigest(), 16) % 2
        return ("direct", "A/B arm (hash of the key)") if bit else (
            "planned", "A/B arm (hash of the key)")
    return "direct", "direct plans are on for this root"


_PATH = re.compile(r"(?<![\w/.])([A-Za-z_]\w*(?:/[A-Za-z_]\w*)*\.py)\b")
_DOTTED = re.compile(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)")


def new_modules(sources: dict, text: str) -> list[str]:
    """D205: library modules the text names (``pkg/mod.py`` or ``pkg.mod``) that do not exist
    yet, under a package directory that does (live 2026-11-20: both direct-plan goals created a
    module, ``numkit/student_t.py`` and ``numkit/spanning_infer.py``, and were scoped to unrelated
    existing files). Test files are never library scope."""
    packages = {str(Path(p).parent) for p in sources if "/" in p}
    candidates = set(_PATH.findall(text))
    for dotted in _DOTTED.findall(text):
        parts = dotted.split(".")
        candidates.update("/".join(parts[:k]) + ".py" for k in range(2, len(parts) + 1))
    out = []
    for path in sorted(candidates):
        name = Path(path).name
        if path in sources or path.startswith("tests/") or "/tests/" in path:
            continue
        if name.startswith("test_") or name == "conftest.py":
            continue
        if str(Path(path).parent) in packages:
            out.append(path)
    return out


_QUOTED = re.compile(r"`\s*([A-Za-z_]\w*)")


def _quoted_definitions(sources: dict, text: str) -> list[str]:
    """D251: files defining a top-level name the text quotes as code (`ChainLog`,
    `ChainLog.__init__(...)`: the identifier that opens a backticked span), by first mention."""
    quoted: dict[str, int] = {}
    for m in _QUOTED.finditer(text):
        quoted.setdefault(m.group(1), m.start())
    at = {}
    for path, source in sources.items():
        names = re.findall(r"^(?:def|class)\s+([A-Za-z_]\w*)", source, re.M)
        hits = [quoted[n] for n in names if n in quoted]
        if hits:
            at[path] = min(hits)
    return sorted(at, key=lambda p: (at[p], p))


def scope_for(sources: dict, description: str, title: str) -> list[str]:
    """Library files the description names (by path or module), new modules it names under an
    existing package (D205), else the files defining a name it uses, else the file whose name
    shares most words with the title; then (D251) files defining a name it quotes as code, which
    an explicitly named module no longer hides. New modules first, at most four."""
    text = description + " " + title
    created = new_modules(sources, text)
    named = [p for p in sources if p in text or p.removesuffix(".py").replace("/", ".") in text]
    if not named and not created:
        words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text))
        for path, source in sources.items():
            defined = set(re.findall(r"^(?:def|class)\s+([A-Za-z_]\w*)", source, re.M))
            if defined & words:
                named.append(path)
    quoted = [p for p in _quoted_definitions(sources, text) if p not in named]
    if not named and not created and not quoted:
        title_words = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", title)}

        def score(path):
            return len(title_words & {w.lower() for w in re.findall(r"[A-Za-z]{3,}", path)})

        best = max(sources, key=score) if sources else None
        if best and score(best):
            named = [best]
    scope = created + [p for p in sorted(set(named)) if p not in created]
    scope += [p for p in quoted if p not in scope]
    return scope[:4]


_TEST_PATH = re.compile(r"(?<![\w/.])((?:[A-Za-z_]\w*/)*tests?/[\w/]*\.py)\b")


def named_test_files(root: Path, base: str, text: str) -> list[str]:
    """D239: repository test files the description names by exact path and that exist at
    ``base`` (live 11-21: a goal repairing tests/test_effective_n.py was scoped to the library
    file, which the sources exclude by design, and its implementer could not write the file)."""
    from .driver import config, git, layout_of
    from .workspace import load_tree

    found = sorted(set(_TEST_PATH.findall(text)))
    if not found:
        return []
    tree = load_tree(Path(root) / "repo.git", git(Path(root) / "repo.git", "rev-parse", base),
                     layout_of(config(root)))
    return [p for p in found if p in tree]


def package_exports(sources: dict, tests: str) -> list[str]:
    """D268: package ``__init__.py`` files the visible tests need changed: a name used through the
    package (``pkg.name``, ``from pkg import name``) that the package's ``__init__.py`` does not
    provide and that is not a submodule of it (live 11-24: a direct plan's scope lacked
    numkit/__init__.py although its visible test asserted the package export)."""
    out = []
    for init in sorted(p for p in sources if p.endswith("/__init__.py")):
        pkg_dir = init[: -len("/__init__.py")]
        pkg = pkg_dir.replace("/", ".")
        provided = set(re.findall(r"\b([A-Za-z_]\w*)\b", sources[init]))
        submodules = {Path(p).stem for p in sources if Path(p).parent.as_posix() == pkg_dir}
        # names re-exported by `from .mod import *` / `from pkg.mod import *` (voluptuous)
        for star in re.findall(rf"^\s*from (?:\.|{re.escape(pkg)}\.)(\w+) import \*", sources[init],
                               re.M):  # fmt: skip
            provided |= set(re.findall(r"\b([A-Za-z_]\w*)\b",
                                       sources.get(f"{pkg_dir}/{star}.py", "")))
        code = "\n".join(line for line in tests.splitlines()  # module paths are not exports
                         if not re.match(r"\s*(from|import)\s", line))
        used = set(re.findall(rf"(?<![\w.]){re.escape(pkg)}\.([A-Za-z_]\w*)", code))
        for m in re.finditer(rf"^\s*from {re.escape(pkg)} import ([^\n#]+)", tests, re.M):
            used |= {n.strip().split(" as ")[0].strip("() ") for n in m.group(1).split(",")}
        used -= {"__all__", "__name__", "__file__", "__version__", ""}
        needed = {n for n in used if n not in provided and n not in submodules}
        if needed or (f"{pkg}.__all__" in tests and used - provided - submodules):
            out.append(init)
    return out


def direct_plan(root: Path, goal, base: str, reason: str) -> dict:
    """The approved one-item outcome ``adopt_plan`` records (and ``plans/<key>/outcome.json``)."""
    from .goalgen import _main_sources

    sources = _main_sources(root, base)
    scope = scope_for(sources, goal.description, goal.title)
    tests_named = named_test_files(root, base, goal.description)
    scope = (tests_named + [p for p in scope if p not in tests_named])[:4]
    # D268: an export the visible tests require; the cap of four does not drop it
    scope += [p for p in package_exports(sources, visible_checks(goal.acceptance))
              if p not in scope]
    if not scope:
        raise ValueError("the description names no library file: plan it normally")
    tests = visible_checks(goal.acceptance)
    item = {"key": f"{goal.key}-direct"[:60], "title": goal.title[:100], "kind": "feature",
            "objective": goal.description.rstrip() + (
                "\n\nThe acceptance tests below were written and validated with the goal (they "
                "fail on main and pass on a reference implementation). Further tests of the "
                "same requirements, which you do not see, decide the goal: implement every "
                "requirement as stated, not only what the visible tests exercise."),
            "scope": scope, "tests": tests, "holdout": "", "provides": [], "uses": [],
            "tier": "worker", "claims": [], "depends_on": []}  # fmt: skip
    outcome = {"approved": True, "goal": goal.key, "round": 0, "label": "direct plan (D191)",
               "summary": f"one item over {', '.join(scope)}; checks: the goal's validated "
                          f"visible tests; {reason}", "items": [item], "direct": True,
               "rounds": [{"round": 0, "plan_status": "direct", "items": 1}]}  # fmt: skip
    atomic_json(Path(root) / "plans" / goal.key / "outcome.json",
                {k: v for k, v in outcome.items() if k != "items"} | {
                    "items": [{k: item[k] for k in ("key", "title", "scope", "tier")}]})
    return outcome


def record_choice(root: Path, key, choice, reason, raw):
    atomic_json(Path(root) / "plans" / key / "fast-path.json",
                {"arm": choice, "reason": reason, "eligible": eligible(raw) is None,
                 "max_items": raw.get("max_items")})  # fmt: skip
    return json.dumps({"arm": choice, "reason": reason})
