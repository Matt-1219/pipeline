"""Compositional experiments (2026-11-19): components, configurations, runs and lineage.

Sections IX-XI of the master prompt ask for experiments built from reusable components, with
distinct identities for A+B, A+C, A+B(p1)+D, ...; a failed combination must not discard the
valid components it used, and its failure must be classified. ``research_registry`` records
experiments as flat rows (methods, config, metrics) with no component identity; this module
adds the identities, in the strategy store (``runs/strategy/strategy.db``):

- **Components** (``exp_components``): ``name@version`` with kind (data, estimator, transform,
  model, metric), where it lives (root, symbol, commit), inputs, outputs, assumptions, the
  equation it implements and its source, a status (``verified``, ``integrated``,
  ``unverified``, ``hypothesis``, ``rejected``) and a provenance (``published``, ``derived``,
  ``original-hypothesis``). A component's status changes only by an explicit, recorded call:
  never because a configuration using it failed.
- **Configurations** (``exp_configurations``): an ordered list of (component, parameters); the
  id is a hash of that list, so the same combination is the same configuration whoever builds
  it. ``parent`` and ``change`` record the controlled substitution it makes from another.
- **Runs** (``exp_runs``): a configuration under a hypothesis, data conditions, seed and
  software revision, against a baseline configuration, with pre-registered criteria, metrics,
  their uncertainty, an outcome (``successful``, ``unsuccessful``, ``inconclusive``,
  ``invalid``, ``partially_successful``) and, when not successful, a failure class.
- **Reuse**: ``valid_components(config)`` lists the components of a configuration that remain
  usable after its runs (status unchanged and not implicated by a failure class that names
  them), ``lineage(config)`` the chain of substitutions, ``seen(config, data)`` whether an
  identical experiment already ran (Section X: no repetition without a reason).
"""

import hashlib
import json
import time
from pathlib import Path

from .store import StrategyStore

KINDS = ("data", "estimator", "transform", "model", "metric", "composition")
STATUS = ("verified", "integrated", "unverified", "hypothesis", "rejected")
PROVENANCE = ("published", "derived", "original-hypothesis")
OUTCOMES = ("successful", "unsuccessful", "inconclusive", "invalid", "partially_successful")
FAILURES = ("mathematics", "implementation", "assumptions", "parameters", "data",
            "integration", "instability", "evidence", "no_improvement")  # fmt: skip

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS exp_components(id TEXT PRIMARY KEY, name TEXT NOT NULL,
 version TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ({",".join(f"'{k}'" for k in KINDS)})),
 root TEXT, symbol TEXT, commit_id TEXT, inputs TEXT, outputs TEXT, assumptions TEXT,
 equation TEXT, status TEXT NOT NULL CHECK(status IN ({",".join(f"'{k}'" for k in STATUS)})),
 provenance TEXT NOT NULL CHECK(provenance IN ({",".join(f"'{k}'" for k in PROVENANCE)})),
 source TEXT, created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS exp_configurations(id TEXT PRIMARY KEY, label TEXT NOT NULL,
 spec TEXT NOT NULL, parent TEXT, change TEXT, created REAL);
CREATE TABLE IF NOT EXISTS exp_runs(id TEXT PRIMARY KEY, configuration TEXT NOT NULL
 REFERENCES exp_configurations(id), hypothesis TEXT NOT NULL, data TEXT NOT NULL,
 revision TEXT, seed INTEGER, baseline TEXT, criteria TEXT NOT NULL, metrics TEXT,
 uncertainty TEXT, outcome TEXT CHECK(outcome IS NULL OR outcome IN
 ({",".join(f"'{k}'" for k in OUTCOMES)})), failure_class TEXT CHECK(failure_class IS NULL OR
 failure_class IN ({",".join(f"'{k}'" for k in FAILURES)})), implicated TEXT, explanation TEXT,
 variations TEXT, evidence TEXT, created REAL);
"""


def _canon(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


class ExperimentStore:
    def __init__(self, store: StrategyStore | None = None):
        self.store = store or StrategyStore()
        self.db = self.store.db
        self.db.executescript(SCHEMA)

    def component(self, name, version, kind, *, root=None, symbol=None, commit=None, inputs="",
                  outputs="", assumptions="", equation="", status="unverified",
                  provenance="published", source=None, equation_id=None,
                  math=None) -> str:  # fmt: skip
        """Register a component (idempotent for identical content; a different content under
        the same name@version is refused: make a new version).

        D201 (2026-11-20): ``equation_id`` links the component to the transcribed equation it
        implements (math_store); the equation's status and LaTeX are recorded in its source, and
        a component resting on a transcription that is not authoritative (D195: readers of two
        families) cannot be registered as ``verified``."""
        if equation_id:
            from ..math_store import AUTHORITATIVE, MathStore

            math = math or MathStore()
            eq = next(iter(math.db.execute("SELECT id, doc_id, page, latex, status FROM equations "
                                           "WHERE id=?", (str(equation_id),))), None)  # fmt: skip
            if eq is None:
                raise ValueError(f"no transcribed equation {equation_id!r}")
            if status == "verified" and eq["status"] not in AUTHORITATIVE:
                raise PermissionError(f"equation {equation_id} is {eq['status']}, not agreed by "
                                      "readers of two families: the component cannot be "
                                      "verified on it")  # fmt: skip
            source = {**(source or {}), "equation": {k: eq[k] for k in
                                                     ("id", "doc_id", "page", "status")}}
            equation = equation or eq["latex"]
        cid = f"{name}@{version}"
        row = (name, version, kind, root, symbol, commit, inputs, outputs, assumptions, equation,
               status, provenance, _canon(source or {}))
        with self.store.tx():
            old = self.db.execute("SELECT * FROM exp_components WHERE id=?", (cid,)).fetchone()
            if old is not None:
                same = tuple(old[k] for k in ("name", "version", "kind", "root", "symbol",
                                              "commit_id", "inputs", "outputs", "assumptions",
                                              "equation")) == row[:10]  # fmt: skip
                if not same:
                    raise ValueError(f"component {cid} exists with other content: new version")
                return cid
            self.db.execute("INSERT INTO exp_components VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (cid, *row, time.time(), time.time()))
            self.store._event("exp_component", cid, component_kind=kind, status=status)
        return cid

    def set_status(self, cid, status, by, reason, math=None):
        if status not in STATUS:
            raise ValueError(f"status must be one of {STATUS}")
        if len(str(reason).strip()) < 20:
            raise ValueError("a component's status changes only with its reason")
        row = self.db.execute("SELECT source FROM exp_components WHERE id=?", (cid,)).fetchone()
        linked = (json.loads(row["source"] or "{}") if row else {}).get("equation") or {}
        if status == "verified" and linked.get("id"):  # D201: re-checked at promotion
            from ..math_store import AUTHORITATIVE, MathStore

            store = math or MathStore()
            eq = next(iter(store.db.execute("SELECT status FROM equations WHERE id=?",
                                            (linked["id"],))), None)  # fmt: skip
            if eq is None or eq["status"] not in AUTHORITATIVE:
                raise PermissionError(f"{cid} implements equation {linked['id']}, which is not "
                                      "agreed by readers of two families now")  # fmt: skip
        with self.store.tx():
            self.db.execute("UPDATE exp_components SET status=?, updated=? WHERE id=?",
                            (status, time.time(), cid))
            self.store._event("exp_component_status", cid, status=status, by=by, reason=reason)

    def configuration(self, label, spec, parent=None, change="") -> str:
        """``spec``: [(component id, {params})...] in order. The id is the hash of the spec."""
        for cid, _ in spec:
            if self.db.execute("SELECT 1 FROM exp_components WHERE id=?", (cid,)).fetchone() \
                    is None:  # fmt: skip
                raise KeyError(f"unknown component {cid}")
        canon = _canon([[c, p] for c, p in spec])
        config = "cfg-" + hashlib.sha256(canon.encode()).hexdigest()[:12]
        with self.store.tx():
            if self.db.execute("SELECT 1 FROM exp_configurations WHERE id=?",
                               (config,)).fetchone() is None:  # fmt: skip
                self.db.execute("INSERT INTO exp_configurations VALUES (?,?,?,?,?,?)",
                                (config, label, canon, parent, change, time.time()))
                self.store._event("exp_configuration", config, label=label, parent=parent)
        return config

    def spec(self, config) -> list:
        row = self.db.execute("SELECT spec FROM exp_configurations WHERE id=?",
                              (config,)).fetchone()  # fmt: skip
        if row is None:
            raise KeyError(f"no configuration {config}")
        return json.loads(row["spec"])

    def seen(self, config, data) -> list[str]:
        return [r["id"] for r in self.db.execute(
            "SELECT id FROM exp_runs WHERE configuration=? AND data=?", (config, _canon(data)))]

    def record_run(self, config, hypothesis, data, criteria, *, revision=None, seed=None,
                   baseline=None, metrics=None, uncertainty=None, outcome=None,
                   failure_class=None, implicated=(), explanation="", variations="",
                   evidence=None, reason_to_repeat="") -> str:  # fmt: skip
        """One run. An identical run (same configuration and data, seed included) is refused
        unless ``reason_to_repeat`` says why (Section X)."""
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")
        if outcome != "successful" and failure_class not in FAILURES:
            raise ValueError(f"a {outcome} run needs a failure class among {FAILURES}")
        if self.seen(config, data) and len(reason_to_repeat.strip()) < 20:
            raise PermissionError("this configuration already ran on these data: give the "
                                  "reason to repeat it")  # fmt: skip
        spec_ids = {c for c, _ in self.spec(config)}
        if set(implicated) - spec_ids:
            raise ValueError("implicated components must belong to the configuration")
        rid = "run-" + hashlib.sha256(_canon([config, data, time.time()]).encode()).hexdigest()[:12]
        with self.store.tx():
            self.db.execute("INSERT INTO exp_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (rid, config, hypothesis, _canon(data), revision, seed, baseline,
                             _canon(criteria), _canon(metrics or {}), _canon(uncertainty or {}),
                             outcome, failure_class, _canon(sorted(implicated)), explanation,
                             variations, _canon(evidence or {}), time.time()))  # fmt: skip
            self.store._event("exp_run", rid, configuration=config, outcome=outcome,
                              failure=failure_class)  # fmt: skip
        return rid

    def runs(self, config=None) -> list[dict]:
        rows = self.db.execute("SELECT * FROM exp_runs WHERE ? IS NULL OR configuration=? "
                               "ORDER BY created", (config, config))
        out = []
        for r in rows:
            row = dict(r)
            for k in ("data", "criteria", "metrics", "uncertainty", "implicated", "evidence"):
                row[k] = json.loads(row[k] or "null")
            out.append(row)
        return out

    def components(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM exp_components ORDER BY id")]

    def configurations(self) -> list[dict]:
        return [dict(r) | {"spec": json.loads(r["spec"])} for r in
                self.db.execute("SELECT * FROM exp_configurations ORDER BY created")]

    def lineage(self, config) -> list[dict]:
        out, seen = [], set()
        while config and config not in seen:
            seen.add(config)
            row = self.db.execute("SELECT * FROM exp_configurations WHERE id=?",
                                  (config,)).fetchone()  # fmt: skip
            if row is None:
                break
            out.append({"id": row["id"], "label": row["label"], "change": row["change"]})
            config = row["parent"]
        return out

    def valid_components(self, config) -> list[str]:
        """Components of ``config`` that stay usable: not rejected, and not implicated by a
        failure of a run of this configuration whose class blames a component (mathematics,
        implementation)."""
        blamed = set()
        for r in self.runs(config):
            if r["failure_class"] in ("mathematics", "implementation"):
                blamed |= set(r["implicated"] or [])
        out = []
        for cid, _ in self.spec(config):
            row = self.db.execute("SELECT status FROM exp_components WHERE id=?",
                                  (cid,)).fetchone()  # fmt: skip
            if row is not None and row["status"] != "rejected" and cid not in blamed:
                out.append(cid)
        return out


def render(xs: ExperimentStore, query="") -> list[str]:
    """Lines for the strategic desk: configurations with their runs and what stays valid."""
    from .store import tokens

    q = set(tokens(query))
    lines = []
    for c in xs.configurations():
        text = c["label"] + " " + " ".join(cid for cid, _ in c["spec"])
        if q and not (q & set(tokens(text))):
            continue
        parts = " + ".join(f"{cid}{('(' + _canon(p) + ')') if p else ''}" for cid, p in c["spec"])
        lines.append(f"configuration {c['id']} '{c['label']}': {parts}"
                     + (f" [from {c['parent']}: {c['change']}]" if c["parent"] else ""))
        for r in xs.runs(c["id"]):
            m = ", ".join(f"{k}={v}" for k, v in list((r["metrics"] or {}).items())[:4])
            lines.append(f"  run {r['id']} {r['outcome']}"
                         + (f" ({r['failure_class']})" if r["failure_class"] else "")
                         + f": {m}; {str(r['explanation'])[:200]}")
            for d in xs.store.decisions(f"experiment:{r['id']}"):
                lines.append(f"    later analysis ({d['decided_by'][:40]}): {d['decision'][:120]}"
                             f" -- {d['rationale'][:240]}")
        if any(r["outcome"] != "successful" for r in xs.runs(c["id"])):
            lines.append(f"  still valid components: {', '.join(xs.valid_components(c['id']))}")
    return lines


def materialize(root: Path, commit=None, dest: Path | None = None) -> Path:
    """The library sources of a run root at ``commit`` (main), written to ``dest`` for import:
    experiments run the integrated code, recorded by revision."""
    import tempfile

    from .registry import main_commit

    commit = commit or main_commit(root)
    from ..engineering.driver import config, layout_of
    from ..engineering.workspace import load_tree

    files = load_tree(Path(root) / "repo.git", commit, layout_of(config(Path(root))))
    dest = Path(dest or tempfile.mkdtemp(prefix=f"exp-{Path(root).name}-"))
    for path, text in files.items():
        if path.endswith(".py"):
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
    return dest
