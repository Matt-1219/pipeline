"""Can an acceptance test reject? A degeneracy probe of the reference (D215, 2026-11-21).

Live 2026-11-20 (message 8): a Flash package's requirement tested the mean of
``residualize(y, X)``, which projects y on span{intercept, X}: the mean is zero by construction for
every input, so the requirement could not reject any implementation; the goal review did not
notice. A deterministic check of the reference finds this class of defect without a model:

1. the acceptance tests run once against the reference, with every public function of the
   reference's new modules wrapped so that the first calls of each are recorded (arguments and
   result) as the tests make them;
2. after the tests, each recorded call is repeated on perturbed copies of its numeric inputs
   (Gaussian noise, a scale, a shuffle, fresh random values of the same length; floats scaled and
   shifted), with fixed seeds;
3. a float output that keeps its value (within 1e-9 relative) across every successful variant
   whose inputs really changed is **invariant**: an assertion on it holds for any input, and a
   test built on it may be unable to reject. Two kinds are set apart and not reported as
   findings: ``size_only`` (conditional: the value changes when the sequences are one element
   shorter or an integer parameter is one larger, as an effective sample size at h = 1, which is
   exactly n) and ``edge`` (a call with an empty
   argument, where invariance is expected: R^2 with no regressors is 0).

The finding is evidence, not a verdict: some invariants are correct by design (normalized
weights sum to one). It is recorded with the validation, shown to the goal's reviewers, and sent
to Flash for its packages; integer, boolean and string outputs are not judged.
"""

import json

PROBE_SECONDS = 60

DEGENERACY_SETUP = r'''
import importlib as _il, copy as _cp, random as _rd, math as _ma
_D = spec["probe"]
_REC, _ORIG = {}, {}
_DOUT = {"recorded": {}, "invariant": [], "errors": [], "varied": {}, "size_only": [],
         "edge": []}
_MAXCALLS = 3


def _wrap(q, fn):
    def w(*a, **k):
        r = fn(*a, **k)
        lst = _REC.setdefault(q, [])
        if len(lst) < _MAXCALLS:
            try:
                lst.append((_cp.deepcopy(a), _cp.deepcopy(k), r))
            except Exception:
                pass
        return r
    w.__wrapped__ = fn
    w.__name__ = getattr(fn, "__name__", "f")
    w.__doc__ = getattr(fn, "__doc__", None)
    return w


for _name in _D["modules"]:
    try:
        _m = _il.import_module(_name)
    except Exception as _e:
        _DOUT["errors"].append("import %s: %s" % (_name, type(_e).__name__))
        continue
    for _k, _v in list(vars(_m).items()):
        if _k.startswith("_") or isinstance(_v, type) or not callable(_v):
            continue
        if getattr(_v, "__module__", None) != _name:
            continue
        _q = _name + "." + _k
        _ORIG[_q] = _v
        setattr(_m, _k, _wrap(_q, _v))


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _numseq(x):
    return isinstance(x, (list, tuple)) and len(x) >= 3 and all(_isnum(v) for v in x)


def _variants(a, k, seed):
    rnd = _rd.Random(seed)
    out = []
    for kind in ("noise", "scale", "shuffle", "fresh", "shift"):
        changed = [False]

        def tx(x):
            if _numseq(x):
                vals = [float(v) for v in x]
                sd = (sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
                if kind == "noise":
                    new = [v + rnd.gauss(0, 0.3 * sd) for v in vals]
                elif kind == "scale":
                    new = [v * 1.7 for v in vals]
                elif kind == "shuffle":
                    new = vals[:]
                    rnd.shuffle(new)
                elif kind == "fresh":
                    new = [rnd.gauss(0, sd) + 0.5 for v in vals]
                else:
                    new = [v + 0.37 * sd for v in vals]
                if new != vals:
                    changed[0] = True
                return type(x)(new) if isinstance(x, tuple) else new
            if isinstance(x, (list, tuple)) and x and all(_numseq(v) for v in x):
                return type(x)(tx(v) for v in x)
            if isinstance(x, float) and kind in ("scale", "shift", "noise"):
                changed[0] = True
                return x * 1.3 + (0.25 if kind == "shift" else 0.0)
            return x

        try:
            na = tuple(tx(v) for v in a)
            nk = {kk: tx(v) for kk, v in k.items()}
        except Exception:
            continue
        if changed[0]:
            out.append((kind, na, nk))
    return out


def _empty_arg(a, k):
    vals = list(a) + list(k.values())
    return any(isinstance(v, (list, tuple, dict)) and (len(v) == 0 or (
        isinstance(v, (list, tuple)) and all(isinstance(x, (list, tuple)) and not x for x in v)))
        for v in vals)


def _shorter(a, k):
    def tx(x):
        if _numseq(x):
            return type(x)(list(x)[:-1]) if isinstance(x, tuple) else list(x)[:-1]
        if isinstance(x, (list, tuple)) and x and all(_numseq(v) for v in x):
            return type(x)(tx(v) for v in x)
        return x
    return tuple(tx(v) for v in a), {kk: tx(v) for kk, v in k.items()}


def _bumped(a, k):
    # integer parameters one larger (a lag, a window, a count): does the output depend on them?
    def tx(x):
        return x + 1 if isinstance(x, int) and not isinstance(x, bool) and x >= 1 else x
    return tuple(tx(v) for v in a), {kk: tx(v) for kk, v in k.items()}


def _floats(r, path="result", out=None):
    out = {} if out is None else out
    if len(out) > 40:
        return out
    if isinstance(r, float):
        out[path] = r
    elif isinstance(r, (list, tuple)) and len(r) <= 40:
        for i, v in enumerate(r):
            _floats(v, "%s[%d]" % (path, i), out)
    elif isinstance(r, dict):
        for kk, v in list(r.items())[:40]:
            _floats(v, "%s[%r]" % (path, kk), out)
    elif hasattr(r, "__dict__") and not callable(r):
        for kk, v in list(vars(r).items())[:40]:
            _floats(v, "%s.%s" % (path, kk), out)
    return out


def probe_finish():
    stop = time.time() + float(_D.get("seconds", 60))
    for q, calls in _REC.items():
        _DOUT["recorded"][q] = len(calls)
        fn = _ORIG.get(q)
        for ci, (a, k, r) in enumerate(calls):
            if time.time() > stop:
                _DOUT["errors"].append("time limit")
                break
            base = _floats(r)
            if not base:
                continue
            results = []
            for kind, na, nk in _variants(a, k, 1000 * ci + 7):
                try:
                    results.append((kind, _floats(fn(*na, **nk))))
                except Exception:
                    continue
            _DOUT["varied"][q] = _DOUT["varied"].get(q, 0) + len(results)
            if len(results) < 3:
                continue
            alts = []  # outputs with sizes or integer parameters changed
            for make in (_shorter, _bumped):
                try:
                    sa, sk = make(a, k)
                    if (sa, sk) != (a, k):
                        alts.append(_floats(fn(*sa, **sk)))
                except Exception:
                    pass
            edge = _empty_arg(a, k)
            for path, v in base.items():
                if not _ma.isfinite(v):
                    continue
                same = [kind for kind, res in results if path in res and _ma.isfinite(res[path])
                        and abs(res[path] - v) <= 1e-9 * (1.0 + abs(v))]
                if len(same) != len(results):
                    continue
                item = {"function": q, "output": path, "value": v, "variants": same, "call": ci}
                if edge:
                    _DOUT["edge"].append(item)  # an empty argument: invariance is expected
                elif any(path in alt and abs(alt[path] - v) > 1e-9 * (1.0 + abs(v))
                         for alt in alts):
                    # value-invariant here, but it depends on sizes or integer parameters (an
                    # effective n at h = 1 is exactly n): conditional, not degenerate
                    _DOUT["size_only"].append(item)
                else:
                    _DOUT["invariant"].append(item)
    print("\nPIPELINE_PROBE_" + spec["nonce"] + "=" + json.dumps(_DOUT), flush=True)
'''


def modules_of(files: dict) -> list[str]:
    """Dotted module names of the library files of a reference (``src/`` stripped)."""
    out = []
    for path in sorted(files):
        if not path.endswith(".py") or path.startswith("tests/") or "/tests/" in path:
            continue
        name = path[:-3].replace("/", ".")
        name = name[4:] if name.startswith("src.") else name
        name = name[:-9] if name.endswith(".__init__") else name
        if name and not name.split(".")[-1].startswith("test_"):
            out.append(name)
    return out


def probe_spec(modules, seconds=PROBE_SECONDS) -> dict:
    return {"kind": "degeneracy", "modules": list(modules), "seconds": seconds,
            "targets": []}  # fmt: skip


def check(tests_service, base: str, files: dict, tests_source: str) -> dict:
    """Run the degeneracy probe of ``files`` (the reference) through the acceptance tests."""
    modules = modules_of(files)
    if not modules:
        return {"ran": False, "why": "no library module in the reference", "invariant": []}
    report = tests_service.run(base, files, [], {"test_goal.py": tests_source},
                               probe=probe_spec(modules))  # fmt: skip
    data = report.probe
    if not isinstance(data, dict):
        return {"ran": False, "why": "the probe run did not report", "invariant": []}
    return {"ran": True, "modules": modules, "recorded": data.get("recorded", {}),
            "varied": data.get("varied", {}), "invariant": data.get("invariant", [])[:20],
            "size_only": data.get("size_only", [])[:20], "edge": data.get("edge", [])[:20],
            "errors": data.get("errors", [])[:10]}  # fmt: skip


def describe(result: dict) -> list[str]:
    """Findings as sentences for reviewers and Flash."""
    lines = []
    for inv in result.get("invariant") or []:
        lines.append(f"{inv['function']}: {inv['output']} = {inv['value']!r} for every varied "
                     f"input ({', '.join(inv['variants'])}): an assertion on it holds for any "
                     "input, so a requirement tested only through it may be unable to reject")
    return lines


def to_json(result: dict) -> str:
    return json.dumps(result, indent=1, default=str)
