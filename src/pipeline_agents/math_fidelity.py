"""Mathematical extraction fidelity: ground truth, canonical LaTeX and scoring (Q2/Q3).

An extractor's page output is compared equation by equation with a hand-verified,
as-printed LaTeX ground truth (`evidence/math-fidelity-*/ground_truth.json`).

**Canonicalization** removes only differences that cannot change the mathematics:
- spacing, sizing and environment markup (`\\left`, `\\,`, `&`, `\\\\`, `aligned`);
- font wrappers (bold, roman, operatorname; recorded leniency: bold is not scored);
- synonymous commands (`\\dfrac`/`\\frac`, `\\le`/`\\leq`, `\\widehat`/`\\hat`,
  `\\varepsilon`/`\\epsilon`, `\\top`/`\\intercal`/`T`);
- function names (`\\log`, `log` and `\\operatorname{log}` all become l,o,g);
- redundant braces around one token, and the order of a `^`/`_` pair.

Everything else (signs, indices, exponents, denominators, brackets, operand order)
is kept, so a changed minus sign or subscript is a scored error.

**Scoring.** Semi-global alignment finds the best-matching region for each
equation in the concatenated math segments of the output (segment boundaries are
free to skip, so a multi-line equation split by the tool is not penalized). The
score is 1 - edit_distance / len(ground truth):
- 1.0: **exact** (faithful after canonicalization);
- >= 0.9: **near**, with the diff recorded for adjudication;
- below that: **unfaithful**.

Plain-text extractors (`pdftotext`) cannot represent sub/superscripts, fractions or
accents. They get a glyph-recall score, and count as faithful only for an equation
that has no such structure and is reproduced exactly.
"""

import json
import re
import sys
from pathlib import Path

DROP = {
    r"\left", r"\right", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\big", r"\Big",
    r"\bigg", r"\Bigg", r"\biggl", r"\biggr", r"\Biggl", r"\Biggr", r"\middle",
    r"\displaystyle", r"\textstyle", r"\scriptstyle", r"\limits", r"\nolimits",
    r"\!", r"\,", r"\;", r"\:", r"\ ", r"\quad", r"\qquad", r"\nonumber", r"\notag",
    "&", "~", r"\\", r"\hfill", r"\allowbreak", r"\cr",
}  # fmt: skip
WRAPPERS = {
    r"\mathrm", r"\text", r"\textrm", r"\textit", r"\textbf", r"\operatorname",
    r"\mathit", r"\mathbf", r"\boldsymbol", r"\bm", r"\mathbold", r"\pmb",
    r"\mathsf", r"\mathnormal", r"\mbox", r"\hbox", r"\textnormal", r"\emph",
}  # fmt: skip
SYNONYMS = {
    r"\dfrac": r"\frac", r"\tfrac": r"\frac", r"\cfrac": r"\frac",
    r"\widehat": r"\hat", r"\widetilde": r"\tilde", r"\overline": r"\bar",
    r"\le": r"\leq", r"\ge": r"\geq", r"\leqslant": r"\leq", r"\geqslant": r"\geq",
    r"\ne": r"\neq", r"\to": r"\rightarrow", r"\lbrace": r"\{", r"\rbrace": r"\}",
    r"\lvert": "|", r"\rvert": "|", r"\vert": "|", r"\mid": "|",
    r"\|": "||", r"\Vert": "||", r"\lVert": "||", r"\rVert": "||",
    r"\varepsilon": r"\epsilon", r"\varphi": r"\phi", r"\vartheta": r"\theta",
    r"\top": "T", r"\intercal": "T", r"\prime": "'", r"\ldots": r"\dots",
    r"\cdots": r"\dots", r"\dotsc": r"\dots", r"\dotsb": r"\dots", r"\lbrack": "[",
    r"\rbrack": "]", r"\langle": "<", r"\rangle": ">", r"\colon": ":",
    r"\mathscr": r"\mathcal", r"\mathds": r"\mathbb", r"\mathbbm": r"\mathbb",
    r"\iff": r"\Leftrightarrow", r"\implies": r"\Rightarrow", r"\land": r"\wedge",
}  # fmt: skip
FUNCTIONS = {
    "log", "ln", "exp", "sin", "cos", "tan", "sinh", "cosh", "tanh", "max", "min",
    "sup", "inf", "lim", "Pr", "det", "var", "arg", "argmax", "argmin", "cov", "Var",
    "Cov", "tr", "diag", "sgn", "liminf", "limsup",
}  # fmt: skip
UNICODE = {
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta", "ε": r"\epsilon",
    "ϵ": r"\epsilon", "ζ": r"\zeta", "η": r"\eta", "θ": r"\theta", "ϑ": r"\theta",
    "ι": r"\iota", "κ": r"\kappa", "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu",
    "ξ": r"\xi", "π": r"\pi", "ρ": r"\rho", "σ": r"\sigma", "τ": r"\tau",
    "υ": r"\upsilon", "φ": r"\phi", "ϕ": r"\phi", "χ": r"\chi", "ψ": r"\psi",
    "ω": r"\omega", "Γ": r"\Gamma", "Δ": r"\Delta", "Θ": r"\Theta", "Λ": r"\Lambda",
    "Ξ": r"\Xi", "Π": r"\Pi", "Σ": r"\Sigma", "Φ": r"\Phi", "Ψ": r"\Psi",
    "Ω": r"\Omega", "≤": r"\leq", "≥": r"\geq", "≠": r"\neq", "−": "-", "–": "-",
    "×": r"\times", "·": r"\cdot", "⋅": r"\cdot", "∑": r"\sum", "∫": r"\int",
    "∞": r"\infty", "∈": r"\in", "≈": r"\approx", "∼": r"\sim",
    "≡": r"\equiv", "≫": r"\gg", "≪": r"\ll", "∂": r"\partial", "′": "'",
    "→": r"\rightarrow", "±": r"\pm", "√": r"\sqrt", "…": r"\dots", "∗": "*",
    "ℝ": r"\mathbb R", "𝟙": r"\mathbb 1", "∇": r"\nabla", "⊤": "T", "∀": r"\forall",
    "∃": r"\exists", "⊂": r"\subset", "⊆": r"\subseteq", "∪": r"\cup", "∩": r"\cap",
    "≜": r"\triangleq", "∝": r"\propto", "ℓ": "l",
}  # fmt: skip
STRUCTURE = {"^", "_", r"\frac", r"\sqrt", r"\hat", r"\bar", r"\tilde", r"\check",
             r"\dot", r"\ddot", r"\vec", r"\breve", "{", "}"}  # fmt: skip
ENV = re.compile(r"\\(begin|end)\{[a-zA-Z*]+\}(\{[^}]*\})?")
TAG = re.compile(r"\\(tag|label)\*?\{[^}]*\}")
TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|[0-9]|[a-zA-Z]|\S")
INDICATOR = re.compile(r"\\(mathbb|mathbbm|mathds|mathbf|boldsymbol|bm|textbf)\s*\{\s*1\s*\}")


ELLIPSIS = re.compile(r"\.\s*\.\s*\.")  # "..." / ". . ." written for \dots (3-way spot check)


def _tokens(latex):
    s = TAG.sub(" ", ENV.sub(" ", latex))
    s = INDICATOR.sub(r" \\IND ", s)
    s = ELLIPSIS.sub(r" \\dots ", s)
    for u, cmd in UNICODE.items():
        s = s.replace(u, f" {cmd} ")
    out = []
    for t in TOKEN.findall(s):
        t = SYNONYMS.get(t, t)
        if t in DROP:
            continue
        if t.startswith("\\") and t[1:] in FUNCTIONS:
            out.extend(t[1:])  # \log == log == \operatorname{log}
        else:
            out.append(t)
    return out


def _parse(tokens, i=0):
    """Tokens to a nested list; `{...}` becomes a sub-list. Returns (tree, next index)."""
    tree = []
    while i < len(tokens):
        t = tokens[i]
        if t == "{":
            sub, i = _parse(tokens, i + 1)
            tree.append(sub)
        elif t == "}":
            return tree, i + 1
        else:
            tree.append(t)
            i += 1
    return tree, i


def _normalize(tree):
    items = []
    for item in tree:
        if isinstance(item, list):
            item = _normalize(item)
            if len(item) == 1:
                item = item[0]
        items.append(item)
    # Unwrap font wrappers: \mathbf X -> X ; \mathbb R -> "bb:R" ; \mathcal X -> "cal:X".
    out, i = [], 0
    while i < len(items):
        t = items[i]
        if isinstance(t, str) and t in WRAPPERS and i + 1 < len(items):
            nxt = items[i + 1]
            out.extend(nxt if isinstance(nxt, list) else [nxt])
            i += 2
            continue
        if isinstance(t, str) and t in (r"\mathbb", r"\mathcal") and i + 1 < len(items):
            nxt = items[i + 1]
            label = "".join(_flatten(nxt)) if isinstance(nxt, list) else nxt
            out.append(("bb:" if t == r"\mathbb" else "cal:") + label)
            i += 2
            continue
        out.append(t)
        i += 1
    # Script order: base ^A _B  ->  base _B ^A ; and  ^ '  ->  '
    j = 0
    while j + 3 < len(out):
        if out[j] == "^" and out[j + 2] == "_":
            out[j : j + 4] = ["_", out[j + 3], "^", out[j + 1]]
        j += 1
    k, fixed = 0, []
    while k < len(out):
        if out[k] == "^" and k + 1 < len(out) and out[k + 1] == "'":
            k += 1
            continue
        fixed.append(out[k])
        k += 1
    return fixed


def _flatten(tree):
    out = []
    for item in tree:
        if isinstance(item, list):
            out.extend(["{", *_flatten(item), "}"]) if len(item) > 1 else out.extend(_flatten(item))
        else:
            out.append(item)
    return out


def canon_tokens(latex):
    """Canonical token sequence of a LaTeX expression (see the module docstring)."""
    toks = _flatten(_normalize(_parse(_tokens(latex))[0]))
    while toks and toks[-1] in (",", ".", ";"):
        toks.pop()
    return toks


MATH = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<![\\$])\$(?!\$)(.+?)(?<![\\$])\$"
    r"|\\begin\{(equation|align|gather|multline|eqnarray)\*?\}(.+?)\\end\{\5\*?\}",
    re.S,
)


def math_segments(markdown):
    """LaTeX math segments of a Markdown page, in reading order."""
    segs = []
    for m in MATH.finditer(markdown):
        groups = (m.group(1), m.group(2), m.group(3), m.group(4), m.group(6))
        segs.append(next((g for g in groups if g), ""))
    return segs


SEP = "§"


def _align(gt, stream, free=(SEP,)):
    """Semi-global edit distance of `gt` against any region of `stream` (free ends).
    Tokens in `free` may be skipped in the stream at no cost. Returns (distance,
    start, end) of the best region."""
    n, m = len(gt), len(stream)
    if n == 0:
        return 0, 0, 0
    prev = [0] * (m + 1)  # free start: row 0 is all zeros
    start_prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        start_cur = [0] + [0] * m
        g = gt[i - 1]
        for j in range(1, m + 1):
            s = stream[j - 1]
            if s in free:  # skipping a separator is free
                cur[j], start_cur[j] = cur[j - 1], start_cur[j - 1]
                if prev[j] + 1 < cur[j]:
                    cur[j], start_cur[j] = prev[j] + 1, start_prev[j]
                continue
            best, st = prev[j - 1] + (g != s), start_prev[j - 1]
            if prev[j] + 1 < best:
                best, st = prev[j] + 1, start_prev[j]
            if cur[j - 1] + 1 < best:
                best, st = cur[j - 1] + 1, start_cur[j - 1]
            cur[j], start_cur[j] = best, st
        prev, start_prev = cur, start_cur
    end = min(range(m + 1), key=lambda j: prev[j])
    return prev[end], start_prev[end], end


def _diff(a, b):
    import difflib

    ops = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag != "equal":
            ops.append(f"{tag}: {' '.join(a[i1:i2])!r} -> {' '.join(b[j1:j2])!r}")
    return ops


def glyphs(tokens):
    """Plain-text glyph string implied by canonical tokens (structure removed)."""
    rev = {v: k for k, v in UNICODE.items() if len(k) == 1 and v.startswith("\\")}
    rev.update({r"\epsilon": "ε", r"\phi": "φ", r"\theta": "θ", r"\dots": "…", "IND": "1"})
    out = []
    for t in tokens:
        if t in STRUCTURE or t == SEP:
            continue
        if t.startswith(("bb:", "cal:")):
            out.append(t.split(":", 1)[1])
        elif t.startswith("\\"):
            out.append(rev.get(t, t.lstrip("\\")))
        else:
            out.append(t)
    return "".join(out).replace("\\", "")


def _plain(text):
    s = text
    for u, rep in (("−", "-"), ("–", "-"), ("ϵ", "ε"), ("ϕ", "φ"), ("ϑ", "θ"), ("∼", "~")):
        s = s.replace(u, rep)
    return re.sub(r"\s+", "", s)


def score_equation(eq_latex, output, mode):
    gt = canon_tokens(eq_latex)
    if mode == "latex":
        stream = []
        for seg in math_segments(output):
            stream.extend(canon_tokens(seg) + [SEP])
        d, a, b = _align(gt, stream)
        region = [t for t in stream[a:b] if t != SEP]
        score = max(0.0, 1 - d / len(gt))
        diff = _diff(gt, region) if d else []
        structural = None
    else:  # plain text: glyph recall only
        g = list(glyphs(gt).replace("~", "∼"))
        text = list(_plain(output).replace("~", "∼"))
        d, a, b = _align(g, text, free=())
        score = max(0.0, 1 - d / max(1, len(g)))
        diff = _diff(g, text[a:b]) if d else []
        structural = any(t in STRUCTURE for t in gt)
    if mode == "plain":
        verdict = "exact" if (d == 0 and not structural) else (
            "structure_lost" if structural else "unfaithful")
    else:
        verdict = "exact" if d == 0 else ("near" if score >= 0.9 else "unfaithful")
    return {"score": round(score, 4), "verdict": verdict, "distance": d,
            "gt_tokens": len(gt), "diff": diff[:12]}  # fmt: skip


def load_ground_truth(path):
    return json.loads(Path(path).read_text())


def score_method(gt, out_dir, method, mode):
    out_dir = Path(out_dir)
    pages, counts, total = [], {}, 0.0
    n = 0
    timing = {}
    if (out_dir / "timing.json").exists():
        timing = json.loads((out_dir / "timing.json").read_text())
    for p in gt["pages"]:
        stem = f"{p['doc']}-p{p['page']:03d}"
        f = out_dir / f"{stem}.md"
        text = f.read_text() if f.exists() else ""
        eqs = []
        for eq in p["equations"]:
            r = score_equation(eq["latex"], text, mode)
            eqs.append({"id": eq["id"], **r})
            counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
            total += r["score"]
            n += 1
        pages.append({"doc": p["doc"], "page": p["page"], "missing_output": not f.exists(),
                      "seconds": timing.get(stem), "equations": eqs})  # fmt: skip
    return {"method": method, "mode": mode,
            "summary": {"equations": n, **counts, "mean_score": round(total / max(1, n), 4),
                        "seconds_total": round(sum(v for v in timing.values() if v), 1)},
            "pages": pages}  # fmt: skip


def main(argv):
    """math_fidelity score GT OUT_DIR METHOD latex|plain REPORT.json"""
    if argv[0] == "score":
        gt = load_ground_truth(argv[1])
        report = score_method(gt, argv[2], argv[3], argv[4])
        Path(argv[5]).write_text(json.dumps(report, indent=1))
        print(json.dumps({"method": argv[3], **report["summary"]}))


if __name__ == "__main__":
    main(sys.argv[1:])
