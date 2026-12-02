from pipeline_agents.math_fidelity import canon_tokens, math_segments, score_equation


def same(a, b):
    return canon_tokens(a) == canon_tokens(b)


def test_notational_variants_are_equivalent():
    assert same(r"\frac{1}{2}", r"\dfrac12")
    assert same(r"\left(x_{j}\right)^{2}", r"(x_j)^2")
    assert same(r"\sigma^2_t", r"\sigma_t^{2}")  # script order
    assert same(r"\widehat{SR}", r"\hat{SR}")
    assert same(r"\log x", r"\operatorname{log} x")
    assert same(r"\log x", r"log x")
    assert same(r"\mathbf{d}^*_b", r"\boldsymbol{d}_b^{*}")
    assert same(r"a \le b", r"a \leq b")
    assert same(r"\varepsilon_t", r"ε_t")
    assert same(r"x^{\prime}", r"x'")
    assert same(r"\mathbb{1}_{\{x>0\}}", r"\mathbf{1}_{\{x>0\}}")
    assert same(r"A^\intercal", r"A^{T}")
    assert same(r"y = x,", r"y = x")


def test_mathematical_changes_are_not_equivalent():
    assert not same(r"(1-2q)", r"(-1-2q)")  # sign
    assert not same(r"x_{j-1}", r"x_{j+1}")  # index
    assert not same(r"h_t^{-1}", r"h_t")  # exponent
    assert not same(r"\frac{a}{b}", r"\frac{b}{a}")  # fraction orientation
    assert not same(r"\sum_{j=1}^{M}", r"\sum_{i=1}^{M}")  # summation index
    assert not same(r"\hat{\Omega}", r"\Omega")  # accent


def test_segments_and_scoring():
    md = "Text $a_i$ more.\n\n$$\\bar r^a(s,q) = s + \\frac{1}{\\gamma}\\ln(1+x)\\tag{3}$$\n"
    assert math_segments(md) == ["a_i", "\\bar r^a(s,q) = s + \\frac{1}{\\gamma}\\ln(1+x)\\tag{3}"]
    r = score_equation(r"\bar{r}^a(s,q) = s + \frac{1}{\gamma}\ln\left(1+x\right)", md, "latex")
    assert r["verdict"] == "exact"
    wrong = md.replace("1+x", "1-x")
    r = score_equation(r"\bar{r}^a(s,q) = s + \frac{1}{\gamma}\ln\left(1+x\right)", wrong, "latex")
    assert r["verdict"] == "near" and r["distance"] == 1 and "'+' -> '-'" in r["diff"][0]


def test_plain_text_cannot_be_structurally_faithful():
    r = score_equation(r"\delta^b = s - p^b", "δb = s − pb", "plain")
    assert r["verdict"] == "structure_lost" and r["score"] == 1.0
    r = score_equation(r"E \gg 1000", "E ≫ 1000 epochs", "plain")
    assert r["verdict"] == "exact"


def test_ascii_ellipsis_is_dots():
    # 3-way agreement spot check (2026-11-03): the only shared "error" was `...` vs \dots.
    from pipeline_agents.math_fidelity import canon_tokens

    assert canon_tokens("x_1, ..., x_n") == canon_tokens(r"x_1, \dots, x_n")
    assert canon_tokens(". . .") == canon_tokens(r"\ldots")
    assert canon_tokens("3.5") == ["3", ".", "5"]
