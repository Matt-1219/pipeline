import pytest

from pipeline_agents.math_store import MathStore

pytestmark = pytest.mark.usefixtures("research_readers")


def test_agreement_status_containment_and_search(tmp_path):
    st = MathStore(tmp_path / "m.db")
    vision = ("Text $$\\bar r^a(s,q) = s + \\frac{1}{\\gamma}\\ln(1+x)$$ and "
              "$$\\delta^b = s - p^b + y_t$$ and $$\\omega > \\frac12\\gamma^2\\sigma^2q^2$$")
    docling = ("$$\\bar { r } ^ { a } ( s , q ) = s + \\frac { 1 } { \\gamma } \\ln \\left ( "
               "1 + x \\right )$$\n$$\\delta ^ { b } = s + p ^ { b } + y_t$$\n"
               "$$\\omega > \\frac{1}{2}\\gamma^2\\sigma^2q^2 , \\quad \\Delta p = p^Q - s$$")
    st.ingest_page("d" * 64, 5, "qwen27b-vision", "v1", vision)
    st.ingest_page("d" * 64, 5, "docling", "2.145.0", docling)
    counts = st.reconcile("d" * 64, 5)
    rows = list(st.db.execute("SELECT canonical, status FROM equations"))

    def status_of(prefix):
        return {r["status"] for r in rows if r["canonical"].startswith(prefix)}

    assert status_of("\\bar r ^ a") == {"agreed"}  # identical canonical form
    assert status_of("\\delta ^ b = s -") == {"single_source"}  # sign disagreement
    assert "agreed" in status_of("\\omega >")  # contained in a larger Docling block
    assert counts["agreed"] >= 2 and counts["single_source"] >= 2
    sql = "SELECT id FROM equations WHERE canonical LIKE '\\delta ^ b = s -%'"
    eq = next(st.db.execute(sql))["id"]
    st.record_verification(eq, False, "page shows s - p^b")
    st.reconcile("d" * 64, 5)  # re-reconciling keeps the recorded verification
    status = next(st.db.execute("SELECT status FROM equations WHERE id=?", (eq,)))["status"]
    assert status == "rejected"
    hits = st.search_equations(r"\frac{1}{\gamma}\ln\left(1 + x\right)", statuses=("agreed",))
    assert hits and hits[0]["status"] == "agreed" and hits[0]["page"] == 5
    assert all(h["status"] == "agreed" for h in hits)


def test_page_checks_never_outweigh_two_families_and_stale_ones_go(tmp_path):
    """D195 (found in the repeat's first page): a page check (one model, precision 0.50) is
    kept only for a single-family reading, and only while that reading is counted."""
    st = MathStore(tmp_path / "m.db")
    d, eq = "d" * 64, "$$h_t = \\omega + \\alpha \\epsilon_{t-1}^2 + \\beta h_{t-1}$$"
    st.ingest_page(d, 4, "qwen27b-vision", "old", eq + " $$z = q - r - s - t$$")
    st.reconcile(d, 4, methods=["qwen27b-vision@old"])
    ids = {r["canonical"][:3]: r["id"] for r in st.db.execute("SELECT * FROM equations")}
    st.record_verification(ids["h _"], False, "coin flip said no")
    st.record_verification(ids["z ="], True, "coin flip said yes")
    st.ingest_page(d, 4, "qwen27b-vision", "new", eq)
    st.ingest_page(d, 4, "gemma4-31b", "new", eq)
    st.reconcile(d, 4, methods=["qwen27b-vision@new", "gemma4-31b@new"])
    rows = {r["canonical"][:3]: r for r in st.db.execute("SELECT * FROM equations")}
    assert rows["h _"]["status"] == "agreed" and "coin flip" in rows["h _"]["note"]
    assert "z =" not in rows  # its reading is not counted any more


def test_d202_contained_segment_must_stand_between_separators(tmp_path):
    """D202 (the D195 repeat's false acceptances): the first line of a multi-line equation and an
    inline part of a longer equation are not agreed by the other family's whole equation."""
    from pipeline_agents.math_store import contained_as_equation

    assert contained_as_equation(" a = b ", " a = b , c = d ")
    assert contained_as_equation(" c = d ", " a = b ; c = d ")
    assert not contained_as_equation(" f = f ^ * ", " f = f ^ * = p - q ")
    assert not contained_as_equation(" N ( 0 , 1 ) ", " Z \\sim N ( 0 , 1 ) ")
    st, d = MathStore(tmp_path / "m.db"), "e" * 64
    line1 = "\\frac{\\partial^2 l_t}{\\partial b \\partial b'} = -h_t^{-1} x_t x_t' - h_t^{-2} y_t"
    st.ingest_page(d, 10, "olmocr2", "v", f"\\[{line1}\\]\n\\[- 2 h_t^{{-2}} z_t\\] (23)")
    st.ingest_page(d, 10, "gemma4-31b", "v",
                   f"$$\\begin{{aligned}} {line1} \\\\ &- 2 h_t^{{-2}} z_t \\end{{aligned}}$$")
    st.reconcile(d, 10, methods=["olmocr2@v", "gemma4-31b@v"])
    rows = {r["canonical"]: r["status"] for r in st.db.execute("SELECT * FROM equations")}
    assert "agreed" not in rows.values(), rows
