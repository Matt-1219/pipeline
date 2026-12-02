"""Code graph, impact and consistency diagnostics (ADR-044) on small multi-module trees."""

from pipeline_agents.engineering.codegraph import GraphCache, build, extract, sid
from pipeline_agents.engineering.impact import (
    check_call,
    delta,
    diagnostics,
    impact,
    new_diagnostics,
    unit_id,
)

TREE = {
    "src/shop/__init__.py": "from .pricing import total\n",
    "src/shop/models.py": (
        "from dataclasses import dataclass\n\n\n"
        "@dataclass\nclass Item:\n    name: str\n    price: float\n    qty: int = 1\n\n\n"
        "class Ledger:\n"
        "    def __init__(self, tax=0.0):\n        self.tax = tax\n        self.items = []\n\n"
        "    def add(self, item):\n        self.items.append(item)\n\n"
        "    def subtotal(self):\n        return sum(i.price * i.qty for i in self.items)\n\n"
        "    @staticmethod\n    def rounded(value, places=2):\n"
        "        return round(value, places)\n\n\n"
        "class AuditedLedger(Ledger):\n"
        "    def add(self, item):\n        super().add(item)\n        self.last = item\n"
    ),
    "src/shop/pricing.py": (
        "from .models import Item, Ledger\n\nRATE = 0.2\n\n\n"
        "def make_ledger() -> Ledger:\n    return Ledger(RATE)\n\n\n"
        "def total(items, discount=0.0):\n"
        "    ledger = make_ledger()\n"
        "    for i in items:\n        ledger.add(i)\n"
        "    gross = ledger.subtotal() * (1 + ledger.tax)\n"
        "    return ledger.rounded(gross * (1 - discount))\n\n\n"
        "def single(name, price):\n    return total([Item(name, price)])\n"
    ),
    "src/shop/report.py": (
        "import shop.pricing as pricing\nfrom shop import models\n\n\n"
        "class Report:\n"
        "    def __init__(self, ledger: models.Ledger):\n        self.ledger = ledger\n\n"
        "    def line(self):\n"
        "        return f'{self.ledger.subtotal():.2f} at {pricing.RATE}'\n\n\n"
        "def summary(items):\n    return f'total {pricing.total(items, discount=0.1)}'\n"
    ),
    "tests/test_pricing.py": (
        "import unittest\n\nfrom shop.models import Item\n"
        "from shop.pricing import single, total\n\n\n"
        "class PricingTests(unittest.TestCase):\n"
        "    def setUp(self):\n        self.items = [Item('a', 10.0)]\n\n"
        "    def test_total(self):\n        self.assertEqual(total(self.items), 12.0)\n\n"
        "    def test_single(self):\n        self.assertEqual(single('a', 10.0), 12.0)\n"
    ),
    "tests/test_report.py": (
        "import unittest\n\nfrom shop.report import summary\n\n\n"
        "class ReportTests(unittest.TestCase):\n"
        "    def test_summary(self):\n        self.assertIn('total', summary([]))\n"
    ),
    "tests/test_unrelated.py": (
        "import unittest\n\n\nclass Other(unittest.TestCase):\n"
        "    def test_nothing(self):\n        self.assertTrue(True)\n"
    ),
}
P = "src/shop/pricing.py"
M = "src/shop/models.py"
R = "src/shop/report.py"


def users(graph, symbol, min_conf=0.0):
    return {(e.src, e.kind) for e in graph.users(symbol, min_conf)}


def test_references_resolve_through_imports_types_and_inheritance():
    g = build(TREE)
    # a constructor's result type flows through a return annotation and a local variable
    assert (sid(P, "total"), "call") in users(g, sid(M, "Ledger.subtotal"), 0.8)
    assert (sid(P, "total"), "call") in users(g, sid(M, "Ledger.add"), 0.8)
    # an annotated parameter stored on self types the attribute in another method
    assert (sid(R, "Report.line"), "call") in users(g, sid(M, "Ledger.subtotal"), 0.8)
    # module alias, package re-export and a module-level variable
    assert (sid(R, "summary"), "call") in users(g, sid(P, "total"), 1.0)
    assert (sid(R, "Report.line"), "ref") in users(g, sid(P, "RATE"), 1.0)
    assert g.find("shop.total")[0].id == sid(P, "total")  # `from .pricing import total`
    # instantiation calls __init__; an override depends on the method it overrides
    assert (sid(P, "make_ledger"), "call") in users(g, sid(M, "Ledger.__init__"))
    assert (sid(M, "AuditedLedger.add"), "override") in users(g, sid(M, "Ledger.add"))
    assert g.mro(sid(M, "AuditedLedger")) == [sid(M, "AuditedLedger"), sid(M, "Ledger")]
    # a clean tree has no consistency findings at all
    assert diagnostics(g) == []
    assert g.unresolved == []


def test_local_names_shadow_module_symbols_and_closures_are_not_undefined():
    g = build({"a.py": (
        "def helper():\n    return 1\n\n\n"
        "def shadow(helper):\n    return helper()\n\n\n"
        "def outer():\n    seen = []\n\n"
        "    def inner(x):\n        seen.append(x)\n        return helper()\n\n"
        "    key = lambda item: [c for c in item if c in seen]\n"
        "    return inner, key\n")})
    # the parameter named `helper` is not the module function
    assert users(g, sid("a.py", "helper")) == {(sid("a.py", "outer.inner"), "call")}
    assert diagnostics(g) == []


def test_find_accepts_the_forms_a_model_writes():
    g = build(TREE)
    target = sid(M, "Ledger.subtotal")
    for name in ("Ledger.subtotal", "subtotal", f"{M}:Ledger.subtotal", target,
                 "shop.models.Ledger.subtotal", "`Ledger.subtotal()`"):  # fmt: skip
        assert g.find(name)[0].id == target, name
    assert g.find("src/shop/models.py")[0].kind == "module"
    assert g.find("no_such_name") == []
    assert g.enclosing(M, 19).id == sid(M, "Ledger.subtotal")


def test_delta_and_impact_select_the_tests_that_reach_a_change():
    cache = GraphCache()
    base = cache.graph(TREE)
    changed = dict(TREE)
    changed[M] = TREE[M].replace("return sum(i.price * i.qty for i in self.items)",
                                 "return float(sum(i.price * i.qty for i in self.items))")
    extracted = cache.extracted
    new = cache.graph(changed)
    assert cache.extracted == extracted + 1  # only the changed file was re-analyzed
    d = delta(base, new)
    assert d.modified == (sid(M, "Ledger.subtotal"),)  # the method, not its class
    assert not d.added and not d.removed and not d.signature_changed
    result = impact(base, new, d)
    tests = {t for t, _, _ in result.tests}
    assert tests == {sid("tests/test_pricing.py", "PricingTests.test_total"),
                     sid("tests/test_pricing.py", "PricingTests.test_single"),
                     sid("tests/test_report.py", "ReportTests.test_summary")}
    assert "tests/test_unrelated.py" not in result.test_files()
    # nearest tests first: total() calls subtotal directly, single() and summary() via total
    assert result.tests[0][0] == sid("tests/test_pricing.py", "PricingTests.test_total")
    assert unit_id(new, result.tests[0][0]) == "tests.test_pricing.PricingTests.test_total"
    assert unit_id(new, result.tests[0][0], "pytest") == (
        "tests/test_pricing.py::PricingTests::test_total")
    assert sid(P, "total") in result.callers[sid(M, "Ledger.subtotal")]


def test_a_changed_test_fixture_selects_its_tests_through_setup():
    base = build(TREE)
    changed = dict(TREE)
    changed["tests/test_pricing.py"] = TREE["tests/test_pricing.py"].replace(
        "[Item('a', 10.0)]", "[Item('a', 10.0, 1)]")
    result = impact(base, build(changed))
    assert {t for t, _, _ in result.tests} == {
        sid("tests/test_pricing.py", "PricingTests.test_total"),
        sid("tests/test_pricing.py", "PricingTests.test_single")}


def test_signature_change_reports_every_broken_caller_across_modules():
    base = build(TREE)
    changed = dict(TREE)
    changed[P] = TREE[P].replace("def total(items, discount=0.0):",
                                 "def total(items, currency, *, rebate=0.0):")
    found = new_diagnostics(base, build(changed))
    by_site = {(d.path, d.scope): d for d in found if d.kind == "call-missing"}
    assert set(by_site) == {(P, "single"), (R, "summary"),
                            ("tests/test_pricing.py", "PricingTests.test_total")}
    assert "'currency'" in by_site[(P, "single")].message
    keyword = [d for d in found if d.kind == "call-keyword"]
    assert [(d.path, d.scope) for d in keyword] == [(R, "summary")]
    assert "'discount'" in keyword[0].message
    # nothing is reported for a tree that was already inconsistent in the same way
    assert new_diagnostics(build(changed), build(changed)) == []


def test_removed_and_renamed_symbols_leave_dangling_references():
    base = build(TREE)
    changed = dict(TREE)
    changed[P] = TREE[P].replace("def make_ledger()", "def new_ledger()").replace(
        "RATE = 0.2\n", "")
    found = {(d.kind, d.path, d.scope) for d in new_diagnostics(base, build(changed))}
    assert ("undefined-name", P, "total") in found  # make_ledger() is still called
    assert ("undefined-name", P, "new_ledger") in found  # RATE is gone
    assert ("dangling-attribute", R, "Report.line") in found
    changed = dict(TREE)
    changed[M] = TREE[M].replace("class Ledger:", "class Book:")
    found = {(d.kind, d.path) for d in new_diagnostics(base, build(changed))}
    assert ("dangling-import", P) in found


def test_dataclass_constructor_and_static_method_calls_are_checked():
    base = build(TREE)
    assert diagnostics(base) == []  # Item('a', 10.0) and ledger.rounded(x) both fit
    changed = dict(TREE)
    changed[M] = TREE[M].replace("    price: float\n", "    price: float\n    sku: str\n")
    found = new_diagnostics(base, build(changed))
    assert {(d.kind, d.scope) for d in found if d.path == P} == {("call-missing", "single")}
    assert check_call({"pos": ["self", "a", "b"], "required": 2, "posonly": 0, "kwonly": ["k"],
                       "kwrequired": ["k"], "vararg": False, "kwarg": False},
                      3, ["z"], True, "f") == [
        ("call-arity", "f() takes 2 positional arguments but 3 are passed"),
        ("call-keyword", "f() has no parameter 'z'"),
        ("call-missing", "f() is called without required 'k'")]


def test_syntax_errors_are_facts_not_crashes_and_pagerank_follows_the_task():
    facts = extract("def broken(:\n    pass\n")
    assert facts["error"] and facts["symbols"] == []
    broken = dict(TREE)
    broken[P] = "def total(:\n"
    found = new_diagnostics(build(TREE), build(broken))
    assert ("syntax", P) in {(d.kind, d.path) for d in found}
    g = build(TREE)
    plain = g.pagerank()
    assert abs(sum(plain.values()) - 1.0) < 1e-6
    focused = g.pagerank({sid(R, "summary"): 1.0})
    # the walk from summary() reaches total() and what total() uses, not AuditedLedger
    assert focused[sid(P, "total")] > focused[sid(M, "AuditedLedger.add")]
    assert focused[sid(P, "total")] > plain[sid(P, "total")]


def test_facts_cache_is_durable_and_content_addressed(tmp_path):
    cache = GraphCache(tmp_path / "graph.db")
    first = cache.graph(TREE)
    assert cache.extracted == len(TREE)
    cache.close()
    again = GraphCache(tmp_path / "graph.db")
    second = again.graph(TREE)
    assert again.extracted == 0  # every file's facts came from the store
    assert set(second.edges) == set(first.edges)
    again.close()
