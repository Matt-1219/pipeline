"""D173: queue supply from a bounded reserve of validated goals."""

import json

import pytest

from pipeline_agents.engineering import supply

DESCRIPTION = ("Feature request: {t}.\n\nRequirements:\n1. a works.\n2. b works.\n"
               "3. c raises ValueError.")


def goal(key, title, proposer="operator (Claude Code, seeded)", acceptance="def test_x(): pass"):
    return {"key": key, "title": title, "description": DESCRIPTION.format(t=title),
            "acceptance": acceptance, "max_items": 1, "protected": [],
            "generated": {"run": "r1", "proposer": proposer}}


def make_root(tmp_path, name):
    root = tmp_path / "runs" / name
    (root / "goals").mkdir(parents=True)
    return root


@pytest.fixture
def world(tmp_path):
    roots = [make_root(tmp_path, "a"), make_root(tmp_path, "b")]
    return tmp_path, roots


def flat_depth(roots_goals):
    return lambda root: len(list((root / "goals").glob("*.json"))) - roots_goals.get(root.name, 0)


def test_provenance_is_conservative():
    assert supply.provenance({"key": "k"}) == "human"
    assert supply.provenance(goal("k", "t")) == "claude"
    assert supply.provenance(goal("k", "t", "flash (operator-initiated, research tools)")) \
        == "flash-operator"
    # nothing unrecognised is counted as autonomous
    assert supply.provenance(goal("k", "t", "some new proposer")) == "claude"
    g = goal("k", "t")
    g["generated"]["provenance"] = "automatic"
    assert supply.provenance(g) == "automatic"


def test_stock_screens_bounds_and_never_raises_autonomy(world):
    main, roots = world
    supply.stock(main, goal("alpha-feature", "Add the alpha feature to a"), roots[0], roots)
    with pytest.raises(ValueError, match="key exists|overlaps"):
        supply.stock(main, goal("alpha-feature", "Add the alpha feature to a"), roots[1], roots)
    with pytest.raises(ValueError, match="overlaps"):
        supply.stock(main, goal("alpha-two", "Add the alpha feature to a"), roots[1], roots)
    with pytest.raises(ValueError, match="validated"):
        supply.stock(main, goal("beta-feature", "Add the beta feature", acceptance=""),
                     roots[0], roots)
    with pytest.raises(PermissionError, match="cannot be recorded as automatic"):
        supply.stock(main, goal("beta-feature", "Add the beta feature"), roots[0], roots,
                     "automatic")
    flash = goal("gamma-feature", "Gamma correction for image pixels", "flash (operator-initiated)")
    path = supply.stock(main, flash, roots[0], roots, "claude")  # downwards is allowed
    assert json.loads(path.read_text())["generated"]["provenance"] == "claude"


def test_replenish_admits_one_per_low_root_fairly_and_retires_the_reserve(world):
    main, roots = world
    for i, root in enumerate(roots):
        for j in range(2):
            words = ["parsing dates", "summing columns", "renaming tables", "caching results"]
            supply.stock(main, goal(f"g{i}{j}-feat", f"Support {words[2 * i + j]} quickly"),
                         root, roots)
    admitted = supply.replenish(main, roots, low=1, depth_of=lambda r: 0)
    assert sorted((a["root"], a["key"]) for a in admitted) == [("a", "g00-feat"),
                                                               ("b", "g10-feat")]
    assert (roots[0] / "goals" / "g00-feat.json").exists()
    assert (main / "runs/goalgen/reserve/a/admitted/g00-feat.json").exists()
    events = [e["event"] for e in supply.ledger(main)]
    assert events == ["intent", "done", "intent", "done"]
    # a root at the watermark gets nothing
    assert supply.replenish(main, roots, low=1, depth_of=lambda r: 1) == []
    # the hourly bound holds over all roots
    again = supply.replenish(main, roots, low=1, max_per_hour=3, depth_of=lambda r: 0)
    assert len(again) == 1


def test_a_crash_between_intent_and_outcome_is_settled_without_a_second_admission(world):
    main, roots = world
    supply.stock(main, goal("crash-feat", "Add the crash feature"), roots[0], roots)
    (path, g), = supply.reserved(main, "a")
    target = roots[0] / "goals" / "crash-feat.json"
    supply._append(main, {"event": "intent", "id": "x1", "key": "crash-feat", "root": "a",
                          "target": str(target), "sha256": supply._sha(g),
                          "provenance": "claude"})
    target.write_text(json.dumps(g))  # the goal was written, then the process died
    settled = supply.recover(main)
    assert settled == [{"event": "recovered", "id": "x1", "key": "crash-feat", "root": "a"}]
    assert supply.reserved(main, "a") == []  # retired, not admitted twice
    assert supply.replenish(main, roots, low=1, depth_of=lambda r: 0) == []


def test_an_intent_with_nothing_written_leaves_the_goal_reserved_for_a_retry(world):
    main, roots = world
    supply.stock(main, goal("retry-feat", "Add the retry feature"), roots[0], roots)
    supply._append(main, {"event": "intent", "id": "y1", "key": "retry-feat", "root": "a",
                          "target": str(roots[0] / "goals" / "retry-feat.json"),
                          "sha256": "0", "provenance": "claude"})
    (admitted,) = supply.replenish(main, roots, low=1, depth_of=lambda r: 0)
    assert admitted["key"] == "retry-feat"
    events = [e["event"] for e in supply.ledger(main)]
    assert events == ["intent", "abandoned", "intent", "done"]


def test_a_reserved_goal_that_became_a_duplicate_is_set_aside_with_its_reason(world):
    main, roots = world
    supply.stock(main, goal("dup-feat", "Add the duplicate feature"), roots[0], roots)
    (roots[1] / "goals" / "other.json").write_text(json.dumps(
        {"key": "other", "title": "Add the duplicate feature"}))
    assert supply.replenish(main, roots, low=1, depth_of=lambda r: 0) == []
    refused = main / "runs/goalgen/reserve/a/refused"
    assert (refused / "dup-feat.json").exists()
    assert "overlaps" in json.loads((refused / "dup-feat.reason.json").read_text())["problems"][0]
    report = supply.report(main)
    assert report["reserve"] == {}
