import json

from pipeline_agents.engineering.driver import status


def test_status_lists_known_flaky_tests(tmp_path):
    root = tmp_path / "run"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "flaky.json").write_text(json.dumps(
        {"t.py::a": {"count": 2, "last": 1.0}}))
    text = status(root)
    assert "known flaky tests: 1" in text
    assert "flaky: t.py::a (seen 2 times)" in text


def test_status_no_flaky_section_without_file(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    text = status(root)
    assert "flaky" not in text


def test_status_no_flaky_section_with_empty_file(tmp_path):
    root = tmp_path / "run"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "flaky.json").write_text("{}")
    text = status(root)
    assert "known flaky tests" not in text


def test_status_orders_by_count_then_id_and_caps_at_five(tmp_path):
    root = tmp_path / "run"
    (root / "tests").mkdir(parents=True)
    data = {
        "t.py::b": {"count": 1, "last": 1.0},
        "t.py::a": {"count": 3, "last": 1.0},
        "t.py::c": {"count": 2, "last": 1.0},
        "t.py::d": {"count": 2, "last": 1.0},
        "t.py::e": {"count": 5, "last": 1.0},
        "t.py::f": {"count": 4, "last": 1.0},
        "t.py::g": {"count": 1, "last": 1.0},
    }
    (root / "tests" / "flaky.json").write_text(json.dumps(data))
    text = status(root)
    assert "known flaky tests: 7" in text
    lines = text.splitlines()
    idx = lines.index("known flaky tests: 7")
    shown = lines[idx + 1: idx + 6]
    assert shown == [
        "  flaky: t.py::e (seen 5 times)",
        "  flaky: t.py::f (seen 4 times)",
        "  flaky: t.py::a (seen 3 times)",
        "  flaky: t.py::c (seen 2 times)",
        "  flaky: t.py::d (seen 2 times)",
    ]
    assert "t.py::b" not in " ".join(shown)
    assert "t.py::g" not in " ".join(shown)


def test_status_bad_flaky_file_ignored(tmp_path):
    root = tmp_path / "run"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "flaky.json").write_text("not json")
    text = status(root)
    assert "known flaky tests" not in text
