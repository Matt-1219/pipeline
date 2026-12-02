import json

import pytest

from pipeline_agents.durable import atomic_json


def test_interrupted_artifact_preserves_previous_record(tmp_path):
    p = tmp_path / "candidate.json"
    atomic_json(p, {"revision": 1})

    def crash(_):
        raise KeyboardInterrupt("Interrupted before rename")

    with pytest.raises(KeyboardInterrupt):
        atomic_json(p, {"revision": 2}, crash)
    assert json.loads(p.read_text()) == {"revision": 1}
    atomic_json(p, {"revision": 2})
    assert json.loads(p.read_text()) == {"revision": 2}
