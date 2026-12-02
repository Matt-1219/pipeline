"""Boundaries introduced by the public extraction: configuration, roster and topology derived
from it, external endpoints, the self-target refusal and opt-in operator ticks.

All of these run without models (simulated); none is live-model evidence."""

import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from pipeline_agents import agents, config, models

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("*.toml"))


def _effective(tmp_path, toml: str | None, code: str) -> dict:
    """Run ``code`` (which prints JSON) in a fresh interpreter with the given configuration."""
    env = {**os.environ, "PIPELINE_HOME": str(tmp_path)}
    env.pop("PIPELINE_WORKER_SLOTS", None)
    if toml is not None:
        path = tmp_path / "pipeline.toml"
        path.write_text(toml)
        env["PIPELINE_CONFIG"] = str(path)
    else:
        env.pop("PIPELINE_CONFIG", None)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         timeout=120)
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    return json.loads(out.stdout)


TOPO = ("import json; from pipeline_agents.engineering.driver import engineering_topology; "
        "from pipeline_agents import agents; print(json.dumps({'topo': engineering_topology(), "
        "'roster': agents.ROSTER}))")


def test_the_built_in_defaults_are_the_full_scale_configuration(tmp_path):
    out = _effective(tmp_path, None, TOPO)
    names = [s["name"] for s in out["topo"]]
    assert names == ["manager", "ornith"]
    assert out["topo"][0]["parallel"] == 2 and out["topo"][0]["ctx_per_slot"] == 49152
    assert out["topo"][1]["parallel"] == 6  # six concurrent coding agents
    managers = [r for r in out["roster"] if r[1] == "manager"]
    assert len(managers) == 2 and len([r for r in out["roster"] if r[1] == "worker"]) == 8


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_every_shipped_example_configuration_loads_and_validates(path):
    cfg = config.load(path)
    assert cfg["hierarchy"]["worker_slots"] >= 1


def test_the_small_configuration_shares_one_model_and_keeps_roles_apart(tmp_path):
    out = _effective(tmp_path, (ROOT / "configs" / "small.toml").read_text(), TOPO)
    topo = {s["name"]: s for s in out["topo"]}
    assert topo["manager"]["model"] == "ornith-1.5:9b"
    assert topo["ornith"]["parallel"] == 2 and "speculative" not in topo["manager"]
    assert [r[0] for r in out["roster"] if r[1] == "worker"] == ["worker-1", "worker-2"]


def test_heterogeneous_workers_get_one_server_per_model(tmp_path):
    toml = (ROOT / "configs" / "heterogeneous-workers.toml").read_text()
    out = _effective(tmp_path, toml, TOPO)
    topo = {s["name"]: s for s in out["topo"]}
    assert topo["ornith"]["parallel"] == 3 and topo["coder12b"]["parallel"] == 3
    assert topo["coder12b"]["model"] == "example-coder:12b"


@pytest.mark.parametrize("toml, message", [
    ('[hierarchy]\nmanagers = [{name = "m1"}]\nplanner = "m1"\nplan_reviewer = "m1"\n',
     "at least two"),
    ('[hierarchy]\nplan_reviewer = "manager-engineering"\n', "must not be the planner"),
    ('[hierarchy]\nworker_slots = 9\n', "worker_slots"),
    ('[models."x:1b"]\npath = "x.gguf"\nweights_mib = 1\nkv_per_slot_mib = 1\ncompute_mib = 1\n',
     "sha256"),
    ('[roles.manager]\nmodel = "unknown:1b"\n', r"not in \[models\]"),
    ('[strategic]\ninitiators = ["anyone"]\n', "initiators"),
])
def test_invalid_configurations_fail_before_anything_starts(tmp_path, toml, message):
    path = tmp_path / "bad.toml"
    path.write_text(toml)
    with pytest.raises(config.ConfigError, match=message):
        config.load(path)


def test_managers_are_identified_by_role_not_by_model():
    assert set(models.MANAGERS) == {r[0] for r in agents.ROSTER if r[1] == "manager"}
    assert models.PLANNER != models.PLAN_REVIEWER
    assert models.PLANNER in models.MANAGERS and models.PLAN_REVIEWER in models.MANAGERS


def test_strategic_sessions_are_operator_initiated_by_default():
    assert models.STRATEGIC_INITIATORS == ("operator",)


# ---- external endpoints (experimental): the request reaches the configured server with the
# provider's model name; loopback is required unless explicitly allowed (and then https only)


class _Recorder(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Recorder.seen.append({"path": self.path, "body": body,
                               "auth": self.headers.get("Authorization")})
        reply = {"choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
                 "usage": {"completion_tokens": 1}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_an_external_pool_routes_each_server_to_its_endpoint_with_the_model_name(tmp_path,
                                                                                monkeypatch):
    from pipeline_agents import pool_host
    from pipeline_agents.engineering.toolloop import PoolClient

    server = http.server.HTTPServer(("127.0.0.1", 0), _Recorder)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        topo = [{"name": "manager", "model": "qwen3.8:27b"},
                {"name": "ornith", "model": "ornith-1.5:9b"}]
        endpoints = {"manager": {"url": url, "model": "provider/manager-model"},
                     "ornith": {"url": url}}
        record = pool_host.external_record(topo, endpoints, 3600)
        state = tmp_path / "pool"
        state.mkdir()
        (state / "pool.json").write_text(json.dumps({**record, "api_key_env": "PIPELINE_TEST_KEY"}))
        monkeypatch.setenv("PIPELINE_TEST_KEY", "secret-from-env")
        read = pool_host.read(state)
        assert read["key"] == "secret-from-env"
        client = PoolClient(pool_host.endpoint(read, "manager"), read["key"])
        out = client.chat([{"role": "user", "content": "ping"}], [], 16, 30)
        assert out["content"] == "pong"
        seen = _Recorder.seen[-1]
        assert seen["path"] == "/v1/chat/completions"
        assert seen["body"]["model"] == "provider/manager-model"
        assert seen["auth"] == "Bearer secret-from-env"
        with pytest.raises(KeyError):
            pool_host.endpoint(read, "unconfigured")
        with pytest.raises(ValueError, match="lacks servers"):
            pool_host.external_record(topo, {"manager": {"url": url}}, 3600)
    finally:
        server.shutdown()


def test_remote_endpoints_are_refused_by_default():
    from pipeline_agents.engineering.toolloop import PoolClient

    for url in ("http://10.0.0.5:8000", "https://api.example.com", "http://example.com"):
        with pytest.raises(PermissionError, match="loopback"):
            PoolClient(url, "k")


def test_the_operator_tick_is_disabled_unless_a_command_is_configured(tmp_path):
    from pipeline_agents.campaign import watchdog

    state = tmp_path / "campaign"
    state.mkdir()
    (state / "campaign.json").write_text(json.dumps({"deadline": 4102444800, "roots": []}))
    (state / "CLAUDE_TICK.md").write_text("instructions")
    out = watchdog.claude_tick(tmp_path, state)
    assert "disabled" in out or out == "no campaign"
    assert not (state / "claude-tick.json").exists()




def test_cli_arguments_relative_to_the_caller_survive_the_change_to_home(tmp_path):
    from pipeline_agents.cli import _absolute

    caller, home = tmp_path / "checkout", tmp_path / "home"
    (caller / "examples").mkdir(parents=True)
    (caller / "examples" / "g.json").write_text("{}")
    (home / "runs" / "r").mkdir(parents=True)
    out = _absolute(["runs/r", "examples/g.json", "--seconds", "60", "KEY"], caller, home)
    assert out == ["runs/r", str(caller / "examples" / "g.json"), "--seconds", "60", "KEY"]
