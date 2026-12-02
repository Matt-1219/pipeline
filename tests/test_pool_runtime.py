"""Pool runtime pure logic (no models loaded; not inference evidence)."""

import os

import pytest

from pipeline_agents import pool_runtime as pr


def test_server_command_is_loopback_keyed_and_bounded():
    spec = pr.ServerSpec("ornith-a", "ornith-1.5:9b", parallel=4)
    cmd = pr.server_command(spec, 18102)
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1" and "0.0.0.0" not in cmd
    assert cmd[cmd.index("-c") + 1] == str(4 * 16384) and cmd[cmd.index("-np") + 1] == "4"
    assert "--no-kv-unified" in cmd and "--api-key-file" in cmd and "--metrics" in cmd
    assert str(pr.MODELS["ornith-1.5:9b"].blob) in cmd


def test_specs_are_validated_and_models_restricted():
    for bad in (
        pr.ServerSpec("x", "qwen3.5:35b-a3b"),
        pr.ServerSpec("x", "qwen3.8-flash-next:125b-a6b-q4_K_M"),
    ):
        with pytest.raises(PermissionError):
            bad.validate()
    with pytest.raises(ValueError):
        pr.ServerSpec("bad name!", "ornith-1.5:9b").validate()
    with pytest.raises(ValueError):
        pr.ServerSpec("x", "ornith-1.5:9b", parallel=9).validate()
    # D149: slots up to 64K (the KV cache is in the memory plan); larger is refused
    pr.ServerSpec("m", "qwen3.8:27b", 2, ctx_per_slot=49152).validate()
    for ctx in (1024, 65537):
        with pytest.raises(ValueError):
            pr.ServerSpec("m", "qwen3.8:27b", 2, ctx_per_slot=ctx).validate()
    small = pr.ServerSpec("m", "qwen3.8:27b", 2, ctx_per_slot=32768).predicted_bytes()
    assert pr.ServerSpec("m", "qwen3.8:27b", 2, ctx_per_slot=49152).predicted_bytes() > small
    with pytest.raises(ValueError):
        pr.PoolRuntime([pr.ServerSpec("a", "ornith-1.5:9b")], deadline=13 * 3600)
    with pytest.raises(ValueError):
        pr.PoolRuntime([pr.ServerSpec("a", "ornith-1.5:9b")] * 2)


def test_predictions_match_projection_and_respect_the_floor():
    gib = 2**30
    preferred = [
        pr.ServerSpec("m", "qwen3.8:27b", 2),
        pr.ServerSpec("a", "ornith-1.5:9b", 4),
        pr.ServerSpec("b", "ornith-1.5:9b", 4),
    ]
    assert 32 * gib < pr.predicted_bytes(preferred) < 36 * gib
    assert pr.POOL_FLOOR == 25 * gib and pr.SWAP_GROWTH == 2 * gib


def test_only_platform_pool_servers_are_recognized():
    assert not pr.is_pool_server(os.getpid()) and not pr.is_live_pool_guard(os.getpid())
    assert not pr.is_pool_server(1)


def test_speculative_decoding_is_opt_in_whitelisted_and_projected():
    """D63: the 27B's built-in MTP head (one nextn layer in the same pinned blob) drives
    llama.cpp's draft-mtp speculative decoding; nothing else is accepted."""
    plain = pr.ServerSpec("m", "qwen3.8:27b", 2)
    assert "--spec-type" not in pr.server_command(plain, 18101)  # off by default
    spec = pr.ServerSpec("m", "qwen3.8:27b", 2, speculative="draft-mtp", draft_max=3)
    cmd = pr.server_command(spec, 18101)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "3"
    assert "-md" not in cmd and str(pr.MODELS["qwen3.8:27b"].blob) in cmd  # no second file
    # measured +1.7 GiB (evidence/mtp-bench-1111); the projection carries 2 GiB
    assert spec.predicted_bytes() - plain.predicted_bytes() == pr.SPEC_MARGIN_MIB * pr.MIB
    with pytest.raises(PermissionError):  # Ornith's blob has no qualified MTP head
        pr.ServerSpec("o", "ornith-1.5:9b", speculative="draft-mtp").validate()
    for bad in ({"speculative": "ngram-mod"}, {"speculative": "draft-mtp", "draft_max": 0},
                {"speculative": "draft-mtp", "draft_max": 17}):
        with pytest.raises(ValueError):
            pr.ServerSpec("m", "qwen3.8:27b", **bad).validate()
