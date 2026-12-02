"""Read GGUF layout without loading tensors or executing model code."""

import hashlib
import json
import re
import struct
import time
from pathlib import Path

from .qualification import api

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _parse(path: Path):
    size = path.stat().st_size
    with path.open("rb") as f:

        def number(fmt):
            n = struct.calcsize(fmt)
            data = f.read(n)
            if len(data) != n:
                raise ValueError("Truncated GGUF header")
            return struct.unpack(fmt, data)[0]

        def string(read=True):
            n = number("<Q")
            if n > size - f.tell():
                raise ValueError("Invalid GGUF string length")
            if read:
                return f.read(n).decode("utf-8")
            f.seek(n, 1)

        def value(kind, read=False):
            if kind == 8:
                return string(read)
            if kind == 9:
                subtype, count = number("<I"), number("<Q")
                if subtype in SIZES:
                    length = SIZES[subtype] * count
                    if length > size - f.tell():
                        raise ValueError("Invalid GGUF array length")
                    f.seek(length, 1)
                else:
                    for _ in range(count):
                        value(subtype)
                return None
            fmt = {
                0: "<B",
                1: "<b",
                2: "<H",
                3: "<h",
                4: "<I",
                5: "<i",
                6: "<f",
                7: "<?",
                10: "<Q",
                11: "<q",
                12: "<d",
            }.get(kind)
            if fmt is None:
                raise ValueError("Unknown GGUF metadata type")
            return number(fmt)

        if f.read(4) != b"GGUF":
            raise ValueError("Not GGUF")
        version, tensors, keys = number("<I"), number("<Q"), number("<Q")
        if version != 3 or tensors > 100_000 or keys > 100_000:
            raise ValueError("Unsupported or unbounded GGUF header")
        metadata = {}
        for _ in range(keys):
            key = string()
            item = value(number("<I"), key.startswith("general."))
            if key.startswith("general."):
                metadata[key] = item
        entries = []
        for _ in range(tensors):
            name, dimensions = string(), number("<I")
            if dimensions > 8:
                raise ValueError("Invalid tensor dimensions")
            shape = [number("<Q") for _ in range(dimensions)]
            entries.append(
                {"name": name, "shape": shape, "ggml_type": number("<I"), "offset": number("<Q")}
            )
        alignment = metadata.get("general.alignment") or 32
        start = ((f.tell() + alignment - 1) // alignment) * alignment
        entries.sort(key=lambda x: x["offset"])
        for i, entry in enumerate(entries):
            end = entries[i + 1]["offset"] if i + 1 < len(entries) else size - start
            if not 0 <= entry["offset"] <= end <= size - start:
                raise ValueError("Invalid GGUF tensor offset")
            entry["stored_span_bytes"] = end - entry["offset"]
    return size, start, tensors, metadata, entries


def tensors(path: Path):
    """Every tensor's name, shape, type and stored span (header read only)."""
    return _parse(path)[4]


def layout(path: Path):
    size, start, tensors, metadata, entries = _parse(path)
    return {
        "path": str(path),
        "file_bytes": size,
        "header_bytes": start,
        "tensor_count": tensors,
        "metadata": metadata,
        "tensor_storage_span_bytes": sum(t["stored_span_bytes"] for t in entries),
        "largest_tensors": sorted(entries, key=lambda x: x["stored_span_bytes"], reverse=True)[:12],
        "interpretation": "On-disk tensor spans include padding. "
        "Not runtime RSS or peak allocation.",
    }


PLE_TABLE = "per_layer_token_embd.weight"
# llama_model_base helpers that create fused tensors or their separate fallbacks.
SHARED_TENSOR_HELPERS = {
    "create_tensor_qkv": (
        "LLM_TENSOR_ATTN_QKV",
        "LLM_TENSOR_ATTN_Q",
        "LLM_TENSOR_ATTN_K",
        "LLM_TENSOR_ATTN_V",
    ),
    "create_tensor_gate_up_exps": (
        "LLM_TENSOR_FFN_GATE_UP_EXPS",
        "LLM_TENSOR_FFN_GATE_EXPS",
        "LLM_TENSOR_FFN_UP_EXPS",
    ),
}


def _generic(name):
    return re.sub(r"^blk\.\d+\.", "blk.%d.", re.sub(r"\.(weight|bias|scale)$", "", name))


def llama_cpp_compatibility(blob: Path, llama_src: Path, arch="qwen4exp"):
    """Static check: do the GGUF tensor names match what llama.cpp's loader creates?

    Parses llama.cpp's tensor-name table and the architecture's model source as text.
    Nothing is compiled, loaded or executed.
    """
    names = dict(
        re.findall(r"\{\s*(LLM_TENSOR_[A-Z0-9_]+),\s*\"([^\"]+)\"\s*\}",
                   (llama_src / "src/llama-arch.cpp").read_text())
    )
    source = (llama_src / "src/models" / f"{arch}.cpp").read_text()
    tokens = set(re.findall(r"LLM_TENSOR_[A-Z0-9_]+", source))
    for helper, created in SHARED_TENSOR_HELPERS.items():
        if helper + "(" in source:
            tokens |= set(created)
    referenced = {names[t] for t in tokens if t in names}
    present = {}
    for t in tensors(blob):
        present.setdefault(_generic(t["name"]), []).append(t["name"])
    unknown = sorted(n for n in present if n not in referenced)
    return {
        "architecture": arch,
        "gguf_tensor_count": sum(len(v) for v in present.values()),
        "gguf_generic_names": len(present),
        "loader_referenced_names": len(referenced),
        "gguf_names_not_referenced_by_loader": unknown,
        # Informational: optional fused forms and the optional MTP (nextn) block.
        "loader_names_absent_from_gguf": sorted(referenced - set(present)),
        "compatible_names": not unknown,
        "interpretation": "Name-level static check only; shapes, types and numerics are "
        "validated by the loader at runtime, which this check does not run.",
    }


def placement_budget(blob: Path):
    """Bytes by intended placement for a llama.cpp deployment (ADR-008).

    The n-gram PLE table is a per-token row gather that llama.cpp creates lazily, so it
    can stay as clean, reclaimable, file-backed mmap pages instead of device memory.
    """
    entries = tensors(blob)
    gib = 2**30
    ple = sum(t["stored_span_bytes"] for t in entries if t["name"] == PLE_TABLE)
    mtp = sum(t["stored_span_bytes"] for t in entries if "nextn" in t["name"])
    total = sum(t["stored_span_bytes"] for t in entries)
    return {
        "total_GiB": total / gib,
        "ple_table_lazy_mmap_GiB": ple / gib,
        "mtp_nextn_GiB": mtp / gib,
        "device_weights_GiB": (total - ple) / gib,
        "device_weights_without_mtp_GiB": (total - ple - mtp) / gib,
    }


def inspect_flash(output: Path, verify_hashes=False):
    model = "qwen3.8-flash-next:125b-a6b-q4_K_M"
    details = api("/api/show", {"model": model})
    paths = [
        Path(line[5:]) for line in details["modelfile"].splitlines() if line.startswith("FROM ")
    ]
    result = {"model": model, "runtime_inference_enabled": False, "blobs": []}
    allowed = Path("/usr/share/ollama/.ollama/models/blobs").resolve()
    for path in paths:
        if path.resolve().parent != allowed:
            raise PermissionError("Unexpected model blob location")
        item = layout(path)
        if verify_hashes:
            started = time.monotonic()
            digest = hashlib.sha256()
            with path.open("rb") as f:
                while data := f.read(4 * 2**20):
                    digest.update(data)
            item.update(
                sha256=digest.hexdigest(),
                hash_seconds=time.monotonic() - started,
                hash_matches_address=path.name == "sha256-" + digest.hexdigest(),
            )
            if not item["hash_matches_address"]:
                raise ValueError("Model blob integrity mismatch")
        result["blobs"].append(item)
    output.write_text(json.dumps(result, indent=2))
    return result
