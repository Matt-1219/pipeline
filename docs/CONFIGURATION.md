# Configuration

All deployment-specific settings live in one TOML file. Pipeline reads `$PIPELINE_CONFIG`, or
`$PIPELINE_HOME/pipeline.toml`, or falls back to the built-in **full-scale** defaults. A file only
needs the keys it changes; tables merge recursively (lists replace). The configuration is
validated before anything starts; `pipeline config` prints the effective result.

Examples: [`configs/full-scale.toml`](../configs/full-scale.toml),
[`configs/small.toml`](../configs/small.toml),
[`configs/heterogeneous-workers.toml`](../configs/heterogeneous-workers.toml),
[`configs/external-endpoints.toml`](../configs/external-endpoints.toml).

## Home directory

`$PIPELINE_HOME` (default: the source checkout when running from one, else the current directory)
holds all durable state under `runs/`. Relative paths in the configuration are relative to it.
The `pipeline` command changes into it before running.

## Reference

### `[paths]`

| Key | Default | Meaning |
|---|---|---|
| `llama_server` | `runtimes/llama.cpp/build/bin/llama-server` | llama.cpp server binary (managed pool, strategic planner, embeddings); `llama-fit-params` is expected beside it |
| `ollama_blobs` | `/usr/share/ollama/.ollama/models/blobs` | Ollama blob store, for models referenced by `ollama_sha256` (read-only; Ollama is never reconfigured) |
| `research_library` | `""` | optional directory of your documents (PDF, text, Markdown, notebooks) |
| `research_index` | `""` | optional bibliography index directory (`taxonomy.json`, `bibliography.jsonl`, `manifest.jsonl`) |

### `[roles.*]`

`strategic`, `manager`, `worker`, `reviewer`: `model` (a key of `[models]` for managed pools),
`timeout` (seconds per bounded model conversation). `roles.strategic` also takes `enabled`,
`backend` (`llama.cpp`) and the GGUF location: `blob` (path) or `blob_sha256` (Ollama digest).

### `[hierarchy]`

| Key | Default | Meaning |
|---|---|---|
| `managers` | `manager-research`, `manager-engineering` | regional managers (`name`, `specialization`); **at least two** |
| `planner` / `plan_reviewer` | `manager-engineering` / `manager-research` | who plans goals and who reviews plans; must differ |
| `workers` | `worker-1` … `worker-8` | coding agents (`name` starting with `worker-`, `specialization`, optional `model`) |
| `worker_slots` | `6` | concurrent coding agents (the first N of `workers`); `$PIPELINE_WORKER_SLOTS` overrides |
| `decode_budget` / `decode_cost` | `6` / `{manager = 4, worker = 1}` | concurrent decode admission: a stream costs its role's units |

A worker without `model` uses `roles.worker.model`. Agents that share a model share one server
(one slot each). **Heterogeneous agents** are just different `model` values. Optional
`regions` maps each manager to its workers (default: workers dealt round-robin to managers); it
is used by cross-region peer review.

### `[review]`

| Key | Default | Meaning |
|---|---|---|
| `policy` | `"manager"` | `manager` (a regional manager reviews; the live-verified policy), `peer` (another coding agent reviews), `peer_then_manager` (both must approve the same candidate) |
| `prefer_cross_model` / `prefer_cross_region` | `true` / `true` | peer reviewers of another model, then of another region, are chosen first |
| `escalate_after` | `2` | peer rejections of one task after which a manager reviews and decides |
| `reassign_after_rejection` | `true` | the next attempt prefers a coding agent whose work on the task was not rejected |
| `worker_attempts` | unset (1 under `manager`, 3 under the peer policies) | coding-agent attempts before a manager implements the task itself |

A reviewer is never an author of the task, under every policy. Approvals bind to the exact
candidate (generation and commit).

### `[models."<name>"]`

Every model a managed pool may serve. Either form:

```toml
[models."qwen3.8:27b"]                  # an Ollama blob, pinned by its digest
ollama_sha256 = "f5f1dd89..."           # sha256 of the GGUF blob
weights_mib = 15770                     # memory projection (MiB) ...
kv_per_slot_mib = 1173                  # ... KV cache per 16K-token slot
compute_mib = 597                       # ... compute buffers
projector_sha256 = "ac3714bf..."        # optional vision projector (page reading)
projector_mib = 1200
speculative = ["draft-mtp"]             # if the GGUF carries an MTP head

[models."my-coder:12b"]                 # a file of your own
path = "models/my-coder-12b-Q8_0.gguf"  # relative to PIPELINE_HOME
sha256 = "<sha256sum of the file>"      # required: every file is verified before it is served
weights_mib = 12083
kv_per_slot_mib = 736
compute_mib = 2500
server = "coder12b"                     # server name (alphanumeric/hyphen)
```

The memory projection is what admission control uses. Measure it without loading the model:
`llama-fit-params -m FILE -c 16384` (metadata only) and use its weights, KV and compute figures.
A model whose file does not match its pinned hash is refused.

### `[pool]`

| Key | Default | Meaning |
|---|---|---|
| `mode` | `managed` | `managed` (platform-owned llama.cpp servers) or `external` (experimental) |
| `floor_gib` | `25` | every server is killed if available memory drops below this |
| `admission_margin_gib`, `swap_growth_gib`, `swap_ceiling_gib` | `2`, `2`, `4` | admission margin; kill on swap growth; refuse to start above this swap use |
| `port_base` | `18100` | first loopback port of the pool's servers |
| `manager_parallel` | `2` | slots of the manager server |
| `manager_ctx` / `worker_ctx` | `49152` / `32768` | tokens per slot |
| `manager_reasoning` / `worker_reasoning` | `3072` / `2048` | default reasoning-token budgets of the servers |
| `manager_speculative`, `manager_draft_max` | `draft-mtp`, `3` | lossless speculative decoding with the model's own MTP head (if listed in its `speculative`) |
| `manager_cache_ram_mib` | `8192` | host-memory prompt cache of the manager server |
| `max_deadline_hours` | `12` | upper bound of one pool session |
| `endpoints`, `allow_remote`, `api_key_env` | — | external mode only, see below |

### `[memory_governor]`

`warning_gib` (no new admissions, dispatch held), `critical_gib`, `emergency_gib` (stop),
`recovery_gib`. Defaults 35/25/20/45 fit a 128 GB host; scale them to yours.

### `[strategic]`

| Key | Default | Meaning |
|---|---|---|
| `initiators` | `["operator"]` | who may start a strategic session; `"scheduler"` lets unattended sessions start windows (they also need an expiring authorization record, `pipeline driver strategy authorize`) |
| `port` | `18080` | loopback port of the strategic server |
| `master_prompt`, `prompt_overlay` | built-in | your own strategic prompt (19 `## <numeral>. <title>` sections) and audited overlay |

The strategic planner is served with a 16K context unless a 32K qualification record exists
(`runs/strategic/qualified-32768.json`, written by a passing run of the qualification protocol
in `pipeline_agents.flash_qualification` at that context).

### `[research]`

`page_readers` (list of `[model, label]`), `reader_families` (label → model family; agreement
counts only across families), `page_verifier`, `embedding_instruction`, `code_corpus` (path
fragment marking code files in the library). Without readers of two families no extracted
equation is ever marked `agreed` (fail closed).

### `[campaign]`

`operator_tick_command`: optional argv of an **external operator agent** started by the
watchdog (placeholders `{main}`, `{state}`, `{prompt}`, `{log}`); empty disables it (default).
`operator_tick_hours`: its time limit. See [SECURITY.md](SECURITY.md) before enabling it.

### `[sandbox]`, `[bench]`

`sandbox.engineering_image` (default `pipeline-eng-sandbox:1`; build it from
`sandbox/engineering/Dockerfile`). `bench.roots`: run roots whose verified goals form the model
benchmark task set.

## External endpoints (experimental)

`pool.mode = "external"` uses OpenAI-compatible servers that you run (Ollama, vLLM, llama.cpp,
LM Studio). `pipeline pool start` then starts no server; it publishes the endpoints in
`[pool.endpoints]`, one per topology server (`manager` and one per coding-agent model; `pipeline
driver topology` lists them), and each request carries the endpoint's `model`.

- Endpoints must be loopback unless `allow_remote = true`, and remote endpoints must be `https`.
- The API key is read from the environment variable named by `api_key_env`; it is never stored.
- Memory admission, the memory/swap/OOM guards, hash pins and the loopback API-key check apply
  only to servers the platform owns. With external servers they are your responsibility.
- llama.cpp-specific request options (reasoning budgets) are sent; servers that reject unknown
  fields will refuse requests.
- Status: covered by simulated tests (a local fake server); not yet exercised with a live
  external provider.

## Hardware and supported configurations

| Configuration | Models | Concurrent coding agents | Pool memory (projected) | Status |
|---|---|---|---|---|
| Full scale (default) | 27B manager ×2 slots, 9B workers, ~125B MoE strategic planner on demand | 6 | ~45 GiB coding pool (planner ~80 GiB alone, exclusive) | developed and operated on one 128 GB unified-memory host (NVIDIA GB10); see [VERIFICATION.md](VERIFICATION.md) for what this repository's extraction ran live |
| Heterogeneous | as above, some agents on another model | 6 | + the second model's server | see VERIFICATION.md |
| Small | one 9B model for managers and agents | 2 | ~17 GiB + floor | configuration-validated, simulation-tested; not live-verified |
| External endpoints | anything OpenAI-compatible | configurable | yours | experimental |

The managed pool needs a llama.cpp build with `llama-server` and `llama-fit-params` (developed
against upstream llama.cpp at `8642541`, version 0.8.0, CUDA). Linux is required (`/proc`
memory accounting, cgroups for OOM attribution, Docker for sandboxed tests).
