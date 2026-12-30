# moe-scan

**Static analysis of mixture-of-experts GGUF models** — expert inventory, sampled
per-expert weight statistics, and a hot/cold structure ranking. No GPU, no inference,
no full-tensor loads. Built on [`gguf-mmap`](https://crates.io/crates/gguf-mmap);
zero other dependencies; every tensor-data read is a bounded chunk, so a 19 GB MoE
GGUF never materializes in RAM.

The name honors Aero-by-AI's `moe-scanner` concept (per the fleet's
`reports/aero-repos-lane.md`); the implementation is clean-room — see PROVENANCE.md.

## CLI

```console
$ moe-scan inventory MODEL.gguf          # metadata-only; milliseconds even on 100 GB files
$ moe-scan stats MODEL.gguf --layer 0    # sampled per-expert statistics for one layer
$ moe-scan stats MODEL.gguf --json       # all MoE layers, moe-scan/v1 schema
$ moe-scan hot-cold MODEL.gguf --top 5   # heuristic hot/cold expert ranking
$ echo $?
0
```

Exit codes (fleet convention): `0` scanned successfully · `1` valid GGUF but **no MoE
structure found** · `2` usage / I/O / parse error. Every command prints a final
`RESULT status=... key=value` line for scripting.

### What inventory discovers (no assumptions)

* naming pattern, decided per layer from evidence:
  * `packed_3d` — `blk.N.ffn_gate_exps.weight` `[n_ff, n_embd, n_experts]` (llama.cpp
    stacked form: Qwen3-MoE / Qwen3-VL / gpt-oss / DeepSeek)
  * `per_expert` — `blk.N.ffn_gate.E.weight` legacy per-expert tensors (Mixtral-era),
    and `blk.N.ffn_gate_exps.E.weight`
* shared experts (`ffn_*_shexp`), routers (`ffn_gate_inp.weight`), learned router
  bias (`ffn_gate_inp.bias`, gpt-oss), per-expert projection bias
  (`ffn_gate_exps.bias`, gpt-oss)
* routing fanout metadata read **generically** — any `*.expert_count` /
  `*.experts_used` / `*.expert_used_count` key, cross-validated against tensor dims
  (mismatches are reported, never hidden)
* anything MoE-shaped but unclassifiable goes to `anomalies[]`

### Sampling honesty (stats)

Per expert × role, `moe-scan` reads at most `--sample-blocks M` quantization
super-blocks (default **64**) as ~4 KiB windows at deterministic strides. The JSON
always reports `mode` (`sampled` / `exact`), `blocks_sampled`, `blocks_total` and
`bytes_read` so estimates can never be mistaken for measurements. `--full` reads
every block (exact, linear cost).

Per expert × role it computes:

* `scale_mean` / `scale_max` / `scale_rms` — effective per-element quant scale
  magnitudes (a weight-magnitude proxy — no dequantization needed):
  * q4_K: f16 super-block `d` × 8 unpacked 6-bit sub-block scales (32-elem granularity)
  * q6_K: f16 `d` × 16 signed int8 sub-block scales
  * mxfp4: E8M0 exponent byte → 2^(e-127)
  * q4_0/q4_1/q5_0/q5_1/q5_K/q8_0: super-block `d`; f32/f16/bf16: exact element magnitudes
  * q2_K/q3_K/iq*/nvfp4: **not supported in 0.1.0** — reported as a note, never guessed
* `code_entropy_bits` — Shannon entropy of the 4-bit nibble histogram (specialization
  proxy; q6_K uses the low-nibble `ql` as a documented proxy)
* router metrics: `router_l2` (column norm), `router_share` (softmax over those,
  plus learned bias when present), `router_entropy_bits` per layer

### The hot/cold heuristic (a heuristic — read this twice)

```text
heat = cbrt(gate_rms · up_rms · down_rms) · (1 + 2 · router_share · n_experts)
```

Big quant scales ⇒ big weights ⇒ *possibly* more influence; the router term is a
weight-geometry prior (column norms + any learned bias), **not** observed routing.
True hot/cold needs token traces (the fleet's GUFOXTRC-style hook is the
follow-up). `dead_candidates` (every sampled scale exactly zero) is the one
high-confidence category.

## Library

```rust
use moe_scan::{inventory, open, scan_layer, ScanOptions};
let g = open("model.gguf")?;
let inv = inventory(&g);
let ls = scan_layer(&g, &inv, 0, &ScanOptions::default())?;
println!("{} experts, hottest first: {:?}", ls.experts.len(), ls.hot_order);
# Ok::<(), gguf_mmap::Error>(())
```

## Output schema

`moe-scan/v1` — stable JSON (`--json`) with `schema`, `section`
(`inventory` / `stats` / `hot-cold`), `model`, `moe`, `layers`, `summary`, `notes`.
Two runs on the same file are byte-identical.

## Validation

* synthetic fixtures (exact expectations): packed-3D and per-expert naming, q4_K /
  q6_K / mxfp4 decode, sampling accounting, router norms/softmax/entropy, heat
  ordering, JSON determinism.
* real files (fleet Thor): Qwen3-VL-30B-A3B Q4_K_M (48×128 experts) and gpt-oss-20b
  MXFP4 (24×128 experts) — see PROVENANCE.md for recorded outputs.

## Why

The SuperInstance fleet's flagship demo inspects a Qwen4-35B-A3B MoE download with
zero compute cost: which experts exist, how big they are, which look hot or cold —
before a single token is inferred.
