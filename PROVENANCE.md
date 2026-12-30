# PROVENANCE — moe-scan 0.1.0

## Clean-room status

`moe-scan` is an original, clean-room Rust implementation written for the
SuperInstance fleet on 2026-12-30 on a Jetson Thor (aarch64, Ubuntu 24.04).
No source code was copied from any external project. The public formats it
consumes are documented specifications, and its block-layout knowledge was
**read** (not transcribed) from open-source definitions as interfaces:

* **GGUF container** — the published GGUF specification (parsing is delegated
  entirely to the fleet's own `gguf-mmap` crate).
* **Quantization block layouts** (`block_q4_K`, `block_q6_K`, `block_mxfp4`,
  and the 32-element types' offsets; the 6-bit scale/min interleave
  semantics mirrored by `scale_min_k4`): structural facts observed from
  llama.cpp upstream `ggml/src/ggml-common.h` (a local checkout at
  `~/llama.cpp-upstream`, q4_K struct ≈ :327-338, q6_K ≈ :362-368, mxfp4 ≈
  :214-218) and the reference decoder `get_scale_min_k4` in
  `ggml/src/ggml-quants.c` (≈ :877-884), cross-checked against the
  `dequantize_row_q4_K` loop. The Rust implementations were written fresh
  from these layouts and validated against synthetic fixtures with exact
  expected values (`tests/scan.rs`).
* **MoE tensor naming** (`blk.N.ffn_{gate,up,down}_exps`, `ffn_*_shexp`,
  `ffn_gate_inp`) — llama.cpp `gguf-py/gguf/constants.py` (≈ :1645-1655)
  as documented in `~/fleet-handoff/reports/qwen4-demo-plan.md` §0; the
  crate **discovers** naming per file and never assumes an architecture
  (`general.architecture` is read generically; verified against
  `qwen3vlmoe` and `gpt-oss` files actually on this machine).

## Concept-name attribution

The **name and concept** — a per-expert analysis tool for MoE GGUFs — honor
Aero-by-AI's `moe-scanner` project, staged as a snapshot in this fleet at
`~/fleet-handoff/reports/aero-repos-lane.md` (line 22: “`moe-scanner` (Py):
per-expert analysis for MoE GGUFs → `moe-scan-rs` for Qwen4-35B-A3B”).
No Python source was read or ported; this crate shares the concept, not the
code.

## Dependency

* `gguf-mmap = "0.2"` (crates.io) — the fleet's own sibling crate
  (github.com/SuperInstance/gguf-mmap), used for GGUF parsing and bounded
  tensor chunk reads. No other dependencies, in the lib or the CLI.

## Design honesty (what the outputs are NOT)

* **Sampled statistics are estimates.** `stats` reads at most
  `--sample-blocks M` (default 64) quant super-blocks per expert × role
  through deterministic ~4 KiB windows; JSON carries `mode`,
  `blocks_sampled`, `blocks_total`, `bytes_read` with every result. Exact
  numbers require `--full` (documented linear-cost mode).
* **Hot/cold is a heuristic.** `heat = cbrt(gate·up·down scale_rms) ×
  (1 + 2·router_share·n_experts)` is a weight-geometry prior from stored
  quant scales and router column norms (plus learned bias where the model
  ships one). It is NOT observed token routing; only runtime traces can
  establish that, and moe-scan is deliberately a zero-inference tool.
* `code_entropy_bits` for q6_K reflects the low-nibble `ql` bytes as a
  documented proxy; q2_K/q3_K/iq*/nvfp4 scale layouts are declared
  unsupported in 0.1.0 (reported via `notes`, never guessed).
* `sha256` is intentionally `null` in model blocks: 0.1.0 never does
  full-file reads.

## Development evidence

* Synthetic test suite (5 lib + 5 integration tests, `cargo test --release`
  green 2026-12-30) with exact expected values for both naming patterns and
  q4_K/q6_K/mxfp4 decoders.
* Real-file smoke: `~/models/Qwen3-VL-30B-A3B-GGUF/Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf`
  (19 GB, Q4_K_M) and `~/models/wide6local/gpt-oss-20b-MXFP4.gguf` (12 GB,
  MXFP4), read in place; outputs recorded in the fleet build log.
