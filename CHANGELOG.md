# Changelog

## 0.1.0 — 2026-12-30

Initial release.

* Discovery-first MoE inventory: packed-3D (`blk.N.ffn_{gate,up,down}_exps.weight`)
  and per-expert naming, shared experts, routers, learned routing bias (gpt-oss),
  anomalies reported — never assumed from architecture.
* Router fanout from generic `*.expert_count` / `*.experts_used` metadata with
  tensor cross-validation.
* Sampled per-expert statistics via bounded chunk reads: effective quant-scale
  mean/max/rms and 4-bit code entropy for q4_K, q6_K, mxfp4, q4_0/q4_1/q5_0/q5_1/
  q5_K/q8_0, f32/f16/bf16; `--sample-blocks` (default 64) / `--full` accounting in
  every result.
* Hot/cold heuristic ranking (documented as a heuristic).
* CLI subcommands `inventory` / `stats` / `hot-cold`, `moe-scan/v1` JSON schema
  (byte-stable across runs), exit codes 0/1/2, RESULT lines.
* Validated on Jetson Thor against Qwen3-VL-30B-A3B Q4_K_M (48x128 experts,
  inventory 39 ms, all-layer sampled stats 6.4 s / 183 MB read) and gpt-oss-20b
  MXFP4 (24x32 experts, inventory 70 ms).
