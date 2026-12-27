# PARKING_LOT — Killed & Deferred Moonshot Bets

| Bet | Status | Exact Root Cause / Data | Next Unblocking Move |
| --- | --- | --- | --- |
| **M1 (512-wide PTQ)** | **KILLED @ 512 PTQ** | `v4_master` (`1.36°–1.83°`) & `v6_apex` (`3.26°–3.86°`, `138.8°` outlier) fail `<= 1.5°` mean error under naive `max_abs` PTQ; single-thread CPU `i8` (`71.7 ms`) is `2.85×` slower than `f32` (`25.2 ms`) without NEON `sdot`/GPU. | Run **QAT** (Quantization-Aware Training) on Colab T4 for `512`-wide models or use `fp16` (`2×` smaller, native Apple M5 / RTX 3070 tensor speed) + port `WGSL_WORKGROUP_SPEC` to `foreplay-render`. |
| **M3 (`sparse-8` & `p99 <= 20 µs`)** | **KILLED ON `p99 <= 20 µs`** | Mathematically `0` false negatives and **`25.2×` faster p50** (`10.08 vs 254 µs`), but `full-256` `p99 = 38.62 µs` and `sparse-8` `p99 = 65.04 µs` because DFS holds `best_d2 = INF` across rejected spatial subtrees. | Build **per-style sub-trees** (one tiny `Slab` per 16–32 clip cluster) for sparse masks, or switch DFS to a fixed 16-entry best-first min-heap. |
| **G7 (`living_runtime.rs`)** | **DEFERRED** | `CrowdInstinctBank::agent_body_output` unread outside tests; `living_runtime.rs` is outside `foreplay-motion` scope. | Coordinate with living-runtime owner to route `agent_body_output` into rendered skeletons. |
