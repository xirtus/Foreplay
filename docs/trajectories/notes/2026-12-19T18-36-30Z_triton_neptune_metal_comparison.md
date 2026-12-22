# 2026-12-19T18-36-30Z_triton_neptune_metal_comparison

- **Timestamp:** `2026-12-19T18:36:30Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-wgpu-water-benchmark`
- **Verifier:** `PASS` via `WGPU_BACKEND=metal cargo test --locked -p foreplay-ultrawater -- --test-threads=1` (repaired=True)

## Task
Finish the Neptune-to-Triton reverse integration and compare both water paths for visual quality and optimization in the same benchmark.

## Context
Standalone foreplay-ultrawater reference bench 295ff9e, current Neptune main 33c80a9, Apple M5 Metal, 16 GiB, macOS 27.0.1. Worktree codex/triton-water-ab. Engine integration remains on the independently reviewed reference branch.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Reuse the same island, weather, views, and renderer to make backend differences observable. Keep the benchmark change independent of the shipping showpiece.
**Action:**
```
git -C /tmp/codex-triton-reference worktree add -b codex/triton-water-ab /Users/xmacbookm5/.codex/worktrees/triton-water-ab/fp-engine 295ff9e; assign raster/RT, falls, and replay methodology to three subagents
```
**Observation:**
```
Pinned Neptune to 33c80a9 through a single workspace dependency, and reused one shared reverse-to-forward depth bridge in the two adapters.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Add one reproducible switch for each water subsystem and obtain measurements through the capture entry point.
**Action:**
```
Build ultra_water and run three 320×180 Pier dive variants and a Neptune Waterfall probe with --bench-json
```
**Observation:**
```
Metal smoke passed all four modes. Ray-query mode bound 264,024 opaque terrain/pier triangles. Pass-boundary timestamps provided GPU timing after encoder-only and empty-pass marker attempts yielded null.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Use warmed fresh processes and alternating order to reduce cross-mode simulation state and ordering bias.
**Action:**
```
python3 /tmp/codex-triton-ab-run.py --binary /tmp/codex-foreplay-water-target/debug/ultra_water --workdir /Users/xmacbookm5/.codex/worktrees/triton-water-ab/fp-engine --out /Users/xmacbookm5/.codex/visualizations/2026/12/19/01a28f37-c967-7141-8e84-e0f8797a8d59/triton-water-ab --case ocean --case breakers --case pier --case falls --repeats 3 --width 960 --height 540 --warmup 45 --frames 120
```
**Observation:**
```
33 processes exited successfully. Triton/Neptune raster/RT drained latency medians were 2.74/3.25/4.43 ms ocean, 6.28/6.53/8.58 breakers, 6.35/7.06/9.23 pier; falls Triton/Neptune 5.47/8.12. Breakers GPU only 3.39/3.24/5.05. Ocean raster/RT PNGs matched byte-for-byte in all three pairs. Metal total GPU allocator report was unavailable; the report distinguishes process peak RSS and counted Neptune allocations.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Synchronize the test assertions with the GPU completion events they validate.
**Action:**
```
cargo test --locked -p foreplay-ultrawater -- --test-threads=1; update the Ultra test to drain its frame-30 calibration before consuming it, and make the island test harvest the completed query after PNG readback
```
**Observation:**
```
The initial runs exposed queue-dependent assertions 'calibrated by frame 40' and 'the water query read back'. The scoped Ultra retest passed with calibrated bias 0.274. Production replay code and measured outputs were unchanged by the test synchronization.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Keep the verified comparison and its commands on a reference-only pull request and share the result with Fernbank contributors.
**Action:**
```
Run the full serial Metal suite after synchronizing both tests, run fpkit scan --write --strict, and post Foreplay PR #19 and the receipt to PR #4.
```
**Observation:**
```
92 passed / 0 failed on code 2dd8be1. The strict scan checked 66 plugins with zero errors. Foreplay #19 base codex/triton-reference-recovery is draft and clean. Coordination receipt https://github.com/xirtus/Foreplay/pull/4#issuecomment-7872592019.
```

## Verifier Notes
92 tests passed on Apple M5 Metal after the final edit. All 33 fresh benchmark processes passed and produced matched PNG and JSON receipts. Strict catalog scan passed.
