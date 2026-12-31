# AMOK_STATE — Instinct Moonshots (`M1–M5`)

- **Branch / Worktree:** `gemini/instinct-moonshots-amok` @ `wt-amok-moonshots` (base: `f48f13212` Wave 12 `flow_engine`)
- **Execution Mode:** 5-wide parallel `Hidarizukai` authoring blitz (`zero` Cargo RAM contention during write) → 1 shared `--release` build/test/probe sweep (`/tmp/amok-moonshots`, `CARGO_BUILD_JOBS=2`) → honest Kill/Crystallize verdicts.
- **Unit Tests:** `cargo test -p foreplay-motion --release --lib -- flow_engine::` → **`56 passed; 0 failed`** (`0.17s`).

| Bet | Module + Probe | Verdict | Key Verified `--release` Metric (Apple M5) |
| --- | --- | --- | --- |
| **M1** | `distill_int8.rs` + `probe_m1_distill_int8.rs` | **`PARTIAL / PTQ KILLED @ 512`** | `256`-wide `100style_cmu`: **`0.45°–0.55°` (`PASS`), `4.00×` smaller weights**. `512`-wide `v4_master`: `1.36°–1.83°`; `v6_apex`: `3.26°–3.86°` (`max=138.8°`). CPU `i8` `76.2 ms` vs `f32` `33.1 ms` (all 8 lanes `black_box`'d; needs GPU/NEON `sdot`). |
| **M2** | `rig_chain.rs` + `probe_m2_rig_chain.rs` | **`PASS`** | Compile **`1.17–4.90 µs/rig`** (`< 1,000 µs`). Honest zero-alloc `sk.find()` comparison: human **`1.44×`**, quadruped **`4.17×`**, avian **`1.27×`**, marine **`1.27×`**. `0` allocs/tick. |
| **M3** | `slab_256.rs` + `probe_m3_slab256.rs` | **`KILLED (p99 > 20 µs)` / `25.2×` EXACT WIN** | `N=50,000 × 256` clips: **`0` false negatives** (`200/200`). `full-256`: **`p50=10.08 µs` (`25.2×` vs BF `254 µs`)**, `p99=38.62 µs` (`31.6×` vs `1,218.8 µs` BF). `sparse-8`: `p50=28.33 µs`, `p99=65.04 µs`. |
| **M4** | `phase_flow.rs` + `probe_m4_phase_flow.rs` | **`PASS`** | Real `deepphase_open_v4_fast.fppae001`: `encode_window_into` **`p50=78.62 µs / p99=129.75 µs`**. Pop ratio: **`0.65×`** WITH inertializer vs **`10.41×`** WITHOUT (**`15.91×` pop reduction**). |
| **M5** | `spec_match.rs` + `probe_m5_spec_match.rs` | **`PASS`** | `256` walkers × `300` frames (`44,864`-frame `own::database`): **`SyncBurst` `p99=205.9 / max=321.7 µs`** → **`StaggeredBatch` `p99=37.7 / max=38.6 µs`** (`5.46×` p99 cut, `8.33×` max cut, `1.85%` drift invalidation). |
