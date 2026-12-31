# AMOK State — `flora-live-2026`

- **Branch:** `antigravity/flora-live-perf` (base `origin/master` @ `ce8618ba2`, zero conflict with `origin/master` @ `6b8cb5189`)
- **Serial Spine (`S0`):** Locked `FrameU::{causal_a, causal_b}` (`688 <= 768 B`), `vis_wind` (`bgl0:2` / `cull_bgl:6`), `DrawIndexedIndirectArgs` (`48 B` stride), `light.wgsl::shade_leaf` 7-arg preservation for `floor.wgsl`, and bit-identical `SpruceShoot`/`PineTuft` SDFs across `common.wgsl` + `omm.rs`.
- **Wave Schedule:**
  - **Phase 0 (3 parallel read-only scouts):** `8e0f4e35` (Perf-Floor), `d8f67927` (Realism & Ecosystem), `44dafe35` (DEEPREACH 16-approach synthesis).
  - **Wave 1 (3 strictly disjoint parallel artisans):** `99f62880` (`M1+M2` GPU/Shaders), `8cf4298c` (`M3` `floor.rs`), `bbe75359` (`M4` Conifers/Autumn/DNA Bridge).
  - **Pre-Compile Gate (`f5c37a1a`, zero-history `GAP_AUDITOR`):** `0 compile / 0 Naga / 0 P0`; caught 3 P1s (`bark_opaque` fade level, `main_step` 4 m stitch, Fresnel `NaN` guard) + 5 P2s — **all 8 closed before build**.
  - **Apple M5 Metal Verification (`task-1536` → cypress column fix → `task-1566`):** **`86 / 86` tests passed** + 19 real `1280×720` Apple M5 Metal renders captured & visually inspected (`w1`, `w1_nohaze`, `w1_autumn`, `w1_calm`).
- **Final Gate Status:** `ZERO_GAP_SIGNOFF: SHIP` — fresh zero-history `GAP_AUDITOR` (`e4e0e7f6`) verified **`0 P0 / 0 P1`** (3 doc/parked P2 nits), zero host-path leaks, strict `#889` scope, `MPL-2.0` headers intact, and zero conflict with `origin/master`.
