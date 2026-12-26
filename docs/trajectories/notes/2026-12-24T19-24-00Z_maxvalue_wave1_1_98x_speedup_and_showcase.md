# Trajectory Note: MaxValue Wave 1 — `1.98×` Real `1080p` Speedup, Real RockForge/Neptune/MatSynth Showcase, `0` Buffers Over `128 MiB`

- **Date:** 2026-12-24
- **Skills:** `/maxvalue`, `/fpdev`, `/kintsugi`, `/moonshot`
- **Ledger:** `docs/maxvalue/rays-house/VALUE_LEDGER.md`
- **Review HTML:** `docs/amok/rays-house/live_wire_review.html`

## Verified Wave 1 Outcomes
1. **MV-S1 (`rt_proving_ground.rs`, `EV=50.0`):** Fixed 3 black plunge-pool polygons by relocating submerged `BoxOccluder3D`s behind cliff lip; upgraded pool & terrain to `128×128` MatSynth zones (wet basalt, sand, muddy dirt ruts, forest compost, frost ledges), waterfall to 64-col sculpted chutes + 7 foam cushions, and boulders to `foreplay_core::rock_forge::cook_rock_recipe` mossy rocks (`293,975` tris, `2.54×` more geometry).
2. **MV-S2 (`pipeline.rs`, `soma_hologram_rt.rs`, `EV=40.0`):** Fused `soma_pack+eval+apply` → 1 pass inside `rh_denoise_resolve_encoder`, `16` px/thread (`518 → 32.4 MiB` SRAM loads), `rh_soma_metrics` `66.4 MiB → 8.1 KiB` atomic counter, `~498 MiB/frame` DRAM traffic cut, gated redundant M3 GI off when Soma is active (`1080p` VRAM `1,194.48 → 798.98 MiB`, `-33.1%`; `31/31` PASS, `0` warnings).
3. **MV-S3 (`gpu_hploc.rs`, `EV=32.0`):** Morton `surface_area` tie-break + 6-rotation BVH2 treelet pass: mixed-scale 4,096-tri `0.8073×` vs Turbo, synthetic `0.8670×`, real Fernbank `1.0860× → 1.0551×` (`3/3` PASS, `0` warnings).
4. **MV-S4 (`causal_matsynth.rs`, `EV=32.0`):** Compacted `CausalSurfaceEvalAux` `80 → 48 B` (`158.2 → 94.9 MiB` at `1080p`, `-40.0%`; `1080p OVER: -`; `0` errors / `0` warnings).

## Verifier Gates (`passed: true`)
- `fernbank_island --rt-ab-moonshots docs/amok/rays-house/assets/captures/mv_w1`: **Baseline `p50=111.28ms` vs Moonshot `p50=56.31ms` (`1.98×` faster!)**, `ray_skip_pct=93.87%`, `non_finite_count=0`, `all_passed=true`.
- `fernbank_island --rt-verify`: **`all_passed=true | M1=true M2=true M3=true`**.
- `python3 scripts/check_rayshouse_wiring.py --strict`: **PASS (exit 0, `0` islands, `0` counter-only toggles, `5/5` player-exposed, `1080p OVER: -`)**.
- **Cleaned up:** `/tmp/mv-w1-s{1,2,3,4}` removed.
- **Stop condition #1:** Remaining polish items (`EV=8` Soma GI gain match, `EV=6` `MAX_LEAF_TRIS=4`) fall below autonomous `EV >= 10` threshold.
