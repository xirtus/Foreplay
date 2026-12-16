# fp-wave20-shoreline-and-hud-polish

- **Timestamp:** `2026-12-16T15:52:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-graphics-wgsl-ui`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-player --bin foreplay-player -- fernbank_hud hyper_land && cargo build --release -p foreplay-player --bin foreplay-player` (repaired=False)

## Task
Wave 20: Eliminate parallel shoreline zebra-stripe foam in hyper_land.wgsl for organic FluidFlux-style curved swash lobes and crystal-clear shallows, and fix HUD overlaps in fernbank_hud.rs based on live user screenshot feedback.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** User provided a live Fernbank screenshot alongside FluidFlux and Hyper UE5 dock/village reference screenshots. Two visual regressions were immediately visible: (1) top-left FERNBANK telemetry pill overlapped the Jetpack/interaction hint box, and bottom key-hint strip overlapped the Lv/Bag/Gear/XP status bar; (2) shoreline foam showed multiple rigid parallel white zebra stripes caused by high-frequency periodic sin(sqrt(depth) * 21.5) and 14.8 waves instead of a single organic, domain-warped breaking swash lip over crystal-clear shallow glass water. Split into two isolated parallel subagent lanes (20A: fernbank_hud.rs, 20B: hyper_land.wgsl).
**Action:**
```
Lane 20A moved FERNBANK status badge to top-right and raised bottom key-hint bar to rect.bottom() - 48.0 with layout regression test; Lane 20B removed periodic multi-band foam in hyper_land.wgsl, replacing it with a single 4-octave FBM-warped organic swash lip, lacy bubble foam (~65% foam reduction), translucent glassy secondary ripple crest, crystal-clear turquoise/sand shallows, and richer warm sand/grass/wet-sand mirror contrast.
```
**Observation:**
```
Both lanes completed cleanly with zero Rust API/binding breaks.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Run combined unit tests (including live Apple Silicon Metal wgpu 30 WGSL validation) and rebuild optimized release binary so the user can immediately playtest the updated Fernbank shoreline and HUD.
**Action:**
```
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-player --bin foreplay-player -- fernbank_hud hyper_land && cargo build --release -p foreplay-player --bin foreplay-player
```
**Observation:**
```
6 passed; 0 failed; 1 ignored (0.14s); release profile finished in 17.40s with 0 warnings.
```
