# 2026-12-17T12-02-11Z_fp_engine_poseidon_ifft_ocean

- **Timestamp:** `2026-12-17T12:02:11Z`
- **Teacher:** `openai/gpt-5.4` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-metal-ocean`
- **Verifier:** `PASS` via `cargo test -p foreplay-render ifft_ocean` (repaired=True)

## Task
Upgrade crates/foreplay-render/src/ifft_ocean.rs with Suprasurfer/Poseidon quartic chop(k) lowpass + chopLean=0.62, analytic lambda_min Jacobian foam + 4-tap +-0.5 texel spatial tent blur + 0.03*U10 wind drift, and Toksvig variance-preserving roughness (lostVar) + Solonenko-Mobley Jerlov 1C 2-tap crest SSS while keeping all public APIs 100% backwards-compatible.

## Context
Repo: fp-engine, crate: foreplay-render, file: crates/foreplay-render/src/ifft_ocean.rs (EDIT THIS FILE ONLY)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read ifft_ocean.rs, Poseidon vendor modules (spectrum.js, maps.js, params.js, Ocean.js, fft.js, water.js, oceanSurfaceMaterial.js), and fp-engine callers (hyper_land, fluid_flux) to verify exact constants, Stockham IFFT Fourier sign conventions, and mipmap/API invariants before editing.
**Action:**
```
read_file(crates/foreplay-render/src/ifft_ocean.rs, /Users/xmacbookm5/Projects/suprasurfer/game/src/vendor/poseidon/*) && cargo test -p foreplay-render ifft_ocean
```
**Observation:**
```
Baseline 6/6 tests passed. Verified Poseidon constants (chopFalloff=0.28, chopFloor=0.20, chopLean=0.62, FOAM_DRIFT_FRACTION=0.03, foamSpread=1.32, BLUR_W_MAX=0.30, FOAM_INJECT_GAIN=1.048, FEATURE_DIV=45.0, ROUGH_FLOOR=0.075, ROUGH_FROM_VAR=0.60, ROUGH_FROM_FOOT=0.30, ROUGH_FOOT_SCALE=0.55, ROUGH_MAX=0.60, Jerlov 1C a=[0.2360,0.0760,0.1050] b=[0.3140,0.3650,0.5140] g=0.924, CREST_RADIUS=5.0, SSS_DEPTH=0.80, SSS_G=0.62, LIP_TIP=0.60, LIP_BASE=3.00). Identified that test #6 enforces exact 2x2 box-filter mip downsampling on displacement_tex and normal_foam_tex, and that exp(-i*omega*t) with exp(+i*k.x) IFFT keeps wave travel, crest lean, and wind drift aligned downwind.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement quartic chop(k) lowpass + crest lean (0.62) in cs_time_evolve_spectrum, analytic lambda_min + ping-pong Rgba16Float 2DArray 4-tap +-0.5 texel tent blur + 0.03*U10 wind drift in cs_merge_displacement_normal_foam, and add CPU reference helpers plus IFFT_OCEAN_SHADING_WGSL for Toksvig lostVar roughness and Solonenko-Mobley Jerlov 1C 2-tap crest SSS along with 3 new CPU/Metal tests.
**Action:**
```
edit_file(crates/foreplay-render/src/ifft_ocean.rs) && cargo test -p foreplay-render ifft_ocean -- --nocapture
```
**Observation:**
```
7/9 passed; 2 new tests failed due to test setup: (1) monochromatic h0 test only populated omega at +k and left -k omega=0; (2) backlit SSS probe targeted a flat summit where dot(N, sun_dir) >= 0.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Fix the monochromatic test's conjugate -k omega entry and select a steep 3-cascade upper-crest face backlit by a low sun in the WGSL shading probe test, then replace assert!(!cfg!(target_os = "macos")) in new tests to avoid clippy constant-assertion warnings and re-run verification.
**Action:**
```
edit_file(crates/foreplay-render/src/ifft_ocean.rs) && cargo test -p foreplay-render ifft_ocean -- --nocapture
```
**Observation:**
```
0 warnings; 9/9 passed (foam drift measured 1.220m vs expected 1.260m, peak/mean smoothed 6.928 -> 5.951; Cascade 0 rms_h=1.6312m J=[0.443,1.322], Cascade 2 J=[0.895,1.073] fold-free; avg GPU frame time 1.154 ms/frame).
```

## Verifier Notes
0 compiler warnings, 9/9 tests passed on live Apple Silicon Metal; foreplay-player --lib check also clean.
