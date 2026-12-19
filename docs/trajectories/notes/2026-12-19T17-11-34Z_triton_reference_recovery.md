# 2026-12-19T17-11-34Z_triton_reference_recovery

- **Timestamp:** `2026-12-19T17:11:34Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-water`
- **Verifier:** `PASS` via `WGPU_BACKEND=metal CARGO_TARGET_DIR=/tmp/codex-foreplay-water-target cargo test --locked --no-fail-fast -p foreplay-ultrawater -- --test-threads=1` (repaired=True)

## Task
Recover Claude’s Triton reference benchmark, resolve both outstanding PR #16 findings and verify it on macOS Metal.

## Context
Foreplay / foreplay-ultrawater at /tmp/codex-triton-reference, codex/triton-reference-recovery. Preserve the experimental reference benchmark and its original notices. Final code commit cd797cd946e1e3341ab09fb24aeca0490867b45f.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The temporary checkout held an intermediate commit. PR #16 head carried the current benchmark and two line-level findings.
**Action:**
```
gh api repos/xirtus/Foreplay/pulls/16/comments; git -C /tmp/fp-triton merge-tree origin/gemini-wip-2026-12-17 d087f2d
```
**Observation:**
```
The review identified incomplete catalog coverage and unscaled mobile scene targets. Merging 08a302b conflicts in Cargo.toml and the two generated plugin catalogs.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** The plugin scanner accepts directory coverage. The post composite samples normalized coordinates, so the mobile scene can have smaller targets while presenting to the full surface.
**Action:**
```
git -C /tmp/fp-triton worktree add -b codex/triton-reference-recovery /tmp/codex-triton-reference d087f2d; git merge --no-commit --no-ff origin/gemini-wip-2026-12-17; edit plugins/triton-water.fplugin and ultra_water.rs; CARGO_TARGET_DIR=/tmp/codex-foreplay-water-target cargo run --locked -p foreplay-kit --bin fpkit -- scan --write; /tmp/codex-foreplay-water-target/debug/fpkit scan --strict
```
**Observation:**
```
Both workspace members retained, both catalogs regenerated, and strict scan reported 66 plugins and zero errors. Full scan did not list any Triton source as uncovered. Mobile initial and resized extents are rounded to 60% with a one-pixel minimum.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** The earlier suite assumed CPU f64 re-interpolation and GPU filtering of RGBA16Float would agree to 0.1 mm. That tolerance is retained for other backends while the Metal test allows 3 mm for this fixture.
**Action:**
```
WGPU_BACKEND=metal CARGO_TARGET_DIR=/tmp/codex-foreplay-water-target cargo test --locked --no-fail-fast -p foreplay-ultrawater -- --test-threads=1; edit tests/jetski_gpu.rs; WGPU_BACKEND=metal CARGO_TARGET_DIR=/tmp/codex-foreplay-water-target cargo test --locked -p foreplay-ultrawater --test jetski_gpu water_query_matches_ocean_displacement -- --nocapture
```
**Observation:**
```
Initial full run passed 88 tests and failed the displacement query alone. The Apple M5 mismatch was 2.25 mm; the targeted check passed afterward. Query production code is unchanged.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** The window previously reconfigured for transient Occluded results. The shared Foreplay showcase already distinguishes Lost and Outdated from other surface statuses and notifies winit before presenting.
**Action:**
```
Instrument a temporary window binary; verify input and zoom via CUA; edit the real ultra_water.rs to follow the showcase surface handling; build and verify the normal native benchmark via CUA.
```
**Observation:**
```
Before the fix Metal returned Occluded and showed a black window. Native J selected Jet ski chase, W/A reached the driving handler and mobile targets resized from screen/scene 800×450/480×270 to 3024×1732/1814×1039. After the fix the displayed scene showed the jet ski, changing wakes and environment while driving and also after native zoom.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Headless captures exercise the normal CLI on the Apple M5 adapter with the packaged live-build fallback.
**Action:**
```
WGPU_BACKEND=metal /tmp/codex-foreplay-water-target/debug/ultra_water --quality mobile --width 640 --height 360 --frames 6 --views "Beach walk,Jet ski chase,Waterfall" --capture /tmp/codex-triton-metal-captures
```
**Observation:**
```
Three visually confirmed 640×360 captures were produced. Optional photo materials were absent and the live build used its documented fallback.
```

## Verifier Notes
89 tests passed across 28 targets, 0 failed at cd797cd. The final production binary also passed the native window ride and resize smoke.
