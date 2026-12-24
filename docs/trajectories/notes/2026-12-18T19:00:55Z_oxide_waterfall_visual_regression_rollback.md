# 2026-12-18T19:00:55Z_oxide_waterfall_visual_regression_rollback

- **Timestamp:** `2026-12-18T19:00:55Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-level-geometry-and-rendering`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/oxide-waterfall-isolated.cLlzez CARGO_BUILD_JOBS=3 CARGO_INCREMENTAL=0 OXIDE_MST_CAPTURE_DIR=/tmp/oxide-waterfall-restored cargo test --offline --locked -p foreplay-player --bin foreplay-player oxide_mst -- --include-ignored --nocapture --test-threads=4 && /tmp/verify-oxide-waterfall-restoration.sh && git diff --check` (repaired=True)

## Task
Restore the older Oxide waterfall look shown on the left after the user rejected the gray rock and pool changes shown on the right.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use the exact approved frame as the visual baseline.
**Action:**
```
Locate the source images for the previous side-by-side and identify the code introduced by the rejected pass.
```
**Observation:**
```
The approved left frame came from oxide-mvp-distance-polish/oxide_waterfall_active.png. The right frame added the shelf and terrain carve, eight outcrops, two foliage moves and the gray plunge-specific material.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Restore the waterfall treatment and its original collision together.
**Action:**
```
Reverse the last waterfall-only edits in oxide_mst_view and correct the asset register. Validate both WGSL modules and run git diff --check.
```
**Observation:**
```
The previous contour, stone shader, placement and mesh loading are restored. Both WGSL modules validated. The shared Cargo target lock was held by concurrent builds, so verification ran with an APFS clone of the local dependency cache in an isolated target.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Require a fresh build, a co-op verification and a comparison with the approved render.
**Action:**
```
CARGO_TARGET_DIR=/tmp/oxide-waterfall-isolated.cLlzez CARGO_BUILD_JOBS=3 CARGO_INCREMENTAL=0 OXIDE_MST_CAPTURE_DIR=/tmp/oxide-waterfall-restored cargo test --offline --locked -p foreplay-player --bin foreplay-player oxide_mst -- --include-ignored --nocapture --test-threads=4 && /tmp/verify-oxide-waterfall-restoration.sh
```
**Observation:**
```
test result: ok. 35 passed; 0 failed; 0 ignored; 0 measured; 287 filtered out; finished in 443.58s
oxide_waterfall_active.png
[Parsed_psnr_0 @ 0x7abec14900] PSNR r:40.051857 g:40.273380 b:40.190558 a:inf average:41.420356 min:41.420356 max:41.420356
oxide_waterfall_disabled.png
[Parsed_psnr_0 @ 0x779a824cc0] PSNR r:54.065851 g:53.817181 b:51.088714 a:inf average:54.018645 min:54.018645 max:54.018645
[Parsed_ssim_0 @ 0x7a94820cc0] SSIM R:0.991444 (20.677402) G:0.991439 (20.674564) B:0.990945 (20.430895) All:0.991276 (20.592740)
```

## Verifier Notes
test result: ok. 35 passed; 0 failed; 0 ignored; 0 measured; 287 filtered out; finished in 443.58s
