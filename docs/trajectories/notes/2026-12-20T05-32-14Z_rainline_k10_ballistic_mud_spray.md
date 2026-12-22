# 2026-12-20T05-32-14Z_rainline_k10_ballistic_mud_spray

- **Timestamp:** `2026-12-20T05:32:14Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-vehicle-effects`
- **Verifier:** `PASS` via `cargo test --offline --locked -j 2 -p foreplay-player --bin rainline mud_spray::tests::airborne_splats_are_bounded_repeatable_and_stop_on_static_or_dry_contacts -- --nocapture` (repaired=False)

## Task
Add live, wheel-contact-driven K10 muddy-water sheets, fine drops, and cohesive clods to the Rainline bog. Refine the previewed diffuse sheet into a narrower arc under the existing particle budget.

## Context
fp-engine, foreplay-player, crates/foreplay-player/src/bin/rainline/mud_spray.rs. Shared shader receives surface 66 Gaussian quads. The effect reads live contacts and the actual Neptune water stage. Integrated scene replay and Metal capture are owned by the parent task.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** A shared fixed-step path can drive wet-wheel effects from the real K10 contacts and preserve deterministic snapshots.
**Action:**
```
Added crates/foreplay-player/src/bin/rainline/mud_spray.rs with fixed emission credits, ballistic drag and gravity, finite batches, and view-projected foreplay_core GaussianKernel3 covariances.
```
**Observation:**
```
Three classes expose typed counters and draw on surface 66. Dry or static contacts emit no new particles. A local unit gate exercises deterministic data and cleanup.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Rainline's deep lane can submerge the contact, so the spray origin and landing boundary depend on the actual water stage.
**Action:**
```
Used actual depth up to 1.05 m for launch, capped tread displacement independently at 0.52 m, and sampled max(water stage, road support) for landing.
```
**Observation:**
```
The regression fixture verifies a launch from 0.72 m depth and deterministic cessation after dry/static input.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** The initial native preview showed one diffuse wheel-height brown cloud with a few small highlights. Narrowing sheet covariance and tangential scatter preserves launch dynamics while changing the shape.
**Action:**
```
sips -Z 960 /tmp/rainline-deep-preview/k10-preview.png --out /tmp/rainline-deep-preview/k10-preview-review.png; inspected the resulting 4H/4L image and tuned sheet axes, fade, sweep and clod absorption in mud_spray.rs.
```
**Observation:**
```
Preview review confirmed the diffuse profile. The final edit width and opacity change preserved particle rates, ejected-volume accounting, capacity and shader data.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Run the test through the actual Rainline binary crate after the art edit to verify the effect's determinism and finite output.
**Action:**
```
cargo test --offline --locked -j 2 -p foreplay-player --bin rainline mud_spray::tests::airborne_splats_are_bounded_repeatable_and_stop_on_static_or_dry_contacts -- --nocapture
```
**Observation:**
```
test result: ok. 1 passed; 0 failed; 55 filtered out. Rustfmt check and git diff --check also passed.
```

## Verifier Notes
Scoped effect regression passed after the final tuning. Updated native visual comparison uses the parent capture.
