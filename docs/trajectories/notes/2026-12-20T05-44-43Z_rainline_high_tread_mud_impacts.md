# 2026-12-20T05-44-43Z_rainline_high_tread_mud_impacts

- **Timestamp:** `2026-12-20T05:44:43Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-vehicle-effects`
- **Verifier:** `PASS` via `rustc --crate-name rainline_upper_fixture --edition 2024 --test /tmp/rainline-upper-spray-fixture.5i69Ej -L dependency=target/debug/deps --extern bevy_math=target/debug/deps/libbevy_math-65dd133e05dc13f9.rlib --extern foreplay_core=target/debug/deps/libforeplay_core-e9a7265cbc75010b.rlib --extern serde=target/debug/deps/libserde-c2f1406646cd5391.rlib --extern bytemuck=target/debug/deps/libbytemuck-6f9d9e476652e021.rlib -o /tmp/rainline-upper-spray-tests && /tmp/rainline-upper-spray-tests --nocapture` (repaired=False)

## Task
Use energetic K10 tire spin to send a fraction of live muddy spray toward the cab and glazing without overwhelming the outward spray.

## Context
fp-engine Rainline mud_spray.rs and mud_spray/body.rs. The parent task owns persistent coat density, drips, the renderer and full native capture.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The truck has distinctly inclined windshield and side surfaces. Measuring the native asset avoids axis-aligned collision boxes intercepting trajectories beyond the visible glass.
**Action:**
```
Read Glass_windshield, Glass_L_main, Glass_L_vent and Glass_sliding_rear vertex positions from docs/design/k10-coach/K10.glb, then applied node transforms and Rainline's authored orientation. Added clipped trapezoid panes with exterior-side collision.
```
**Observation:**
```
Native windshield from local y 1.525,z 0.614 to y 2.027,z 0.948; side pane tapers from |x| 0.945 to 0.822; rear pane from z 1.915 to 1.884.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Signed slip and longitudinal contact velocity recover wheel tread speed. Slip work and speed cap the fraction and energy of spray that leaves high on the shoulder.
**Action:**
```
Added upper shoulder release to a bounded subset of existing drops/clods, using the modeled wheel silhouette, tapering the release fraction by measured slip work and limiting added launch speed to measured tread speed. Added body_glass_hits and body_upper_hits telemetry.
```
**Observation:**
```
Checks exercise a greater-than-1.82 m body hit from actual emitted projectiles in the moving-fixture harness. The outward fan keeps its rates and the original population cap.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** A fixture compiled with cached dependencies exercises new source without contending with the full native build owned by the parent.
**Action:**
```
rustc --crate-name rainline_upper_fixture --edition 2024 --test /tmp/rainline-upper-spray-fixture.5i69Ej -L dependency=target/debug/deps --extern bevy_math=target/debug/deps/libbevy_math-65dd133e05dc13f9.rlib --extern foreplay_core=target/debug/deps/libforeplay_core-e9a7265cbc75010b.rlib --extern serde=target/debug/deps/libserde-c2f1406646cd5391.rlib --extern bytemuck=target/debug/deps/libbytemuck-6f9d9e476652e021.rlib -o /tmp/rainline-upper-spray-tests && /tmp/rainline-upper-spray-tests --nocapture
```
**Observation:**
```
4 passed, 0 failed. Verified side and windshield planes, deterministic moving-body deposition, stronger upper hits with slip energy, and more than three ground hits per body hit. git diff --check and rustfmt --check passed.
```

## Verifier Notes
Actual mud_spray source with cached Foreplay Core/Bevy, K10 hub/contact and flat support fixtures. Full native replay measurements are separate.
