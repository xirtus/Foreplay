# 2026-12-21T00-18-08Z_sisko_combat_cross_reference_research

- **Timestamp:** `2026-12-21T00:18:08Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `rust-gameplay-combat-research`
- **Verifier:** `PASS` via `cargo test --offline --locked -p foreplay-showcase --lib play::combat --quiet; git show --format= --check HEAD` (repaired=False)

## Task
Study five linked references with agents and identify ways to improve Sisko first- and third-person combat.

## Context
Read-only gameplay research based on Foreplay's codex/sisko-accuracy worktree at 5a62cc8. Research committed as 8bdc983.

## Trajectory
### Turn 1
**Action:**
```
Spawn three read-only research agents for Mirrorwarfare, Max Payne 2 Combat Rewrite and Immersive Stealth Demo, and ApexRuntime and MW2SA-Beta. Open the five repositories through web search and verify published Activision, EA, Bungie, and FPS latency study references.
```
**Observation:**
```
All five repositories were publicly accessible. The concatenated link resolved to two repositories. The agents found typed movement permissions and camera phases, fixed-step telemetry, beta integration limits, original third-person root-motion and cover fixture patterns, and bounded perception tests. Three agents returned 12 candidate approaches each.
```

### Turn 2
**Action:**
```
Read crates/foreplay-showcase/src/play/{game,combat,app,weather_fx}.rs and combat/{weapons,enemies}.rs in the Sisko accuracy worktree.
```
**Observation:**
```
Combat uses a centered third-person eye. Rendering uses the collision-adjusted shoulder view and writes the hand transform later consumed by combat. The audio bridge reconstructs a gunshot from smoke. Enemy hearing converts a scalar radius into the player's current position.
```

### Turn 3
**Action:**
```
Run python3 geometry calculation using render eye (0.62, 1.55, -2.2) and combat eye (0, 1.6, -3.5), with both rays parallel to +Z. Compute hypot of XY delta and view angle at 2, 5, 10, and 25 m.
```
**Observation:**
```
The calculation passed its bounds assertions. The rays are 0.622 m apart. Angular separation was 8.42, 4.94, 2.92 and 1.31 degrees at the four planes. This was a synthetic aim-ray check.
```

### Turn 4
**Action:**
```
Compile the unchanged Key, Mouse, PlayInput and InputState definitions and methods into a temporary Rust probe with rustc --edition=2024 -L dependency=<showcase target/debug/deps> --extern bevy_math=<built bevy_math rlib>. Call button, clear and take_tick in the two scenarios.
```
**Observation:**
```
Observed short tap delivered=true; after clear fire=true aim=true; next tick fire=false aim=false. The probe reproduced the stale latch.
```

### Turn 5
**Action:**
```
git ls-remote on ApexRuntime and MW2SA-Beta; verify 11 pinned GitHub report file URLs with HTTP HEAD; resolve the eight relative source links and assert 12 labeled priority rows.
```
**Observation:**
```
All 11 pinned source files returned HTTP 200, the eight local paths resolved, and the report had all 12 approach rows.
```

### Turn 6
**Action:**
```
git add docs/design/sisko-combat-research.md && git diff --cached --check && git commit -m 'Document Sisko first- and third-person combat priorities'.
```
**Observation:**
```
Commit 8bdc983 on codex/sisko-accuracy records the study and initial go/no-go gates.
```

### Turn 7
**Action:**
```
cargo test --offline --locked -p foreplay-showcase --lib play::combat --quiet; git show --format= --check HEAD
```
**Observation:**
```
29 passed, 0 failed; the committed diff passed the whitespace check.
```

## Verifier Notes
Verified the baseline and report. New gameplay improvements and live reticle-to-impact measurements are proposed work.
