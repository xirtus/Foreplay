# 2026-12-20T20-23-55Z_rainline_full_mud_shell_and_tread

- **Timestamp:** `2026-12-20T20:23:55Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-rainline`
- **Verifier:** `PASS` via `python3 /tmp/build-rainline-active-externs.py /tmp/rainline-full-mud-shell-final.rmeta --metadata
python3 /tmp/build-rainline-cake-probe.py /tmp/rainline-wheel-cake-final-tests --test && /tmp/rainline-wheel-cake-final-tests --test-threads 4
/tmp/rainline-mud-shell-final-player --capture-mud-comparison /tmp/rainline-mud-shell-final-capture
python3 /tmp/verify-rainline-full-mud-shell.py /tmp/rainline-mud-shell-final-capture` (repaired=True)

## Task
Extend the Kotor Chevy 4L effect to the full body in Rainline, heavily coat tires and hubcaps, make tread loading affect grip until mud is spun off, and show the same matched crossing.

## Context
Foreplay Rainline native Rust player, original Kotor K10 asset, Neptune pools, contact-conditioned Gaussian clay coating and fixed 120 Hz vehicle replays.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Reuse the existing wear state for shading and contact forces. Extend contact-derived stamps to the measured outer body shell.
**Action:**
```
Read Rainline mud_coat.rs, mud_drive.rs, mud_k10/drive.rs, wheel vertex skin tags and the paired film camera.
```
**Observation:**
```
The existing low-slip slurry source stamps the hood and arch. Wheel appearance is driven by per-tire cake but shades rubber only; the previous tire force step has no cake input.
```

### Turn 2
**Action:**
```
Add body-local door, roof, bed and tailgate coats and runoff routes. Apply per-wheel cake to the tire contact calculations and to all wheel materials. Accumulate rotation-shed cake into colliding clods. Add a matched rear view.
```
**Observation:**
```
The same low-slip deep-water criteria gate the new panel coat. Tire grip is reduced by up to 14 percent on dry ground at full cake, the wet coefficient uses a smaller effect, and wheel speed drives cake loss and the existing clod collision path.
```

### Turn 3
**Action:**
```
cargo build --offline --locked -p foreplay-player --bin rainline; cargo test --offline --locked -p foreplay-player --bin rainline -- --nocapture; inspect Cargo lock owners and cached extern fingerprints.
```
**Observation:**
```
Concurrent workspace builds held the Cargo build lock. Existing complete binary fingerprints predated the concurrently added contact-trail experiment. The isolated Rainline harness omitted only that experiment and shared the production mud sources; its fixture paths were corrected to mirror the real workspace.
```

### Turn 4
**Action:**
```
Correct the contact regression to check actual measured depths on all four wheels and apply the stronger dry-grip check to firm contacts.
```
**Observation:**
```
First probe ran 31 passing cases and one failing dry-depth assumption; a tire at the approach already touched a shallow puddle. The corrected test verified the grip change on the same real contact points.
```

### Turn 5
**Action:**
```
python3 /tmp/build-rainline-active-externs.py /tmp/rainline-full-mud-shell-final.rmeta --metadata
```
**Observation:**
```
Complete current Rainline source typechecked with the latest Cargo metadata, including the contact-trail experiment.
```

### Turn 6
**Action:**
```
python3 /tmp/build-rainline-cake-probe.py /tmp/rainline-wheel-cake-final-tests --test && /tmp/rainline-wheel-cake-final-tests --test-threads 4
```
**Observation:**
```
test result: ok. 76 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 54.44s
```

### Turn 7
**Action:**
```
Review the initial native film stills and place the shared rear camera directly over the surveyed road track.
```
**Observation:**
```
The initial rear view was partly obscured by foliage. The forward still already showed body, wheel face and tread coating, so only the rear capture angle was corrected.
```

### Turn 8
**Action:**
```
python3 /tmp/build-rainline-cake-probe.py /tmp/rainline-mud-shell-final-player
/tmp/rainline-mud-shell-final-player --capture-mud-comparison /tmp/rainline-mud-shell-final-capture
python3 /tmp/verify-rainline-full-mud-shell.py /tmp/rainline-mud-shell-final-capture
```
**Observation:**
```
4H: finish 31.90 m in 12.80s, water 0.721 m, 3853 thick voxels, 889 detached drips (859 landed), 22569 wiped units, 18083 peak submitted fragments
4L: finish 31.90 m in 14.61s, water 0.722 m, 32800 thick voxels, 2046 detached drips (1984 landed), 37454 wiped units, 963 peak submitted fragments
PASS: 471 matched frames, 19.625000 s, 1920x540 H.264 + 48 kHz stereo AAC
4L panel deposits: hood 80, arch 153, door 80, roof 80, bed 73, tailgate 73
4L climb-out cake millimeters: 22.9, 22.9, 23.3, 23.3
Body runoff: 2046 detached drops, including 1941 pooled drops. Crossing shed 67 tread clods.
```

### Turn 9
**Action:**
```
Inspect native front and rear runoff stills and publish the exact verified movie, stills and receipt.
```
**Observation:**
```
The 471-frame delivery is available in /Users/xmacbookm5/.codex/visualizations/2026/12/19/01a2901d-1e7c-7fc2-a881-da8d82ef3ac4/rainline-k10-full-mud-shell.
```

## Verifier Notes
The render and all test execution used a native isolated harness with the current mud implementation. Complete source metadata compilation used the fresh workspace dependency metadata.
